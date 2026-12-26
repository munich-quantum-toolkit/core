/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/WireIterator.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "ControlledGates.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numbers>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_CONTEXTSENSITIVESPECIALIZATION
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {

/// Pauli eigenstates, ignoring global phase.
enum class State : uint8_t {
  Unknown,
  Zero,
  One,
  Plus,
  Minus,
  PlusI,
  MinusI,
};

using QubitStateMap = std::array<State, static_cast<size_t>(State::MinusI) + 1>;

constexpr QubitStateMap ALL_STATES{
    State::Unknown, State::Zero,  State::One,    State::Plus,
    State::Minus,   State::PlusI, State::MinusI,
};

/// Input states that yield the positive Z, X and Y eigenstates. A unitary
/// maps the orthogonal input on each axis to the orthogonal output.
struct QubitStateTransition {
  constexpr QubitStateTransition(State z, State x, State y,
                                 State fixed = State::Unknown)
      : inputs{State::Unknown, z, opposite(z), x, opposite(x), y, opposite(y)},
        identity(fixed) {}

  QubitStateMap inputs;
  // A +1 eigenvalue also preserves phase under coherent control.
  State identity;

private:
  static constexpr State opposite(State state) {
    using enum State;
    constexpr QubitStateMap oppositeStates{
        Unknown, One, Zero, Minus, Plus, MinusI, PlusI,
    };
    return oppositeStates[static_cast<size_t>(state)];
  }
};

} // namespace

[[nodiscard]] static QubitStateMap compose(QubitStateMap states,
                                           const QubitStateMap& predecessors) {
  for (auto& state : states) {
    state = predecessors[static_cast<size_t>(state)];
  }
  return states;
}

[[nodiscard]] static const QubitStateTransition*
getQubitStateTransition(Operation* operation) {
  if (operation == nullptr) {
    return nullptr;
  }
  using enum State;
  // A rotation through an arbitrary angle preserves the rays on its own axis.
  static constexpr QubitStateTransition PHASE{Zero, Unknown, Unknown, Zero};
  using GateTable = llvm::SmallDenseMap<TypeID, QubitStateTransition, 32>;
  static const GateTable GATES{
      {TypeID::get<HOp>(), {Plus, Zero, MinusI}},
      {TypeID::get<XOp>(), {One, Plus, MinusI, Plus}},
      {TypeID::get<YOp>(), {One, Minus, PlusI, PlusI}},
      {TypeID::get<ZOp>(), {Zero, Minus, MinusI, Zero}},
      {TypeID::get<SOp>(), {Zero, MinusI, Plus, Zero}},
      {TypeID::get<SdgOp>(), {Zero, PlusI, Minus, Zero}},
      {TypeID::get<SXOp>(), {PlusI, Plus, One, Plus}},
      {TypeID::get<SXdgOp>(), {MinusI, Plus, Zero, Plus}},
      {TypeID::get<IdOp>(), {Zero, Plus, PlusI}},
      {TypeID::get<RXOp>(), {Unknown, Plus, Unknown}},
      {TypeID::get<RYOp>(), {Unknown, Unknown, PlusI}},
      {TypeID::get<RZOp>(), {Zero, Unknown, Unknown}},
      {TypeID::get<TOp>(), PHASE},
      {TypeID::get<TdgOp>(), PHASE},
      {TypeID::get<POp>(), PHASE},
  };
  auto it = GATES.find(operation->getName().getTypeID());
  return it == GATES.end() ? nullptr : &it->second;
}

static FloatAttr matchAngle(Value operand) {
  auto constant = operand.getDefiningOp<arith::ConstantOp>();
  if (!constant) {
    return {};
  }
  auto angle = cast<FloatAttr>(constant.getValue());
  constexpr auto pi = std::numbers::pi;
  constexpr std::array angles{0., pi / 2., pi, 1.5 * pi, 2. * pi};
  return llvm::is_contained(angles, angle.getValueAsDouble()) ? angle
                                                              : FloatAttr{};
}

namespace {

/// Check whether a caller supplies the input state needed for an edit.
class CallerQubitStates {
public:
  // Pull the requested final states back through the same gate at once.
  // Stop as soon as none of them has a tracked predecessor.
  [[nodiscard]] State match(Value qubit, QubitStateMap needed) {
    while (qubit) {
      auto* defining = qubit.getDefiningOp();
      if (isa_and_nonnull<AllocOp, ResetOp, qtensor::AllocOp>(defining)) {
        for (auto [state, input] : llvm::zip_equal(ALL_STATES, needed)) {
          if (input == State::Zero) {
            return state;
          }
        }
        break;
      }
      if (const auto* gate = getQubitStateTransition(defining)) {
        needed = compose(needed, gate->inputs);
        if (needed == QubitStateMap{}) {
          break;
        }
        qubit = defining->getOperand(0);
      } else if (auto extract =
                     dyn_cast_or_null<qtensor::ExtractOp>(defining)) {
        qubit = getSlotSource(extract);
      } else if (auto barrier = dyn_cast_or_null<BarrierOp>(defining)) {
        qubit = barrier.getInputForOutput(qubit);
      } else if (auto swap = dyn_cast_or_null<SWAPOp>(defining)) {
        qubit = swap.getOperand(1U - cast<OpResult>(qubit).getResultNumber());
      } else if (auto argument = dyn_cast<BlockArgument>(qubit)) {
        qubit = getModifierInput(argument);
      } else {
        break;
      }
    }
    return State::Unknown;
  }

private:
  [[nodiscard]] static Value getModifierInput(BlockArgument argument) {
    auto* parent = argument.getOwner()->getParentOp();
    if (auto control = dyn_cast<CtrlOp>(parent)) {
      return control.getTargetsIn()[argument.getArgNumber()];
    }
    if (auto power = dyn_cast<PowOp>(parent);
        power && power.getExponentValue() == 1.) {
      return power.getQubitsIn()[argument.getArgNumber()];
    }
    return {};
  }

  [[nodiscard]] Value getSlotSource(qtensor::ExtractOp extract) {
    // In a graph region the residual tensor can feed an earlier extract.
    if (mayBeGraphRegion(*extract->getParentRegion())) {
      return {};
    }
    if (auto it = slotSources_.find(extract.getResult());
        it != slotSources_.end()) {
      return it->second;
    }

    // Slot contents can change across a region or call, even if the tensor
    // itself is forwarded. Only traverse the straight-line accesses.
    WireIterator cursor(extract.getTensor());
    if (isa_and_nonnull<qtensor::AllocOp>(*cursor)) {
      return cursor.value();
    }
    while (isa_and_nonnull<qtensor::ExtractOp, qtensor::InsertOp>(*cursor)) {
      --cursor;
    }
    auto root = cursor.value();

    // Index the complete linear chain once, including subsequent extracts.
    auto fromElements = root.getDefiningOp<qtensor::FromElementsOp>();
    Value fresh = root.getDefiningOp<qtensor::AllocOp>() ? root : Value{};
    llvm::SmallDenseMap<int64_t, Value, 4> slots;
    qtensor::InsertOp lastDynamicInsert;
    for (auto tensor = root;;) {
      auto* user = *tensor.user_begin();
      if (auto insert = dyn_cast<qtensor::InsertOp>(user)) {
        if (auto index = getConstantIntValue(insert.getIndex())) {
          slots.insert_or_assign(*index, insert.getScalar());
          lastDynamicInsert = {};
        } else {
          slots.clear();
          fresh = {};
          fromElements = {};
          lastDynamicInsert = insert;
        }
        tensor = insert.getResult();
        continue;
      }
      auto next = dyn_cast<qtensor::ExtractOp>(user);
      if (!next) {
        break;
      }
      Value source;
      if (auto index = getConstantIntValue(next.getIndex())) {
        source = slots.lookup(*index);
        if (!source) {
          source = fromElements
                       ? fromElements.getElements()[static_cast<size_t>(*index)]
                       : fresh;
        }
      } else if (lastDynamicInsert &&
                 lastDynamicInsert.getIndex() == next.getIndex()) {
        source = lastDynamicInsert.getScalar();
      } else if (slots.empty()) {
        source = fresh;
      }
      slotSources_.try_emplace(next.getResult(), source);
      tensor = next.getOutTensor();
    }
    return slotSources_.lookup(extract.getResult());
  }

  DenseMap<Value, Value> slotSources_;
};

struct Argument {
  explicit Argument(BlockArgument arg)
      : index(arg.getArgNumber()), wire_(arg) {}

  uint32_t index;
  [[nodiscard]] bool useful() const { return wanted_ != QubitStateMap{}; }

  // Pause at the first possible edit until a direct caller needs the full plan.
  void analyze(DenseMap<Operation*, bool>& speculatable,
               bool firstOnly = false) {
    using enum State;
    while (wire_ && origins_ != QubitStateMap{}) {
      auto& use = *wire_.use_begin();
      auto* op = use.getOwner();
      if (const auto* gate = getQubitStateTransition(op)) {
        record(gate->identity);
        origins_ = compose(gate->inputs, origins_);
        wire_ = op->getResult(0);
      } else if (auto ctrl = dyn_cast<CtrlOp>(op);
                 ctrl && use.getOperandNumber() < ctrl.getNumControls()) {
        auto control = use.getOperandNumber();
        record(One);
        if (origins_[static_cast<size_t>(Zero)] != Unknown) {
          auto [it, inserted] = speculatable.try_emplace(op);
          if (inserted) {
            it->second = isSpeculatable(ctrl);
          }
          if (it->second) {
            record(Zero);
          }
        }
        std::fill(origins_.begin() + static_cast<size_t>(Plus), origins_.end(),
                  Unknown);
        wire_ = ctrl.getControlsOut()[control];
      } else if (isa<ResetOp>(op)) {
        record(Zero);
        std::fill(origins_.begin() + static_cast<size_t>(One), origins_.end(),
                  Unknown);
        wire_ = op->getResult(0);
      } else if (isa<BarrierOp, SWAPOp>(op)) {
        auto i = use.getOperandNumber();
        wire_ = op->getResult(isa<SWAPOp>(op) ? 1U - i : i);
      } else {
        wire_ = {};
      }
      if (firstOnly && useful()) {
        if ((*wire_.user_begin())->hasTrait<OpTrait::IsTerminator>()) {
          wire_ = {};
        }
        return;
      }
    }
    wire_ = {};
  }

  State match(Value operand, CallerQubitStates& states,
              DenseMap<Operation*, bool>& speculatable) {
    // A later edit can only depend on an input still tracked at the pause.
    auto demand = wanted_;
    if (wire_) {
      for (auto input : origins_) {
        demand[static_cast<size_t>(input)] = input;
      }
    }
    auto state = states.match(operand, demand);
    if (wire_ && state != State::Unknown) {
      analyze(speculatable);
    }
    return wanted_[static_cast<size_t>(state)];
  }

private:
  Value wire_;
  QubitStateMap wanted_{};
  // For each state at wire_, the argument state that would produce it.
  QubitStateMap origins_ = ALL_STATES;

  void record(State state) {
    auto input = origins_[static_cast<size_t>(state)];
    wanted_[static_cast<size_t>(input)] = input;
  }
};

using Angles = SmallVector<std::pair<uint32_t, FloatAttr>>;
using Context = std::pair<SmallVector<State>, Angles>;

struct Callee {
  explicit Callee(func::FuncOp fn) : function(fn) {
    for (auto arg : fn.getArguments()) {
      if (isa<QubitType>(arg.getType())) {
        Argument plan(arg);
        plan.analyze(speculatable, true);
        if (plan.useful()) {
          arguments.push_back(plan);
        }
      } else if (arg.getType().isF64() && !arg.use_empty()) {
        angleArguments.push_back(arg.getArgNumber());
      }
    }
  }

  func::FuncOp function;
  SmallVector<Argument> arguments;
  SmallVector<uint32_t> angleArguments;
  DenseMap<Operation*, bool> speculatable;
  DenseMap<Context, func::FuncOp> copies;

  void specializeCall(CallOpInterface call, CallerQubitStates* states,
                      Context& context, uint32_t limit,
                      std::optional<SymbolTable>& symbols) {
    auto operands = call.getArgOperands();
    auto& [inputs, angles] = context;
    inputs.clear();
    angles.clear();
    for (auto index : angleArguments) {
      if (auto angle = matchAngle(operands[index])) {
        angles.emplace_back(index, angle);
      }
    }
    if (states == nullptr && angles.empty()) {
      return;
    }
    for (auto& arg : arguments) {
      inputs.push_back(states != nullptr ? arg.match(operands[arg.index],
                                                     *states, speculatable)
                                         : State::Unknown);
    }
    if (angles.empty() &&
        llvm::all_of(inputs, [](State s) { return s == State::Unknown; })) {
      return;
    }
    auto copy = copies.lookup(context);
    if (!copy) {
      if (copies.size() >= limit) {
        return;
      }
      if (!symbols) {
        symbols.emplace(function->getParentOp());
      }
      copy = cast<func::FuncOp>(function->cloneWithoutRegions());
      copy.setPrivate();
      symbols->insert(copy);
      copies.try_emplace(context, copy);
    }
    call.setCalleeFromCallable(FlatSymbolRefAttr::get(copy.getSymNameAttr()));
  }
};

// A wire has either a known state or a computational basis bit shared
// with other wires, possibly inverted. The source only identifies the bit.
struct WireFact {
  Value source = {};
  State state = State::Unknown;
  bool inverted = false;

  [[nodiscard]] bool isBasisState() const {
    return state == State::Zero || state == State::One;
  }
};

using WireFacts = llvm::SmallDenseMap<Value, WireFact, 8>;

} // namespace

// Keep the body and its eager classical computations when dropping controls.
static void removeRedundantControls(CtrlOp ctrl, llvm::SmallBitVector redundant,
                                    IRRewriter& rewriter) {
  rewriter.setInsertionPoint(ctrl);
  if (redundant.all()) {
    mqt::inlineModifierBody(ctrl, *ctrl.getBody(), ctrl.getTargetsIn(),
                            rewriter, ctrl.getControlsIn());
    return;
  }
  auto kept = redundant.flip().set_bits();
  SmallVector<Value> outputs(ctrl.getControlsIn());
  auto controls = llvm::map_to_vector(kept, [&](auto i) { return outputs[i]; });
  auto reduced =
      CtrlOp::create(rewriter, ctrl.getLoc(), controls, ctrl.getTargetsIn());
  rewriter.inlineRegionBefore(ctrl.getRegion(), reduced.getRegion(),
                              reduced.getRegion().end());
  for (auto [i, result] : llvm::zip_equal(kept, reduced.getControlsOut())) {
    outputs[i] = result;
  }
  llvm::append_range(outputs, reduced.getTargetsOut());
  rewriter.replaceOp(ctrl, outputs);
}

static void simplifyBlock(Block& block, WireFacts& known, IRRewriter* rewriter,
                          bool trackWires = false,
                          const CompilerTarget* target = nullptr) {
  const auto forward = [&](Value input, Value output, bool basisOnly) {
    auto it = known.find(input);
    if (it == known.end()) {
      return;
    }
    auto fact = it->second;
    known.erase(it);
    if (!basisOnly || fact.source || fact.isBasisState()) {
      known.try_emplace(output, fact);
    }
  };
  for (auto it = block.begin(), end = block.without_terminator().end();
       it != end;) {
    auto& op = *it++;
    if (trackWires && isa<ResetOp>(op)) {
      known.erase(op.getOperand(0));
      known.try_emplace(op.getResult(0), WireFact{.state = State::Zero});
      continue;
    }
    if (trackWires && isa<scf::ForOp, IfOp, IndexSwitchOp>(op)) {
      auto loop = dyn_cast<scf::ForOp>(op);
      auto inputs = loop ? loop.getInitArgs()
                         : cast<WireOpInterface>(op).getInputQubits();
      auto outputs = op.getResults().take_back(inputs.size());
      for (auto [index, region] : llvm::enumerate(op.getRegions())) {
        auto& body = region.front();
        auto args = body.getArguments().take_back(inputs.size());
        WireFacts local;
        for (auto [input, arg] : llvm::zip_equal(inputs, args)) {
          if (auto fact = known.lookup(input); fact.state != State::Unknown) {
            local.try_emplace(arg, fact);
          }
        }
        // Prove each loop invariant independently, including zero trips.
        // During this dry run a control never protects another wire.
        if (loop && rewriter != nullptr && !local.empty()) {
          auto backedge = local;
          simplifyBlock(body, backedge, nullptr, true);
          for (auto [arg, yielded] :
               llvm::zip_equal(args, loop.getYieldedValues())) {
            if (local.lookup(arg).state != backedge.lookup(yielded).state) {
              local.erase(arg);
            }
          }
        }
        simplifyBlock(body, local, rewriter, true, target);
        auto yielded =
            body.getTerminator()->getOperands().take_back(inputs.size());
        for (auto [input, value, output] :
             llvm::zip_equal(inputs, yielded, outputs)) {
          auto fact = local.lookup(value);
          if (index == 0 && fact.state != State::Unknown &&
              (!loop || fact.state == known.lookup(input).state)) {
            known.try_emplace(output, fact);
          } else if (known.lookup(output).state != fact.state) {
            known.erase(output);
          }
        }
      }
      for (auto input : inputs) {
        known.erase(input);
      }
      continue;
    }
    if (known.empty()) {
      continue;
    }
    if (auto ctrl = dyn_cast<CtrlOp>(op)) {
      bool disabled = false;
      const auto targetState = ctrl.getNumTargets() == 1
                                   ? known.lookup(ctrl.getInputTarget(0)).state
                                   : State::Unknown;
      if (targetState != State::Unknown && trackWires && target == nullptr &&
          ctrl.getNumControls() != 0 && ctrl->getDiscardableAttrs().empty()) {
        auto gate =
            mqt::getSoleBodyUnitary<UnitaryOpInterface>(*ctrl.getBody());
        if (const auto* transition = getQubitStateTransition(gate);
            transition != nullptr && gate->getDiscardableAttrs().empty()) {
          disabled = targetState == transition->identity;
          // RZ also preserves the bit, but adds a relative phase on zero.
          if (rewriter != nullptr && targetState == State::One &&
              transition->identity == State::Zero) {
            exchangeQubits(*rewriter, ctrl, 0, ctrl.getNumControls());
          }
        }
      }
      const auto propagate = [&] {
        // Controlled unitaries preserve basis values on their controls.
        for (auto [input, output] :
             llvm::zip_equal(ctrl.getControlsIn(), ctrl.getControlsOut())) {
          forward(input, output, /*basisOnly=*/true);
        }
        for (auto [input, output] :
             llvm::zip_equal(ctrl.getTargetsIn(), ctrl.getTargetsOut())) {
          if (disabled || (known.contains(input) && isDiagonalGate(ctrl))) {
            forward(input, output, /*basisOnly=*/!disabled);
          } else {
            known.erase(input);
          }
        }
      };
      if (rewriter == nullptr) {
        propagate();
        continue;
      }
      llvm::SmallBitVector redundant(ctrl.getNumControls());
      llvm::SmallDenseMap<Value, bool, 4> required;
      for (auto [index, control] : llvm::enumerate(ctrl.getControlsIn())) {
        auto fact = known.lookup(control);
        if (fact.state == State::Zero) {
          disabled = true;
        } else if (fact.state == State::One) {
          redundant.set(index);
        } else if (fact.source && ctrl.getNumControls() > 1) {
          auto [entry, first] =
              required.try_emplace(fact.source, fact.inverted);
          if (!first) {
            if (entry->second == fact.inverted) {
              redundant.set(index);
            } else {
              disabled = true;
            }
          }
        }
      }
      if ((disabled || redundant.any()) &&
          ctrl->getDiscardableAttrs().empty() &&
          (target == nullptr || !target->supports(ctrl))) {
        if (disabled && isSpeculatable(ctrl)) {
          rewriter->replaceOp(ctrl, ctrl.getOperands());
          continue;
        }
        if (redundant.any()) {
          // A reduced control can expose another known flip, or a CX
          // that copies a bit. Visit the replacement in wire order.
          auto* prev = op.getPrevNode();
          removeRedundantControls(ctrl, std::move(redundant), *rewriter);
          if (trackWires) {
            it = prev != nullptr ? std::next(prev->getIterator())
                                 : block.begin();
          }
          continue;
        }
      }
      if (!trackWires) {
        for (auto input : ctrl.getOperands()) {
          known.erase(input);
        }
        continue;
      }
      if (isCX(ctrl) && !disabled && redundant.none()) {
        auto bit = known.lookup(ctrl.getInputControl(0));
        auto targetBit = known.lookup(ctrl.getInputTarget(0));
        if (bit.source && targetBit.source == bit.source) {
          // XOR of two equal or opposite bits is constant.
          const auto state =
              bit.inverted == targetBit.inverted ? State::Zero : State::One;
          known.try_emplace(ctrl.getOutputTarget(0), WireFact{.state = state});
        } else if (targetBit.isBasisState()) {
          if (!bit.source) {
            bit = {.source = ctrl.getOutputControl(0)};
            known.try_emplace(ctrl.getOutputControl(0), bit);
          }
          bit.inverted = bit.inverted != (targetBit.state == State::One);
          known.try_emplace(ctrl.getOutputTarget(0), bit);
        }
      }
      propagate();
      continue;
    }
    if ((rewriter != nullptr && isa<SWAPOp>(op)) ||
        (!trackWires && isa<BarrierOp>(op)) ||
        (trackWires && getLiteralRotationAngle(&op) == 0.)) {
      auto wires = op.getOperands().take_front(op.getNumResults());
      for (auto [i, input] : llvm::enumerate(wires)) {
        auto output = op.getResult(isa<SWAPOp>(op) ? 1U - i : i);
        forward(input, output, /*basisOnly=*/false);
      }
      continue;
    }
    if (op.getNumOperands() == 0) {
      continue;
    }
    auto input = op.getOperand(0);
    auto bit = known.lookup(input);
    if (bit.source) {
      const bool flip = isa<XOp, YOp>(op);
      if (flip || isDiagonalSingleQubitGate(&op)) {
        bit.inverted = bit.inverted != flip;
        known.try_emplace(op.getResult(0), bit);
      }
    } else if (auto state = bit.state; state != State::Unknown) {
      if (const auto* gate = getQubitStateTransition(&op)) {
        if (!trackWires && state == gate->identity) {
          rewriter->replaceOp(&op, input);
          continue;
        }
        for (auto [before, after] : llvm::zip_equal(gate->inputs, ALL_STATES)) {
          if (before == state) {
            known.try_emplace(op.getResult(0), WireFact{.state = after});
            break;
          }
        }
      } else if (isa<ResetOp>(op) && state == State::Zero) {
        rewriter->replaceOp(&op, input);
        continue;
      }
    }
    for (auto operand : op.getOperands()) {
      known.erase(operand);
    }
  }
}

void simplifyResetControls(Block& block, IRRewriter& rewriter,
                           const CompilerTarget* target) {
  WireFacts known;
  simplifyBlock(block, known, &rewriter, true, target);
}

void simplifyKnownControls(Block& block, bool freshInputs) {
  WireFacts known;
  if (freshInputs) {
    CallerQubitStates states;
    for (auto& op : block) {
      if (auto alloc = dyn_cast<AllocOp>(op)) {
        known.try_emplace(alloc.getResult(), WireFact{.state = State::Zero});
      } else if (auto extract = dyn_cast<qtensor::ExtractOp>(op)) {
        auto wire = extract.getResult();
        if (const auto state = states.match(wire, ALL_STATES);
            state != State::Unknown) {
          known.try_emplace(wire, WireFact{.state = state});
        }
      }
    }
  }
  IRRewriter rewriter(block.getParent()->getContext());
  simplifyBlock(block, known, &rewriter, true);
}

static void specialize(func::FuncOp callee, func::FuncOp copy,
                       ArrayRef<Argument> arguments, const Context& context) {
  IRMapping mapping;
  callee.getBody().cloneInto(&copy.getBody(), mapping);
  IRRewriter rewriter(copy.getContext());
  const auto& [inputs, angles] = context;
  rewriter.setInsertionPointToStart(&copy.front());
  for (auto [index, angle] : angles) {
    auto arg = copy.getArgument(index);
    arg.replaceAllUsesWith(
        arith::ConstantOp::create(rewriter, arg.getLoc(), angle));
  }
  // Follow the actual wires in the copy. Removing a disabled control also
  // exposes its unchanged targets to later gates in the same traversal.
  WireFacts known;
  for (auto [arg, state] : llvm::zip_equal(arguments, inputs)) {
    if (state != State::Unknown) {
      known.try_emplace(copy.getArgument(arg.index), WireFact{.state = state});
    }
  }
  if (known.empty()) {
    return;
  }
  for (auto& block : copy.getBody()) {
    simplifyBlock(block, known, &rewriter);
  }
}

static DenseMap<StringAttr, Callee> findCallees(ModuleOp moduleOp) {
  DenseMap<StringAttr, Callee> callees;
  for (auto fn : moduleOp.getOps<func::FuncOp>()) {
    if (fn.isExternal() || mqt::isEntryPoint(fn)) {
      continue;
    }
    Callee callee(fn);
    if (!callee.arguments.empty() || !callee.angleArguments.empty()) {
      callees.try_emplace(fn.getSymNameAttr(), std::move(callee));
    }
  }
  return callees;
}

// Most circuit operations are regionless gates. Visit their block directly.
static void walkCalls(Region& region, bool forward,
                      function_ref<void(CallOpInterface, bool)> visit) {
  for (auto& block : region) {
    for (auto& op : block) {
      auto id = op.getName().getTypeID();
      if (id == TypeID::get<func::CallOp>() || id == TypeID::get<CallOp>()) {
        visit(cast<CallOpInterface>(op), forward);
      } else if (op.getNumRegions() != 0 &&
                 !op.hasTrait<OpTrait::SymbolTable>()) {
        auto power = dyn_cast<PowOp>(op);
        bool forwardBody = forward && id != TypeID::get<InvOp>() &&
                           (!power || power.getExponentValue() == 1.);
        for (auto& child : op.getRegions()) {
          walkCalls(child, forwardBody, visit);
        }
      }
    }
  }
}

namespace {

struct ContextSensitiveSpecialization final
    : impl::ContextSensitiveSpecializationBase<ContextSensitiveSpecialization> {
  using Base::Base;

protected:
  void runOnOperation() override {
    if (maxSpecializations == 0) {
      markAllAnalysesPreserved();
      return;
    }
    auto moduleOp = getOperation();
    auto callees = findCallees(moduleOp);
    std::optional<SymbolTable> symbols;
    if (!callees.empty()) {
      CallerQubitStates states;
      Context context;
      walkCalls(moduleOp.getBodyRegion(), true,
                [&](CallOpInterface call, bool forward) {
                  auto name = cast<SymbolRefAttr>(call.getCallableForCallee())
                                  .getRootReference();
                  if (auto it = callees.find(name); it != callees.end()) {
                    it->second.specializeCall(call, forward ? &states : nullptr,
                                              context, maxSpecializations,
                                              symbols);
                  }
                });
    }
    if (!symbols) {
      markAllAnalysesPreserved();
      return;
    }
    // Copy bodies after all original calls have their final targets. This also
    // specializes calls inside a copy when its callee appears later in the IR.
    for (auto& [name, callee] : callees) {
      for (auto& [context, copy] : callee.copies) {
        specialize(callee.function, copy, callee.arguments, context);
      }
    }
  }
};

} // namespace
} // namespace mlir::qco
