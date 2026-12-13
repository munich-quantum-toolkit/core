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
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <numbers>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_COMBINECONTROLLEDGATES
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {

// Keep a decomposition intact until its replacement is proven. In particular,
// a two-qubit input can skip multi-control lowering in the target pipeline.
struct Toffoli {
  std::array<Value, 3> outputs;
  Operation* anchor = nullptr;
  SmallVector<Operation*, 1> ops;

  // Read live operands, as an earlier proof may have rewritten a producer.
  [[nodiscard]] std::array<Value, 3> inputs() const {
    const auto operands = anchor->getOperands();
    if (ops.size() == 1) {
      return {operands[0], operands[1], operands[2]};
    }
    // The two controls enter at the second and first CX, the target at H.
    return {operands[0], ops[1]->getOperand(0), ops.front()->getOperand(0)};
  }

  void rewrite(IRRewriter& rewriter, DenseMap<Operation*, Toffoli*>& gates,
               std::optional<unsigned> keepControl) {
    auto replacements = inputs();
    if (keepControl) {
      rewriter.setInsertionPoint(anchor);
      const auto loc = anchor->getLoc();
      auto cx =
          CtrlOp::create(rewriter, loc, ValueRange{replacements[*keepControl]},
                         replacements[2], [&](Value q) {
                           return XOp::create(rewriter, loc, q).getQubitOut();
                         });
      replacements[*keepControl] = cx.getOutputControl(0);
      replacements[2] = cx.getOutputTarget(0);
    }
    rewriter.replaceAllUsesWith(ValueRange(outputs), ValueRange(replacements));
    for (auto* op : llvm::reverse(ops)) {
      gates.erase(op);
      rewriter.eraseOp(op);
    }
    ops.clear();
  }

  template <typename Gate> bool take(Value& wire) {
    auto gate = dyn_cast<Gate>(*wire.user_begin());
    if (!gate || gate->getBlock() != ops.front()->getBlock()) {
      return false;
    }
    ops.push_back(gate);
    wire = gate.getQubitOut();
    return true;
  }

  bool takeCX(Value& control, Value& target) {
    auto gate = dyn_cast<CtrlOp>(*target.user_begin());
    if (!isCX(gate) || gate->getBlock() != ops.front()->getBlock() ||
        gate.getInputTarget(0) != target ||
        (control && gate.getInputControl(0) != control)) {
      return false;
    }
    ops.push_back(gate);
    control = gate.getOutputControl(0);
    target = gate.getOutputTarget(0);
    return true;
  }

  bool match(Operation& op) {
    ops.push_back(&op);
    if (auto ctrl = dyn_cast<CtrlOp>(op)) {
      if (ctrl.getNumControls() != 2 || !isControlledX(ctrl)) {
        return false;
      }
      llvm::copy(ctrl.getResults(), outputs.begin());
      anchor = ctrl;
      return true;
    }
    auto& [a, b, t] = outputs;
    t = cast<HOp>(op).getQubitOut();
    if (!takeCX(b, t) || !take<TdgOp>(t) || !takeCX(a, t)) {
      return false;
    }
    // The second CX on the target follows all inputs and precedes all outputs.
    anchor = ops.back();
    return take<TOp>(t) && takeCX(b, t) && take<TdgOp>(t) && takeCX(a, t) &&
           take<TOp>(b) && take<TOp>(t) && take<HOp>(t) && takeCX(a, b) &&
           take<TOp>(a) && take<TdgOp>(b) && takeCX(a, b);
  }
};

/// Compare the original and proposed XORs and phases for control zero.
///
/// For control one, replacing a Toffoli by its CX leaves it unchanged.
/// If no other gate acts conditionally on this control, the same proof
/// shows that both branches agree even if we delete the Toffolis.
struct InactiveControl {
  struct Wire {
    Value tail;
    uint64_t before;
    uint64_t after;
  };
  SmallVector<Wire, 4> wires;
  SmallVector<std::pair<uint64_t, double>> phases;
  bool controlledAction = false;
  bool multipleTargets = false;
  SmallVector<std::pair<Toffoli*, unsigned>> reduced;

  [[nodiscard]] Value shared() const { return wires.front().tail; }

  // Retained actions only need to forward wires already in the proof.
  void follow(ValueRange inputs, ValueRange outputs) {
    for (auto [input, output] : llvm::zip_equal(inputs, outputs)) {
      auto* wire = std::ranges::find(wires, input, &Wire::tail);
      if (wire != wires.end()) {
        wire->tail = output;
      }
    }
  }

  Wire& data(Value input) {
    auto* it = std::ranges::find(wires, input, &Wire::tail);
    if (it != wires.end()) {
      return *it;
    }
    const auto bit = uint64_t{1} << (wires.size() - 1);
    return wires.emplace_back(input, bit, bit);
  }

  // Cancel exact opposites on equal parities without summation or tolerance.
  void addPhase(uint64_t parity, double angle) {
    auto* it = llvm::find(phases, std::pair{parity, -angle});
    if (it == phases.end()) {
      phases.emplace_back(parity, angle);
    } else {
      *it = phases.back();
      phases.pop_back();
    }
  }

  bool advance(Operation* op) {
    if (auto ctrl = dyn_cast<CtrlOp>(op)) {
      // A controlled phase with the operands reversed is also inactive.
      // Controlled RZ is different because RZ applies a phase to |0>.
      const bool reversed =
          ctrl.getNumTargets() == 1 && ctrl.getInputTarget(0) == shared() &&
          llvm::hasSingleElement(ctrl.getBody()->without_terminator()) &&
          isa<POp, ZOp, SOp, SdgOp, TOp, TdgOp>(ctrl.getBody()->front());
      if (reversed || llvm::is_contained(ctrl.getControlsIn(), shared())) {
        controlledAction = true;
      } else {
        if (!isCX(ctrl) || ctrl.getInputTarget(0) == shared()) {
          return false;
        }
        const auto control = data(ctrl.getInputControl(0));
        auto& target = data(ctrl.getInputTarget(0));
        target.before ^= control.before;
        target.after ^= control.after;
      }
      follow(ctrl.getOperands(), ctrl.getResults());
      return true;
    }
    if (!isDiagonalSingleQubitGate(op)) {
      return false;
    }
    auto phase = cast<UnitaryOpInterface>(op);
    auto& wire = data(phase.getInputQubit(0));
    wire.tail = phase.getOutputQubit(0);
    if (wire.before == wire.after || isa<IdOp>(op)) {
      return true;
    }
    const auto angle = TypeSwitch<Operation*, std::optional<double>>(op)
                           .Case<POp, RZOp>([](auto gate) {
                             return mqt::valueToDouble(gate.getTheta());
                           })
                           .Case([](TOp) { return std::numbers::pi / 4; })
                           .Case([](TdgOp) { return -std::numbers::pi / 4; })
                           .Case([](SOp) { return std::numbers::pi / 2; })
                           .Case([](SdgOp) { return -std::numbers::pi / 2; })
                           .Default([](auto*) { return std::nullopt; });
    if (!angle || !std::isfinite(*angle)) {
      return false;
    }
    addPhase(wire.before, -*angle);
    addPhase(wire.after, *angle);
    return true;
  }

  bool tryReduce(Toffoli& first, unsigned i, bool sameTarget, bool routing,
                 DenseMap<Operation*, Toffoli*>& gates, IRRewriter& rewriter) {
    // The shared control is zero. Only the proposed CX flips the target.
    wires.push_back({first.outputs[i], 0, 0});
    wires.push_back({first.outputs[2], 1, 1U ^ 2U});
    wires.push_back({first.outputs[1 - i], 2, 2});
    reduced.emplace_back(&first, 1 - i);
    // A CX can add two data wires. The shared control needs no parity bit.
    for (unsigned step = 1; step < 128 && wires.size() <= 63; ++step) {
      Operation* next = nullptr;
      for (auto& w : wires) {
        auto* op = *w.tail.user_begin();
        if (auto* gate = gates.lookup(op)) {
          op = gate->anchor;
        }
        // A difference cannot disappear before this wire's next use.
        if (op->getBlock() != first.anchor->getBlock() ||
            (w.before != w.after && !isa<CtrlOp>(op) &&
             !isDiagonalSingleQubitGate(op))) {
          return false;
        }
        if (next == nullptr || op->isBeforeInBlock(next)) {
          next = op;
        }
      }
      auto* gate = gates.lookup(next);
      if (gate == nullptr) {
        if (!advance(next)) {
          return false;
        }
        continue;
      }
      const auto inputs = gate->inputs();
      // Keep fanout along a chain of explicit Toffolis available for
      // placement. Isolated pairs and decompositions can still simplify.
      if (routing && step > 1 && first.outputs[2] == inputs[2] &&
          first.ops.size() == 1 && gate->ops.size() == 1 &&
          llvm::any_of(
              cast<CtrlOp>(first.anchor).getControlsIn(),
              [&](Value c) { return gates.contains(c.getDefiningOp()); })) {
        return false;
      }
      const unsigned index = inputs[0] == shared() ? 0U : 1U;
      if (inputs[index] != shared()) {
        return false;
      }
      if (inputs[2] != wires[1].tail) {
        multipleTargets = true;
        if (sameTarget) {
          controlledAction = true;
          follow(inputs, gate->outputs);
          continue;
        }
      }
      const auto a = data(inputs[1 - index]).after;
      data(inputs[2]).after ^= a;
      follow(inputs, gate->outputs);
      reduced.emplace_back(gate, 1 - index);
      if (phases.empty() &&
          llvm::all_of(wires, [](auto& w) { return w.before == w.after; })) {
        for (auto [candidate, control] : reduced) {
          candidate->rewrite(rewriter, gates,
                             controlledAction ? std::optional{control}
                                              : std::nullopt);
        }
        return true;
      }
    }
    return false;
  }
};
} // namespace

static void reduceToffoliControls(Block& block, IRRewriter& rewriter,
                                  bool routing) {
  std::deque<Toffoli> matches;
  DenseMap<Operation*, Toffoli*> gates;
  for (auto& op : block) {
    // Only the final H of a matched expansion can start another one.
    if (!isa<HOp, CtrlOp>(op) || gates.contains(&op)) {
      continue;
    }
    if (Toffoli candidate; candidate.match(op)) {
      auto& gate = matches.emplace_back(std::move(candidate));
      for (auto* member : gate.ops) {
        gates.try_emplace(member, &gate);
      }
    }
  }
  // Prefer reducing the whole network. Splitting a cancelling pair to
  // simplify just one target can leave a more expensive circuit.
  SmallVector<std::pair<Toffoli*, unsigned>> retries;
  for (auto& gate : matches) {
    for (unsigned i : {0U, 1U}) {
      InactiveControl state;
      if (gate.ops.empty() ||
          state.tryReduce(gate, i, false, routing, gates, rewriter)) {
        break;
      }
      if (state.multipleTargets) {
        retries.emplace_back(&gate, i);
      }
    }
  }
  // Try uninterrupted Toffoli runs before crossing another control action.
  std::ranges::stable_partition(retries, [&](auto item) {
    return !item.first->ops.empty() &&
           gates.contains(*item.first->outputs[item.second].user_begin());
  });
  for (auto [gate, i] : retries) {
    if (!gate->ops.empty()) {
      InactiveControl{}.tryReduce(*gate, i, true, routing, gates, rewriter);
    }
  }
}

/// Append a body once, at the point where its parameters are available.
static void combine(CtrlOp op, IRRewriter& rewriter,
                    const CompilerTarget* target, bool nativeToffoli) {
  if (op.getNumControls() == 0) {
    return;
  }
  auto first = op.getInputControl(0).getDefiningOp<CtrlOp>();
  if (!first || first->getBlock() != op->getBlock() ||
      first.getNumControls() != op.getNumControls() ||
      !llvm::equal(first.getOutputQubits(), op.getInputQubits()) ||
      (nativeToffoli && op.getNumControls() == 2 &&
       (isControlledX(first) || isControlledX(op))) ||
      (target != nullptr && target->supports(first))) {
    return;
  }
  if (target != nullptr) {
    for (auto unitary = cast<UnitaryOpInterface>(op.getOperation()); unitary;
         unitary = unitary->getParentOfType<UnitaryOpInterface>()) {
      if (target->supports(unitary)) {
        return;
      }
    }
  }
  rewriter.moveOpBefore(first, op);
  auto* yield = first.getBody()->getTerminator();
  rewriter.inlineBlockBefore(op.getBody(), yield, yield->getOperands());
  rewriter.eraseOp(yield);
  rewriter.replaceOp(op, first.getResults());
}

namespace {

struct CombineControlledGates final
    : impl::CombineControlledGatesBase<CombineControlledGates> {
  using Base::Base;

  CombineControlledGates() = default;

  explicit CombineControlledGates(const CompilerTarget& target)
      : target_(target) {}

protected:
  void runOnOperation() override {
    const auto* target = target_ ? &*target_ : nullptr;
    if (useTarget) {
      const auto& environment = getAnalysis<TargetEnvironmentAnalysis>();
      if (!environment) {
        getOperation().emitError()
            << "expected a valid mqt.target_env: " << environment.error();
        signalPassFailure();
        return;
      }
      target = &environment.environment().target();
    }
    // Keep CCX if even one triple supports it before placement.
    const bool nativeToffoli =
        target != nullptr && (target->supportsOperation("ccx", 3, 0) ||
                              target->supportsOperation("x", 3, 0));
    const auto basis =
        target != nullptr ? target->synthesisBasis() : std::nullopt;
    const bool reduce =
        target == nullptr || (!nativeToffoli && basis && basis->entangler);
    const bool routing =
        target != nullptr && target->connectivityKind() !=
                                 CompilerTarget::Connectivity::Kind::AllToAll;
    // Site-specific control groups need the placement-aware native checks
    // in decomposition before we can change their arity.
    const bool uniform =
        target == nullptr || target->hasUniformOperationSupport();
    IRRewriter rewriter(&getContext());
    getOperation().walk<WalkOrder::PreOrder>([&](Block* block) {
      if (mayBeGraphRegion(*block->getParent())) {
        return;
      }
      if (reduce && isa<func::FuncOp>(block->getParentOp())) {
        reduceToffoliControls(*block, rewriter, routing);
      }
      if (uniform && !isa<UnitaryOpInterface>(block->getParentOp())) {
        if (!block->getOps<ResetOp>().empty()) {
          simplifyResetControls(*block, rewriter, target);
        }
        cancelCommutingPairs(*block, rewriter, /*multi=*/true, target);
      }
      for (auto op : llvm::make_early_inc_range(block->getOps<CtrlOp>())) {
        combine(op, rewriter, target, nativeToffoli);
      }
    });
  }

private:
  std::optional<CompilerTarget> target_;
};

} // namespace

std::unique_ptr<Pass>
createCombineControlledGates(const CompilerTarget& target) {
  return std::make_unique<CombineControlledGates>(target);
}

} // namespace mlir::qco
