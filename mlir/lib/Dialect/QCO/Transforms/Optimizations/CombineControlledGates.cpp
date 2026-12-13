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
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "ToffoliMatch.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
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

// A Toffoli can be a single modifier or a set of gates interleaved with
// independent work. Its anchor lies between all three inputs and outputs.
struct ControlStep {
  Operation* op;
  detail::DecomposedToffoli* expansion = nullptr;

  [[nodiscard]] bool isToffoli() const {
    auto ctrl = dyn_cast<CtrlOp>(op);
    return expansion != nullptr ||
           (ctrl && ctrl.getNumControls() == 2 && isControlledX(ctrl));
  }

  [[nodiscard]] Value input(unsigned i) const {
    return expansion != nullptr ? expansion->inputs[i] : op->getOperand(i);
  }

  [[nodiscard]] Value output(unsigned i) const {
    return expansion != nullptr ? expansion->outputs[i] : op->getResult(i);
  }

  void dropControl(IRRewriter& rewriter) const {
    rewriter.setInsertionPoint(op);
    auto cx = CtrlOp::create(
        rewriter, op->getLoc(), ValueRange{input(1)}, input(2),
        [&](Value target) {
          return XOp::create(rewriter, op->getLoc(), target).getQubitOut();
        });
    rewriter.replaceAllUsesWith(output(0), input(0));
    rewriter.replaceAllUsesWith(output(1), cx.getOutputControl(0));
    rewriter.replaceAllUsesWith(output(2), cx.getOutputTarget(0));
    if (expansion != nullptr) {
      for (auto* gate : llvm::reverse(expansion->ops)) {
        rewriter.eraseOp(gate);
      }
    } else {
      rewriter.eraseOp(op);
    }
  }
};

/// Check the branch in which the shared control is zero. Each removed
/// control introduces a CX there. Track the resulting XORs and the phase
/// difference relative to the original circuit. The other branch is unchanged.
struct InactiveControl {
  struct Wire {
    Value tail;
    uint64_t parity;
  };
  SmallVector<Wire, 8> wires;
  SmallVector<std::pair<uint64_t, double>, 8> phases;
  Value shared;

  size_t forward(Value input, Value output) {
    auto* it =
        llvm::find_if(wires, [&](const Wire& w) { return w.tail == input; });
    if (it != wires.end()) {
      it->tail = output;
      return static_cast<size_t>(it - wires.begin());
    }
    const auto index = wires.size();
    wires.push_back({output, uint64_t{1} << index});
    return index;
  }

  // Cancel only exact opposite contributions on the same parity. No
  // floating-point summation or tolerance is needed.
  void addPhase(uint64_t parity, double angle) {
    auto* it = llvm::find(phases, std::pair{parity, -angle});
    if (it == phases.end()) {
      phases.emplace_back(parity, angle);
    } else {
      *it = phases.back();
      phases.pop_back();
    }
  }

  bool advance(ControlStep gate) {
    // At most two new data wires can enter at a step.
    if (wires.size() > 62) {
      return false;
    }
    if (gate.isToffoli()) {
      if (gate.input(0) != shared) {
        return false;
      }
      shared = gate.output(0);
      const auto a = forward(gate.input(1), gate.output(1));
      const auto b = forward(gate.input(2), gate.output(2));
      wires[b].parity ^= wires[a].parity;
      return true;
    }
    if (auto ctrl = dyn_cast<CtrlOp>(gate.op)) {
      if (ctrl.getNumControls() != 1 || ctrl.getNumTargets() != 1) {
        return false;
      }
      if (gate.input(0) == shared) {
        shared = gate.output(0);
        forward(gate.input(1), gate.output(1));
        return true;
      }
      // A phase on |0> must be exactly one, also when the control
      // itself carries a parity. This excludes controlled RZ.
      if (gate.input(1) == shared &&
          llvm::hasSingleElement(ctrl.getBody()->without_terminator()) &&
          isa<POp, ZOp, SOp, SdgOp, TOp, TdgOp>(ctrl.getBody()->front())) {
        shared = gate.output(1);
        forward(gate.input(0), gate.output(0));
        return true;
      }
      return false;
    }
    if (!isDiagonalSingleQubitGate(gate.op)) {
      return false;
    }
    auto phase = cast<UnitaryOpInterface>(gate.op);
    auto in = phase.getInputQubit(0);
    auto out = phase.getOutputQubit(0);
    if (in == shared) {
      shared = out;
      return true;
    }
    const auto index = forward(in, out);
    const auto initial = uint64_t{1} << index;
    if (initial == wires[index].parity || isa<IdOp>(gate.op)) {
      return true;
    }
    const auto angle = TypeSwitch<Operation*, std::optional<double>>(gate.op)
                           .Case<POp, RZOp>([](auto op) {
                             return mqt::valueToDouble(op.getTheta());
                           })
                           .Case([](TOp) { return std::numbers::pi / 4; })
                           .Case([](TdgOp) { return -std::numbers::pi / 4; })
                           .Case([](SOp) { return std::numbers::pi / 2; })
                           .Case([](SdgOp) { return -std::numbers::pi / 2; })
                           .Default([](auto*) { return std::nullopt; });
    if (!angle || !std::isfinite(*angle)) {
      return false;
    }
    addPhase(initial, -*angle);
    addPhase(wires[index].parity, *angle);
    return true;
  }

  [[nodiscard]] bool restored() const {
    if (!phases.empty()) {
      return false;
    }
    return llvm::all_of(llvm::enumerate(wires), [](auto item) {
      return item.value().parity == (uint64_t{1} << item.index());
    });
  }
};

} // namespace

/// Three Toffolis can implement a controlled swap. Its two outer
/// gates need no shared control because the middle gate is then inactive.
static bool isControlledSwap(ArrayRef<ControlStep> steps) {
  if (steps.size() < 3 || !steps[1].isToffoli() || !steps[2].isToffoli()) {
    return false;
  }
  for (size_t i = 1; i < 3; ++i) {
    auto prev = steps[i - 1];
    auto next = steps[i];
    if (prev.output(0) != next.input(0) || prev.output(1) != next.input(2) ||
        prev.output(2) != next.input(1)) {
      return false;
    }
  }
  return true;
}

/// Placement has not yet resolved site restrictions. Keep a native Toffoli
/// even if only one tuple supports it. Otherwise require a basis for CX.
static bool canReduceToffolis(const CompilerTarget& target) {
  const auto basis = target.synthesisBasis();
  return basis && basis->entangler &&
         llvm::none_of(target.operations(), [](const auto& operation) {
           const auto name = operation.canonicalName();
           return (name == "ccx" || name == "x") &&
                  operation.arity().accepts(3);
         });
}

static void reduceToffoliControls(Block& block, IRRewriter& rewriter) {
  // Keep the matches at stable addresses. The map only holds gates we
  // have yet to visit. A null entry skips a non-anchor member.
  std::deque<detail::DecomposedToffoli> expansions;
  DenseMap<Operation*, detail::DecomposedToffoli*> members;
  SmallVector<ControlStep> steps;
  for (auto& op : block) {
    if (auto h = dyn_cast<HOp>(op); h && !members.contains(h)) {
      if (auto match = detail::matchDecomposedToffoli(h);
          match && llvm::none_of(match->ops, [&](Operation* gate) {
            return members.contains(gate);
          })) {
        auto& stored = expansions.emplace_back(std::move(*match));
        for (auto* member : stored.ops) {
          members.try_emplace(member,
                              member == stored.anchor ? &stored : nullptr);
        }
      }
    }
    const auto it = members.find(&op);
    if (it != members.end()) {
      if (it->second != nullptr) {
        steps.push_back({&op, it->second});
      }
      members.erase(it);
      continue;
    }
    // A newly extracted wire cannot alias a live scalar qubit.
    if (op.hasTrait<OpTrait::ConstantLike>() || isa<qtensor::ExtractOp>(op)) {
      continue;
    }
    ControlStep step{&op};
    if (!steps.empty() || step.isToffoli()) {
      steps.push_back(step);
    }
  }

  SmallVector<ControlStep> reduce;
  for (size_t i = 0; i < steps.size();) {
    auto rest = ArrayRef(steps).drop_front(i);
    if (!rest.front().isToffoli()) {
      ++i;
      continue;
    }
    if (isControlledSwap(rest)) {
      reduce.push_back(rest[0]);
      reduce.push_back(rest[2]);
      i += 3;
      continue;
    }
    InactiveControl state;
    state.shared = rest.front().input(0);
    size_t length = 0;
    for (auto [index, step] : llvm::enumerate(rest.take_front(128))) {
      if (!state.advance(step)) {
        break;
      }
      if (step.isToffoli() && state.restored()) {
        length = index + 1;
      }
    }
    for (auto step : rest.take_front(length)) {
      if (step.isToffoli()) {
        reduce.push_back(step);
      }
    }
    i += std::max<size_t>(length, 1);
  }
  // Rewrite consumers before producers, keeping every saved input valid.
  for (auto step : llvm::reverse(reduce)) {
    step.dropControl(rewriter);
  }
}

/// Append a body once, at the point where its parameters are available.
static void combine(CtrlOp op, IRRewriter& rewriter,
                    const CompilerTarget* target) {
  if (op.getNumControls() == 0) {
    return;
  }
  auto first = op.getInputControl(0).getDefiningOp<CtrlOp>();
  if (!first || first->getBlock() != op->getBlock() ||
      first.getNumControls() != op.getNumControls() ||
      !llvm::equal(first.getOutputQubits(), op.getInputQubits()) ||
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
    if (target == nullptr || canReduceToffolis(*target)) {
      IRRewriter rewriter(&getContext());
      for (auto function : getOperation().getOps<func::FuncOp>()) {
        for (auto& block : function.getBody()) {
          reduceToffoliControls(block, rewriter);
        }
      }
    }
    // Site-specific control groups need the placement-aware native checks
    // in decomposition before we can change their arity.
    const bool uniform =
        target == nullptr || target->hasUniformOperationSupport();
    IRRewriter rewriter(&getContext());
    getOperation().walk<WalkOrder::PreOrder>([&](Block* block) {
      if (mayBeGraphRegion(*block->getParent())) {
        return;
      }
      if (uniform && !isa<UnitaryOpInterface>(block->getParentOp())) {
        if (!block->getOps<ResetOp>().empty()) {
          simplifyResetControls(*block, rewriter, target);
        }
        cancelCommutingPairs(*block, rewriter, /*multi=*/true, target);
      }
      for (auto op : llvm::make_early_inc_range(block->getOps<CtrlOp>())) {
        combine(op, rewriter, target);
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
