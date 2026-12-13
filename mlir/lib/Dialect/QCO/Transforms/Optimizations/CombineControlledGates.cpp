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
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_COMBINECONTROLLEDGATES
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

/// Infer a control bit from a reset without moving gates or losing phases.
static std::optional<bool> resetControlValue(Value qubit) {
  bool flipped = false;
  // A forwarded control can be reused many times after a long gate chain.
  constexpr size_t maxSteps = 128;
  for (size_t step = 0; step < maxSteps; ++step) {
    auto* gate = qubit.getDefiningOp();
    if (gate == nullptr) {
      break;
    }
    if (isa<ResetOp>(gate)) {
      return flipped;
    }
    if (isa<XOp, YOp>(gate)) {
      flipped = !flipped;
    } else if (!isDiagonalSingleQubitGate(gate)) {
      break;
    }
    qubit = cast<UnitaryOpInterface>(gate).getInputQubit(0);
  }
  return std::nullopt;
}

/// Forward inactive gates and remove controls known to be one.
///
/// The top-down driver follows the forwarded wire into subsequent gates.
static LogicalResult simplifyResetControls(CtrlOp op, PatternRewriter& rewriter,
                                           const CompilerTarget* target) {
  if (!isControlledX(op)) {
    return failure();
  }
  for (auto [index, control] : llvm::enumerate(op.getControlsIn())) {
    const auto bit = resetControlValue(control);
    if (!bit) {
      continue;
    }
    if (target != nullptr && target->supports(op)) {
      return failure();
    }
    if (!*bit) {
      rewriter.replaceOp(op, op.getInputQubits());
      return success();
    }
    auto applyX = [&](Value qubit) {
      return XOp::create(rewriter, op.getLoc(), qubit).getQubitOut();
    };
    if (op.getNumControls() == 1) {
      rewriter.replaceOp(op, {control, applyX(op.getInputTarget(0))});
      return success();
    }
    SmallVector<Value> controls(op.getControlsIn());
    controls.erase(controls.begin() + index);
    auto reduced = CtrlOp::create(rewriter, op.getLoc(), controls,
                                  op.getInputTarget(0), applyX);
    SmallVector<Value> results(reduced.getResults());
    results.insert(results.begin() + index, control);
    rewriter.replaceOp(op, results);
    return success();
  }
  return failure();
}

/// Trace a shared X target through other flips on that wire.
///
/// The outer gates share untouched controls. Each intervening flip
/// therefore commutes with them, even if its own controls are entangled.
static bool canCancelControlledX(CtrlOp first, CtrlOp last) {
  // Keep single-control gates available for decomposed SWAP elision.
  if (first.getNumControls() < 2 || !isControlledX(first) ||
      !isControlledX(last)) {
    return false;
  }
  auto wire = last.getInputTarget(0);
  // Bound repeated searches on long runs of flips with different controls.
  constexpr size_t maxSteps = 128;
  for (size_t step = 0; step < maxSteps; ++step) {
    if (auto x = wire.getDefiningOp<XOp>()) {
      wire = x.getQubitIn();
    } else if (auto ctrl = wire.getDefiningOp<CtrlOp>();
               isControlledX(ctrl) && wire == ctrl.getOutputTarget(0)) {
      wire = ctrl.getInputTarget(0);
    } else {
      break;
    }
    if (wire == first.getOutputTarget(0)) {
      return true;
    }
  }
  return false;
}

namespace {

struct CombineControls final : OpRewritePattern<CtrlOp> {
  CombineControls(MLIRContext* context, const CompilerTarget* target)
      : OpRewritePattern(context), target_(target) {}

  LogicalResult matchAndRewrite(CtrlOp op,
                                PatternRewriter& rewriter) const override {
    if (op.getNumControls() == 0) {
      return failure();
    }
    if (succeeded(simplifyResetControls(op, rewriter, target_))) {
      return success();
    }
    // Look back after the top-down driver has simplified intervening gates.
    auto first = op.getInputControl(0).getDefiningOp<CtrlOp>();
    if (!first || first->getBlock() != op->getBlock() ||
        !llvm::equal(first.getControlsOut(), op.getControlsIn())) {
      return failure();
    }
    const bool adjacent =
        llvm::equal(first.getOutputTargets(), op.getInputTargets());
    if (!adjacent && !canCancelControlledX(first, op)) {
      return failure();
    }
    if (target_ != nullptr) {
      if (target_->supports(first)) {
        return failure();
      }
      for (auto unitary = cast<UnitaryOpInterface>(op.getOperation()); unitary;
           unitary = unitary->getParentOfType<UnitaryOpInterface>()) {
        if (target_->supports(unitary)) {
          return failure();
        }
      }
    }

    if (!adjacent) {
      rewriter.replaceOp(first, first.getInputQubits());
      rewriter.replaceOp(op, op.getInputQubits());
      return success();
    }

    // Linear wires bypass intervening operations; moving the shell preserves
    // parameter dominance and appends each body only once in long chains.
    rewriter.moveOpBefore(first, op);
    rewriter.modifyOpInPlace(first, [&] {
      auto* yield = first.getBody()->getTerminator();
      SmallVector<Value> values(yield->getOperands());
      rewriter.inlineBlockBefore(op.getBody(), yield, values);
      rewriter.eraseOp(yield);
    });
    rewriter.replaceOp(op, first.getResults());
    return success();
  }

private:
  const CompilerTarget* target_;
};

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
    RewritePatternSet patterns(&getContext());
    patterns.add<CombineControls>(&getContext(), target);
    if (failed(applyPatternsGreedily(
            getOperation(), std::move(patterns),
            GreedyRewriteConfig{}.setUseTopDownTraversal()))) {
      signalPassFailure();
    }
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
