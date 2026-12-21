/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_REMOVEDEADGATES
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

/// Check if given quantum operation is unused (i.e., only used by sinks
/// or resets and has no memory effects).
///
/// @param op The operation to check.
/// @return bool True if the operation is unused, false otherwise.
static bool checkDeadGate(Operation* op) {
  if (!isMemoryEffectFree(op)) {
    // This ignores operations and regions that have children with memory
    // effects, which should never be considered dead.
    return false;
  }
  return llvm::all_of(op->getUsers(), [](Operation* user) {
    return isa<SinkOp, ResetOp>(user);
  });
}

/// Search for and remove gates when their outputs are no longer used
/// before the next `ResetOp` or `SinkOp`.
///
/// @param qubit The value that was an input to a `ResetOp` or `SinkOp` from
/// which the search is started.
/// @param rewriter The pattern rewriter.
/// @return LogicalResult Success or failure of the elimination.
static LogicalResult tryEliminateDeadGateValue(Value qubit,
                                               PatternRewriter& rewriter) {
  auto* currentOp = qubit.getDefiningOp();
  auto success = false;
  while (currentOp != nullptr) {
    if (!checkDeadGate(currentOp)) {
      break;
    }

    qubit =
        TypeSwitch<Operation*, Value>(currentOp)
            .Case([&](MeasureOp measureOp) {
              auto newValue = measureOp.getQubitIn();
              rewriter.replaceAllUsesWith(measureOp.getQubitOut(), newValue);
              rewriter.eraseOp(measureOp);
              return newValue;
            })
            .Case([&](IfOp ifOp) {
              auto newValue = ifOp.getInputForOutput(qubit);
              rewriter.replaceAllUsesWith(ifOp.getLinearResults(),
                                          ifOp.getQubits());
              rewriter.eraseOp(ifOp);
              return newValue;
            })
            .Case([&](ResetOp resetOp) {
              auto newValue = resetOp.getQubitIn();
              rewriter.replaceOp(resetOp, resetOp->getOperands());
              return newValue;
            })
            .Case([&](UnitaryOpInterface unitaryOp) {
              auto newValue = unitaryOp.getInputForOutput(qubit);
              rewriter.replaceOp(unitaryOp, unitaryOp.getInputQubits());
              return newValue;
            })
            .Default([](Operation*) { return Value{}; });

    if (qubit == nullptr) {
      break;
    }
    currentOp = qubit.getDefiningOp();
    success = true;
  }
  return mlir::success(success);
}

namespace {

/// Remove dead quantum operations that feed a sink.
struct RemoveDeadGatesBeforeSink final : OpRewritePattern<SinkOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SinkOp op,
                                PatternRewriter& rewriter) const override {
    return tryEliminateDeadGateValue(op.getQubit(), rewriter);
  }
};

/// Remove dead quantum operations that precede a reset.
struct RemoveDeadGatesBeforeReset final : OpRewritePattern<ResetOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ResetOp op,
                                PatternRewriter& rewriter) const override {
    return tryEliminateDeadGateValue(op.getQubitIn(), rewriter);
  }
};

struct RemoveDeadGates final : impl::RemoveDeadGatesBase<RemoveDeadGates> {
  using RemoveDeadGatesBase::RemoveDeadGatesBase;

protected:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<RemoveDeadGatesBeforeSink, RemoveDeadGatesBeforeReset>(
        &getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     mqt::localRewriteConfig()))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::qco
