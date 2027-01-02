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
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/STLExtras.h"

#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_REMOVEDEADGATES
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

template <typename End>
static LogicalResult eraseDeadGates(End end, PatternRewriter& rewriter) {
  bool changed = false;
  while (auto gate =
             end.getOperand().template getDefiningOp<WireOpInterface>()) {
    if (!llvm::all_of(
            gate->getUsers(),
            [](Operation* user) { return isa<SinkOp, ResetOp>(user); }) ||
        !isMemoryEffectFree(gate)) {
      break;
    }
    // A live classical result would also have a user outside the discard set.
    rewriter.replaceAllUsesWith(gate.getOutputQubits(), gate.getInputQubits());
    rewriter.eraseOp(gate);
    changed = true;
  }
  return success(changed);
}

namespace {

struct RemoveDeadGates final : impl::RemoveDeadGatesBase<RemoveDeadGates> {
  using RemoveDeadGatesBase::RemoveDeadGatesBase;

protected:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add(eraseDeadGates<SinkOp>);
    patterns.add(eraseDeadGates<ResetOp>);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     mqt::localRewriteConfig()))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::qco
