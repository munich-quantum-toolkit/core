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
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"

#include <memory>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_COMBINECONTROLLEDGATES
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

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
