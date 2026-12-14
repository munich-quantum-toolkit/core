/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/STLExtras.h"

#include <utility>

namespace mlir::mqt {
#define GEN_PASS_DEF_REMOVEUNUSEDQUBITS
#include "mqt/Dialect/MQT/Transforms/Passes.h.inc"

// Tensor cleanup can start at an insert followed by an extract,
// or when an extracted qubit goes straight back into its tensor.
static WalkResult findUnusedQubits(Operation* op) {
  if (auto extract = dyn_cast<qtensor::ExtractOp>(op);
      extract && extract.getTensor().getDefiningOp<qtensor::InsertOp>()) {
    return WalkResult::interrupt();
  }
  if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
    auto source = insert.getScalar().getDefiningOp<qtensor::ExtractOp>();
    if (source && source.getOutTensor() == insert.getDest()) {
      return WalkResult::interrupt();
    }
  }
  if (isa<qc::DeallocOp, qco::SinkOp, qtensor::DeallocOp>(op)) {
    auto value = op->getOperand(0);
    if (value.hasOneUse() &&
        isa_and_present<qc::AllocOp, qco::AllocOp, qtensor::AllocOp>(
            value.getDefiningOp())) {
      return WalkResult::interrupt();
    }
  }
  return WalkResult::advance();
}

static void configureCleanup(ModuleOp moduleOp, RewritePatternSet& patterns,
                             GreedyRewriteConfig& config) {
  auto* context = patterns.getContext();
  for (auto* dialect : context->getLoadedDialects()) {
    dialect->getCanonicalizationPatterns(patterns);
  }
  for (auto op : context->getRegisteredOperations()) {
    op.getCanonicalizationPatterns(patterns, context);
  }
  config.setUseTopDownTraversal();
  moduleOp.getBody()->walk([&](Operation* op) {
    // The driver already removes dead operations in single-block SSA regions.
    // Module-level graph operations can also form dead cycles.
    if ((op->getParentOp() == moduleOp && op->getNumResults() != 0) ||
        llvm::any_of(op->getRegions(), [](Region& r) {
          return !r.hasOneBlock() || mayBeGraphRegion(r);
        })) {
      config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
    }
    // The folder merges constants. Two operations cannot consume the
    // same linear operand, and each allocation owns distinct storage.
    if (!config.isCSEBetweenIterationsEnabled() &&
        !llvm::all_of(op->getResultTypes(), qco::isLinearQubitType) &&
        !op->hasTrait<OpTrait::ConstantLike>() &&
        !llvm::any_of(op->getOperandTypes(), qco::isLinearQubitType) &&
        !hasEffect<MemoryEffects::Allocate>(op)) {
      config.enableCSEBetweenIterations();
    }
  });
}

namespace {
template <typename ReleaseOp, typename AllocOp>
struct RemoveUnusedAllocation final : OpRewritePattern<ReleaseOp> {
  using OpRewritePattern<ReleaseOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ReleaseOp op,
                                PatternRewriter& rewriter) const override {
    auto value = op->getOperand(0);
    auto alloc = value.template getDefiningOp<AllocOp>();
    if (!alloc || !value.hasOneUse()) {
      return failure();
    }
    rewriter.eraseOp(op);
    rewriter.eraseOp(alloc);
    return success();
  }
};

struct RemoveUnusedQubits final
    : impl::RemoveUnusedQubitsBase<RemoveUnusedQubits> {
  using Base::Base;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    const bool preserve = preservesProgramQubits(moduleOp);
    if (!canonicalize &&
        (preserve || !moduleOp.walk(findUnusedQubits).wasInterrupted())) {
      markAllAnalysesPreserved();
      return;
    }
    RewritePatternSet patterns(&getContext());
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    if (canonicalize) {
      configureCleanup(moduleOp, patterns, config);
    } else {
      qtensor::ExtractOp::getCanonicalizationPatterns(patterns, &getContext());
      qtensor::InsertOp::getCanonicalizationPatterns(patterns, &getContext());
    }
    if (!preserve) {
      patterns
          .add<RemoveUnusedAllocation<qc::DeallocOp, qc::AllocOp>,
               RemoveUnusedAllocation<qco::SinkOp, qco::AllocOp>,
               RemoveUnusedAllocation<qtensor::DeallocOp, qtensor::AllocOp>>(
              &getContext());
    }
    if (failed(applyPatternsGreedily(moduleOp, std::move(patterns), config)) &&
        (!canonicalize || testConvergence)) {
      signalPassFailure();
    }
  }
};
} // namespace
} // namespace mlir::mqt
