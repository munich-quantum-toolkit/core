/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRefMemorySlot.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/MemorySlotInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLExtras.h"

#include <utility>

namespace mlir::mqt {

#define GEN_PASS_DEF_PROMOTECLASSICALMEMORY
#include "mqt/Dialect/MQT/Transforms/Passes.h.inc"

namespace {
struct PromoteClassicalMemory final
    : impl::PromoteClassicalMemoryBase<PromoteClassicalMemory> {
  OpPassManager normalization_{ModuleOp::getOperationName()};
  OpPassManager pipeline_{ModuleOp::getOperationName()};

  explicit PromoteClassicalMemory(PromoteClassicalMemoryOptions options = {})
      : PromoteClassicalMemoryBase(options) {
    // Control-flow cleanup can expose static indices required by promotion.
    normalization_.addPass(createCanonicalizerPass());
    pipeline_.addPass(createSROA());
    pipeline_.addPass(createMem2Reg());
  }

  void getDependentDialects(DialectRegistry& registry) const override {
    registry.insert<arith::ArithDialect, cbit::CBitDialect>();
    memref::registerMemorySlotExternalModels(registry);
    normalization_.getDependentDialects(registry);
    pipeline_.getDependentDialects(registry);
  }

protected:
  void runOnOperation() override {
    bool hasReturnedRegister = false;
    bool mayFold = false;
    const auto local = getOperation().walk([&](Operation* op) {
      // A register returned in its defining block must retain its storage.
      if (isa<cbit::AllocOp>(op) &&
          llvm::any_of(op->getUsers(), [op](Operation* user) {
            return user->getBlock() == op->getBlock() &&
                   isa<func::ReturnOp>(user);
          })) {
        hasReturnedRegister = true;
        return WalkResult::advance();
      }
      // A standalone export can still need control flow, expressions or
      // unused values folded. Live sources and literals need no folding.
      if (!deferOutputFolding && !mayFold) {
        mayFold = op->getNumSuccessors() ||
                  (op->getNumRegions() && isa<RegionBranchOpInterface>(op)) ||
                  (op->getNumResults() && !isa<arith::ConstantOp>(op) &&
                   (isOpTriviallyDead(op) ||
                    (op->getNumOperands() && isMemoryEffectFree(op)) ||
                    isa<cbit::ReadOp, cbit::LoadOp>(op)));
      }
      return isa<PromotableAllocationOpInterface,
                 DestructurableAllocationOpInterface>(op)
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    if (!local.wasInterrupted() && (!hasReturnedRegister || !mayFold)) {
      markAllAnalysesPreserved();
      return;
    }
    if (failed(runPipeline(normalization_, getOperation()))) {
      signalPassFailure();
      return;
    }
    if (!local.wasInterrupted()) {
      return;
    }
    // Only wide snapshots need comparison lowering before promotion.
    const auto wideRead = getOperation().walk([](cbit::ReadOp read) {
      return read.getType().getWidth() > 64 ? WalkResult::interrupt()
                                            : WalkResult::advance();
    });
    if (wideRead.wasInterrupted()) {
      RewritePatternSet comparisons(&getContext());
      cbit::populateRegisterComparisonPatterns(comparisons,
                                               /*forPromotion=*/true);
      if (failed(
              applyPatternsGreedily(getOperation(), std::move(comparisons)))) {
        signalPassFailure();
        return;
      }
    }
    if (failed(runPipeline(pipeline_, getOperation()))) {
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::mqt
