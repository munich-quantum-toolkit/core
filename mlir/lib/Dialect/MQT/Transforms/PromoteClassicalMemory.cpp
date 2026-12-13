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
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRefMemorySlot.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/MemorySlotInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include <utility>

namespace mlir::mqt {

#define GEN_PASS_DEF_PROMOTECLASSICALMEMORY
#include "mqt/Dialect/MQT/Transforms/Passes.h.inc"

// A returned register must retain its storage. With only constant-index
// stores there are no reads or access indices to simplify either.
static bool isOutputOnly(cbit::AllocOp allocation) {
  bool returned = false;
  for (auto* user : allocation->getUsers()) {
    if (isa<func::ReturnOp>(user)) {
      returned = true;
      continue;
    }
    auto store = dyn_cast<cbit::StoreOp>(user);
    if (!store || !getConstantIntValue(store.getIndex())) {
      return false;
    }
  }
  return returned;
}

ClassicalWorkAnalysis::ClassicalWorkAnalysis(Operation* operation) {
  bool hasAllocation = false;
  operation->walk([&](Operation* op) {
    hasCalls = hasCalls || isa<CallOpInterface>(op);
    if (op->getNumRegions() != 0) {
      hasControlFlow = hasControlFlow || isa<RegionBranchOpInterface>(op);
      hasConditions = hasConditions || isa<qco::IfOp>(op);
    }
    if (!needsMemoryPromotion && isa<PromotableAllocationOpInterface,
                                     DestructurableAllocationOpInterface>(op)) {
      hasAllocation = true;
      auto reg = dyn_cast<cbit::AllocOp>(op);
      needsMemoryPromotion = !reg || !isOutputOnly(reg);
    }
  });
  // Promotion also folds loop bounds before payload checks. Inlining can
  // turn a register returned by a helper into a local allocation.
  if (hasAllocation && (hasControlFlow || hasCalls)) {
    needsMemoryPromotion = true;
  }
}

namespace {
struct PromoteClassicalMemory final
    : impl::PromoteClassicalMemoryBase<PromoteClassicalMemory> {
  using PromoteClassicalMemoryBase::PromoteClassicalMemoryBase;
  OpPassManager normalization_{ModuleOp::getOperationName()};
  OpPassManager pipeline_{ModuleOp::getOperationName()};

  PromoteClassicalMemory() {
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
    if (!getAnalysis<ClassicalWorkAnalysis>().needsMemoryPromotion) {
      markAllAnalysesPreserved();
      return;
    }
    if (failed(runPipeline(normalization_, getOperation()))) {
      signalPassFailure();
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
