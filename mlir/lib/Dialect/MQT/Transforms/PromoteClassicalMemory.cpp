/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/Transforms/LegalizePayloadControlFlow.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Dialect/Affine/Transforms/Transforms.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/IR/MemRefMemorySlot.h"
#include "mlir/Dialect/MemRef/Transforms/ComposeSubView.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/MemorySlotInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/SROA.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <utility>

namespace mlir::mqt {

#define GEN_PASS_DEF_PROMOTECLASSICALMEMORY
#include "mqt/Dialect/MQT/Transforms/Passes.h.inc"

LogicalResult
lowerArrayCopies(ModuleOp moduleOp,
                 function_ref<bool(MemRefType, MemRefType)> keepCopy) {
  const auto result = moduleOp.walk([&](memref::CopyOp copy) {
    auto source = dyn_cast<MemRefType>(copy.getSource().getType());
    auto target = dyn_cast<MemRefType>(copy.getTarget().getType());
    if (!source || !target) {
      copy.emitError("array copies require ranked storage");
      return WalkResult::interrupt();
    }
    if (source.hasStaticShape() && source.getNumElements() == 0) {
      copy.erase();
      return WalkResult::advance();
    }
    if (keepCopy && keepCopy(source, target)) {
      return WalkResult::advance();
    }
    ImplicitLocOpBuilder builder(copy.getLoc(), copy.getOperation());
    SmallVector<Value> sizes;
    for (int64_t dim = 0; dim < source.getRank(); ++dim) {
      sizes.push_back(
          builder.createOrFold<memref::DimOp>(copy.getSource(), dim));
    }
    SmallVector<Value> zeros(sizes.size(),
                             arith::ConstantIndexOp::create(builder, 0));
    SmallVector<Value> steps(sizes.size(),
                             arith::ConstantIndexOp::create(builder, 1));
    scf::buildLoopNest(
        builder, copy.getLoc(), zeros, sizes, steps,
        [&](OpBuilder& nested, Location loc, ValueRange indices) {
          auto value =
              memref::LoadOp::create(nested, loc, copy.getSource(), indices);
          memref::StoreOp::create(nested, loc, value, copy.getTarget(),
                                  indices);
        });
    copy.erase();
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

LogicalResult foldArrayViews(ModuleOp moduleOp) {
  auto* context = moduleOp.getContext();
  RewritePatternSet patterns(context);
  memref::populateComposeSubViewPatterns(patterns, context);
  memref::populateFoldMemRefAliasOpPatterns(patterns);
  if (failed(applyPatternsGreedily(
          moduleOp, std::move(patterns),
          GreedyRewriteConfig{}.setRegionSimplificationLevel(
              GreedySimplifyRegionLevel::Disabled)))) {
    return moduleOp.emitError("array view folding did not converge");
  }
  // Lower the introduced affine index arithmetic like lower-affine, whose
  // vector patterns cannot apply here and whose dependencies load vector.
  RewritePatternSet lowering(context);
  populateAffineToStdConversionPatterns(lowering);
  affine::populateAffineExpandIndexOpsPatterns(lowering);
  ConversionTarget target(*context);
  target.addLegalDialect<arith::ArithDialect, memref::MemRefDialect,
                         scf::SCFDialect>();
  return applyPartialConversion(moduleOp, target, std::move(lowering));
}

// Standalone export still relies on normalization outside straight-line
// circuits with literal parameters. Even a resultless operation can fold.
static bool isSimpleCircuitOp(Operation* op) {
  if (isa_and_nonnull<qc::QCDialect>(op->getDialect())) {
    // A modifier ending in a gate cannot have an empty body.
    return !isa<qc::YieldOp>(op) ||
           isa_and_nonnull<qc::UnitaryOpInterface>(op->getPrevNode());
  }
  if (isa<arith::ConstantOp>(op)) {
    return true;
  }
  if (auto function = dyn_cast<func::FuncOp>(op)) {
    return function.getBody().hasOneBlock();
  }
  if (isa<memref::AllocOp, memref::LoadOp>(op)) {
    return llvm::any_of(op->getUsers(), [](Operation* user) {
      return !isa<memref::DeallocOp>(user);
    });
  }
  return isa<ModuleOp, func::CallOp, func::ReturnOp, memref::DeallocOp,
             cbit::StoreOp, cbit::WriteOp>(op);
}

namespace {
struct PromoteClassicalMemory final
    : impl::PromoteClassicalMemoryBase<PromoteClassicalMemory> {
  using PromoteClassicalMemoryBase::PromoteClassicalMemoryBase;

  void getDependentDialects(DialectRegistry& registry) const override {
    registry.insert<arith::ArithDialect, cbit::CBitDialect>();
    memref::registerMemorySlotExternalModels(registry);
  }

  bool requiresRegisterEquality() {
    const auto& target = getAnalysis<TargetEnvironmentAnalysis>();
    return target && PayloadControlSupport::forPayload(
                         target.environment().payloadSpecification())
                         .requiresRegisterEquality();
  }

protected:
  void runOnOperation() override {
    bool hasReturnedRegister = false;
    bool simple = true;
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
      simple = simple && (deferOutputFolding || isSimpleCircuitOp(op));
      return isa<PromotableAllocationOpInterface,
                 DestructurableAllocationOpInterface>(op)
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    if (!local.wasInterrupted() && (!hasReturnedRegister || simple)) {
      markAllAnalysesPreserved();
      return;
    }
    // Control-flow cleanup can expose static indices required by promotion.
    OpPassManager normalization(ModuleOp::getOperationName());
    normalization.addPass(createCanonicalizerPass(CanonicalizerPassOptions{
        .regionSimplifyLevel = GreedySimplifyRegionLevel::Disabled,
    }));
    if (failed(runPipeline(normalization, getOperation()))) {
      return signalPassFailure();
    }
    if (!local.wasInterrupted()) {
      return;
    }
    // Only wide snapshots need comparison lowering before promotion.
    bool packed = false;
    const auto wideRead = getOperation().walk([&](cbit::ReadOp read) {
      packed |= read.getType().getWidth() > 1;
      return read.getType().getWidth() > 64 ? WalkResult::interrupt()
                                            : WalkResult::advance();
    });
    if (wideRead.wasInterrupted()) {
      RewritePatternSet comparisons(&getContext());
      cbit::populateRegisterComparisonPatterns(comparisons,
                                               /*forPromotion=*/true);
      if (failed(applyPatternsGreedily(
              getOperation(), std::move(comparisons),
              GreedyRewriteConfig{}.setRegionSimplificationLevel(
                  GreedySimplifyRegionLevel::Disabled)))) {
        return signalPassFailure();
      }
    }
    OpPassManager promotion(ModuleOp::getOperationName());
    if (packed && requiresRegisterEquality()) {
      // Splitting the register would turn equality into a comparison of
      // shifted and packed bits, which some devices cannot execute.
      SmallVector<DestructurableAllocationOpInterface> allocators;
      getOperation().walk([&](DestructurableAllocationOpInterface op) {
        if (!isa<cbit::AllocOp>(op) ||
            llvm::none_of(op->getUsers(), [](Operation* user) {
              return isa<cbit::ReadOp>(user);
            })) {
          allocators.push_back(op);
        }
      });
      OpBuilder builder(&getContext());
      (void)tryToDestructureMemorySlots(allocators, builder,
                                        DataLayout::closest(getOperation()));
    } else {
      promotion.addPass(createSROA());
    }
    promotion.addPass(createMem2Reg());
    if (failed(runPipeline(promotion, getOperation()))) {
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::mqt
