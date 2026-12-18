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
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Dialect/QTensor/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace mlir::qtensor {

#define GEN_PASS_DEF_SHRINKQTENSORTOFITPASS
#include "mqt/Dialect/QTensor/Transforms/Passes.h.inc"

namespace {

struct TensorAccess {
  Operation* operation;
  int64_t index;
};

} // namespace

/// Walk alloc → dealloc and plan all accesses without changing the IR.
[[nodiscard]] static DeallocOp
collectTensorChain(AllocOp allocOp, int64_t tensorSize,
                   llvm::SmallDenseSet<int64_t>& live,
                   SmallVectorImpl<TensorAccess>* accesses = nullptr) {
  auto tensor = allocOp.getResult();
  while (tensor.hasOneUse()) {
    auto* user = *tensor.getUsers().begin();

    if (auto currentDealloc = dyn_cast<DeallocOp>(user)) {
      return currentDealloc;
    }

    Value index;
    if (auto extract = dyn_cast<ExtractOp>(user)) {
      index = extract.getIndex();
      tensor = extract.getOutTensor();
    } else if (auto insert = dyn_cast<InsertOp>(user)) {
      index = insert.getIndex();
      tensor = insert.getResult();
    } else {
      return {};
    }
    const auto slot = getConstantIntValue(index);
    if (!slot || *slot < 0 || *slot >= tensorSize) {
      return {};
    }
    live.insert(*slot);
    if (accesses != nullptr) {
      accesses->push_back({.operation = user, .index = *slot});
    }
  }
  return {};
}

std::optional<int64_t> compactedSize(AllocOp alloc) {
  auto size = getConstantIntValue(alloc.getSize());
  if (!size || *size < 0) {
    return std::nullopt;
  }
  llvm::SmallDenseSet<int64_t> live;
  if (!collectTensorChain(alloc, *size, live)) {
    return size;
  }
  return static_cast<int64_t>(live.size());
}

namespace {

/// Shrink static qtensors by removing never-accessed indices.
///
/// QTensor is linear, so this rewrite follows a single use-def chain.
struct ShrinkStaticQTensor final : OpRewritePattern<AllocOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(AllocOp allocOp,
                                PatternRewriter& rewriter) const override {
    if (mqt::preservesProgramQubits(allocOp)) {
      return failure();
    }

    auto oldSize = getConstantIntValue(allocOp.getSize());
    if (!oldSize || *oldSize <= 0) {
      return failure();
    }
    auto sourceIndices =
        allocOp->getAttrOfType<DenseI64ArrayAttr>(mqt::kSourceQubitIndicesAttr);

    llvm::SmallDenseSet<int64_t> live;
    SmallVector<TensorAccess> accesses;
    auto oldDeallocOp = collectTensorChain(allocOp, *oldSize, live, &accesses);
    if (!oldDeallocOp || live.empty() ||
        std::cmp_equal(live.size(), *oldSize)) {
      return failure();
    }

    SmallVector<int64_t> liveIndices(live.begin(), live.end());
    llvm::sort(liveIndices);
    const auto newSize = static_cast<int64_t>(liveIndices.size());
    DenseMap<int64_t, int64_t> newIndexByOldIndex;
    for (auto [newIndex, oldIndex] : llvm::enumerate(liveIndices)) {
      newIndexByOldIndex.try_emplace(oldIndex, static_cast<int64_t>(newIndex));
    }

    rewriter.setInsertionPoint(allocOp);
    auto size =
        arith::ConstantIndexOp::create(rewriter, allocOp.getLoc(), newSize);
    auto newAlloc =
        AllocOp::create(rewriter, allocOp.getLoc(), size.getResult());
    rewriter.modifyOpInPlace(newAlloc, [&] {
      newAlloc->setDiscardableAttrs(allocOp->getDiscardableAttrDictionary());
      newAlloc->removeAttr(
          mqt::MQTDialect::RegisterViewsAttrHelper::getNameStr());
      if (sourceIndices) {
        SmallVector<int64_t> retained;
        retained.reserve(liveIndices.size());
        for (auto index : liveIndices) {
          retained.push_back(sourceIndices[index]);
        }
        newAlloc->setAttr(mqt::kSourceQubitIndicesAttr,
                          rewriter.getDenseI64ArrayAttr(retained));
      }
    });

    auto currentTensor = newAlloc.getResult();
    for (const auto& access : accesses) {
      const auto mappedIndex = newIndexByOldIndex.at(access.index);
      auto extractOp = dyn_cast<ExtractOp>(access.operation);
      Value index = extractOp ? extractOp.getIndex()
                              : cast<InsertOp>(access.operation).getIndex();
      rewriter.setInsertionPoint(access.operation);
      if (mappedIndex != access.index) {
        index = arith::ConstantIndexOp::create(
            rewriter, access.operation->getLoc(), mappedIndex);
      }
      if (extractOp) {
        auto newExtract = ExtractOp::create(rewriter, extractOp.getLoc(),
                                            currentTensor, index);
        rewriter.replaceAllUsesWith(extractOp.getResult(),
                                    newExtract.getResult());
        currentTensor = newExtract.getOutTensor();
        continue;
      }

      auto insertOp = cast<InsertOp>(access.operation);
      auto newInsert =
          InsertOp::create(rewriter, insertOp.getLoc(), insertOp.getScalar(),
                           currentTensor, index);

      currentTensor = newInsert.getResult();
    }

    rewriter.setInsertionPoint(oldDeallocOp);
    DeallocOp::create(rewriter, oldDeallocOp.getLoc(), currentTensor);

    rewriter.eraseOp(oldDeallocOp);
    for (const auto& access : llvm::reverse(accesses)) {
      rewriter.eraseOp(access.operation);
    }
    rewriter.eraseOp(allocOp);
    return success();
  }
};

struct ShrinkQTensorToFitPass final
    : impl::ShrinkQTensorToFitPassBase<ShrinkQTensorToFitPass> {
protected:
  void runOnOperation() override {
    SmallVector<Operation*> candidates;
    getOperation()->walk([&](AllocOp op) { candidates.push_back(op); });
    if (candidates.empty()) {
      markAllAnalysesPreserved();
      return;
    }
    RewritePatternSet patterns(&getContext());
    patterns.add<ShrinkStaticQTensor>(&getContext());

    GreedyRewriteConfig config;
    config.setScope(&getOperation().getRegion());
    config.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
    bool changed = false;
    if (failed(applyOpPatternsGreedily(candidates, std::move(patterns), config,
                                       &changed))) {
      signalPassFailure();
    } else if (!changed) {
      markAllAnalysesPreserved();
    }
  }
};

} // namespace

} // namespace mlir::qtensor
