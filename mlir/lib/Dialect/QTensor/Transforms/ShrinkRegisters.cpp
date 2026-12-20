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
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Dialect/QTensor/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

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
[[nodiscard]] static bool
collectTensorChain(AllocOp allocOp, int64_t tensorSize,
                   mqt::detail::RegisterSlots& live,
                   SmallVectorImpl<TensorAccess>* accesses = nullptr) {
  auto tensor = allocOp.getResult();
  while (tensor.hasOneUse()) {
    auto* user = *tensor.getUsers().begin();

    if (isa<DeallocOp>(user)) {
      return true;
    }

    Value index;
    if (auto extract = dyn_cast<ExtractOp>(user)) {
      index = extract.getIndex();
      tensor = extract.getOutTensor();
    } else if (auto insert = dyn_cast<InsertOp>(user)) {
      index = insert.getIndex();
      tensor = insert.getResult();
    } else {
      return false;
    }
    const auto slot = getConstantIntValue(index);
    if (!slot || *slot < 0 || *slot >= tensorSize) {
      return false;
    }
    live.try_emplace(*slot, 0);
    if (accesses != nullptr) {
      accesses->push_back({.operation = user, .index = *slot});
    }
  }
  return false;
}

std::optional<int64_t> compactedSize(AllocOp alloc) {
  auto size = getConstantIntValue(alloc.getSize());
  if (!size || *size < 0) {
    return std::nullopt;
  }
  mqt::detail::RegisterSlots live;
  if (!collectTensorChain(alloc, *size, live)) {
    return size;
  }
  return static_cast<int64_t>(live.size());
}

/// Shrink static qtensors by removing never-accessed indices.
///
/// QTensor is linear, so this rewrite follows a single use-def chain.
static bool shrink(AllocOp allocOp, IRRewriter& rewriter) {
  if (mqt::preservesProgramQubits(allocOp)) {
    return false;
  }

  auto oldSize = getConstantIntValue(allocOp.getSize());
  if (!oldSize || *oldSize <= 0) {
    return false;
  }
  mqt::detail::RegisterSlots slots;
  SmallVector<TensorAccess> accesses;
  if (!collectTensorChain(allocOp, *oldSize, slots, &accesses) ||
      slots.empty() || std::cmp_equal(slots.size(), *oldSize)) {
    return false;
  }
  rewriter.setInsertionPoint(allocOp);
  auto size = arith::ConstantIndexOp::create(
      rewriter, allocOp.getLoc(), static_cast<int64_t>(slots.size()));
  auto newAlloc = AllocOp::create(rewriter, allocOp.getLoc(), size.getResult());
  mqt::detail::compactRegister(allocOp, newAlloc, slots);
  rewriter.replaceOp(allocOp, newAlloc);

  // Replacing each access updates the tensor operand of the next one.
  for (auto [op, slot] : accesses) {
    rewriter.setInsertionPoint(op);
    auto extract = dyn_cast<ExtractOp>(op);
    Value index = extract ? extract.getIndex() : cast<InsertOp>(op).getIndex();
    if (const auto mapped = slots.at(slot); mapped != slot) {
      index = arith::ConstantIndexOp::create(rewriter, op->getLoc(), mapped);
    }
    if (extract) {
      rewriter.replaceOpWithNewOp<ExtractOp>(op, extract.getTensor(), index);
    } else {
      auto insert = cast<InsertOp>(op);
      rewriter.replaceOpWithNewOp<InsertOp>(op, insert.getScalar(),
                                            insert.getDest(), index);
    }
  }
  return true;
}

namespace {
struct ShrinkQTensorToFitPass final
    : impl::ShrinkQTensorToFitPassBase<ShrinkQTensorToFitPass> {
protected:
  void runOnOperation() override {
    SmallVector<AllocOp> candidates;
    getOperation()->walk([&](AllocOp op) { candidates.push_back(op); });
    IRRewriter rewriter(&getContext());
    bool changed = false;
    for (auto op : candidates) {
      changed |= shrink(op, rewriter);
    }
    if (!changed) {
      markAllAnalysesPreserved();
    }
  }
};

} // namespace

} // namespace mlir::qtensor
