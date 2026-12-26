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
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <utility>

namespace mlir::qc {

#define GEN_PASS_DEF_SHRINKQUBITREGISTERSPASS
#include "mqt/Dialect/QC/Transforms/Passes.h.inc"

/// Shrink static qubit registers to actually read indices.
static bool shrink(memref::DeallocOp op, IRRewriter& rewriter) {
  if (mqt::preservesProgramQubits(op)) {
    return false;
  }

  auto allocOp = op.getMemref().getDefiningOp<memref::AllocOp>();
  if (!allocOp) {
    return false;
  }

  auto type = allocOp.getType();
  if (type.getRank() != 1 || !type.hasStaticShape() ||
      !isa<QubitType>(type.getElementType()) ||
      !type.getLayout().isIdentity() || type.getMemorySpace()) {
    return false;
  }

  SmallVector<std::pair<memref::LoadOp, int64_t>> loads;
  mqt::detail::RegisterSlots slots;
  for (auto* user : op.getMemref().getUsers()) {
    if (user == op.getOperation()) {
      continue;
    }
    auto loadOp = dyn_cast<memref::LoadOp>(user);
    if (!loadOp) {
      return false;
    }
    auto index = getConstantIntValue(loadOp.getIndices().front());
    if (!index || *index < 0 || *index >= type.getDimSize(0)) {
      return false;
    }
    loads.emplace_back(loadOp, *index);
    if (!loadOp.getResult().use_empty()) {
      slots.try_emplace(*index, 0);
    }
  }
  if (slots.empty()) {
    for (auto [load, index] : loads) {
      rewriter.eraseOp(load);
    }
    rewriter.eraseOp(op);
    rewriter.eraseOp(allocOp);
    return true;
  }
  if (std::cmp_equal(slots.size(), type.getDimSize(0))) {
    return false;
  }

  rewriter.setInsertionPoint(allocOp);
  auto resized = MemRefType::get({static_cast<int64_t>(slots.size())},
                                 type.getElementType());
  auto newAlloc = memref::AllocOp::create(rewriter, allocOp.getLoc(), resized,
                                          allocOp.getAlignmentAttr());
  mqt::detail::compactRegister(allocOp, newAlloc, slots);
  for (auto [load, index] : loads) {
    if (load.getResult().use_empty()) {
      rewriter.eraseOp(load);
    } else if (const auto mapped = slots.at(index); mapped != index) {
      rewriter.setInsertionPoint(load);
      Value replacement =
          arith::ConstantIndexOp::create(rewriter, load.getLoc(), mapped);
      rewriter.modifyOpInPlace(load, [&] {
        load.getIndicesMutable().assign(replacement);
        // The old alignment was a promise about a different offset.
        load.removeAlignmentAttr();
      });
    }
  }
  rewriter.replaceOp(allocOp, newAlloc);
  return true;
}

namespace {
struct ShrinkQubitRegistersPass final
    : impl::ShrinkQubitRegistersPassBase<ShrinkQubitRegistersPass> {
protected:
  void runOnOperation() override {
    SmallVector<memref::DeallocOp> candidates;
    getOperation()->walk(
        [&](memref::DeallocOp op) { candidates.push_back(op); });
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
} // namespace mlir::qc
