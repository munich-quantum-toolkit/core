/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Casting.h"

#include <cstdint>

namespace mlir::qco {

/// Branches pass each linear operand through the same argument and result slot.
template <typename BranchOp> LogicalResult verifyBranch(BranchOp op) {
  auto inputs = op.getInputQubits();
  if (!llvm::equal(inputs.getTypes(), op.getLinearResults().getTypes())) {
    return op.emitOpError(
        "linear results must match the inputs in number and type");
  }
  for (Region* region : op.getRegions()) {
    if (!llvm::equal(inputs.getTypes(), region->getArgumentTypes())) {
      return op.emitOpError("argument types in region ")
             << region->getRegionNumber() << " must match the linear inputs";
    }
  }
  if (llvm::any_of(op.getClassicalResults().getTypes(), isLinearQubitType)) {
    return op.emitOpError("classical results must not use QCO linear types");
  }
  llvm::SmallPtrSet<Value, 4> seen;
  for (Value input : inputs) {
    if (!seen.insert(input).second) {
      return op.emitOpError("linear inputs must be unique");
    }
  }
  return success();
}

inline Region& selectedRegion(IfOp op, IntegerAttr selector) {
  return selector.getValue().isZero() ? op.getElseRegion() : op.getThenRegion();
}

inline Region& selectedRegion(IndexSwitchOp op, IntegerAttr selector) {
  for (auto [key, region] :
       llvm::zip_equal(op.getCases(), op.getCaseRegions())) {
    if (key == selector.getInt()) {
      return region;
    }
  }
  return op.getDefaultRegion();
}

template <typename BranchOp>
LogicalResult foldStaticBranch(BranchOp op, PatternRewriter& rewriter) {
  IntegerAttr selector;
  if (!matchPattern(op->getOperand(0), m_Constant(&selector))) {
    return failure();
  }
  auto& block = selectedRegion(op, selector).front();
  auto* yield = block.getTerminator();
  rewriter.inlineBlockBefore(&block, op, op.getInputQubits());
  rewriter.replaceOp(op, yield->getOperands());
  rewriter.eraseOp(yield);
  return success();
}

/// Drop dead classical results and their yields, preserving the linear wires.
template <typename Op>
LogicalResult removeUnusedClassicalResults(Op op, PatternRewriter& rewriter) {
  auto classical = op.getClassicalResults();
  if (classical.empty()) {
    return failure();
  }
  llvm::BitVector dead(op.getNumResults());
  for (OpResult result : classical) {
    if (result.use_empty()) {
      dead.set(result.getResultNumber());
    }
  }
  if (dead.none()) {
    return failure();
  }
  const auto remaining = static_cast<int32_t>(classical.size() - dead.count());
  for (Region& region : op->getRegions()) {
    auto* yield = region.front().getTerminator();
    rewriter.modifyOpInPlace(yield, [&] { yield->eraseOperands(dead); });
  }
  auto replacement = cast<Op>(rewriter.eraseOpResults(op, dead));
  rewriter.modifyOpInPlace(replacement, [&] {
    replacement.getProperties().resultSegmentSizes[0] = remaining;
  });
  return success();
}

} // namespace mlir::qco
