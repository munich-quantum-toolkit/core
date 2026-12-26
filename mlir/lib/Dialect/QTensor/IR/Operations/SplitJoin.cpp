/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>
#include <optional>
#include <utility>

using namespace mlir;
using namespace mlir::qtensor;

static int64_t extent(Value tensor) {
  return cast<RankedTensorType>(tensor.getType()).getDimSize(0);
}

static Type resized(Value tensor, int64_t size) {
  return cast<RankedTensorType>(tensor.getType()).clone({size});
}

void SplitOp::build(OpBuilder& builder, OperationState& state, Value tensor,
                    Value index) {
  auto cut = getConstantIntValue(index);
  const auto size = extent(tensor);
  if (cut && (*cut < 0 || (!ShapedType::isDynamic(size) && *cut > size))) {
    cut.reset();
  }
  build(builder, state, resized(tensor, cut.value_or(ShapedType::kDynamic)),
        resized(tensor, cut && !ShapedType::isDynamic(size)
                            ? size - *cut
                            : ShapedType::kDynamic),
        tensor, index);
}

static std::optional<int64_t> joinedSize(Value left, Value right) {
  if (ShapedType::isDynamic(extent(left)) ||
      ShapedType::isDynamic(extent(right))) {
    return ShapedType::kDynamic;
  }
  int64_t total = 0;
  if (llvm::AddOverflow(extent(left), extent(right), total) != 0) {
    return std::nullopt;
  }
  return total;
}

using Access = std::pair<Operation*, bool>;

static SplitOp findSplit(Value left, Value right,
                         SmallVectorImpl<Access>* accesses = nullptr) {
  if (mayBeGraphRegion(*left.getParentRegion())) {
    return {};
  }
  auto trace = [&](Value tensor, bool suffix) {
    while (auto* def = tensor.getDefiningOp()) {
      if (!isa<ExtractOp, InsertOp>(def)) {
        break;
      }
      if (accesses) {
        if (!tensor.hasOneUse() || def->getBlock() != left.getParentBlock()) {
          return Value{};
        }
        accesses->emplace_back(def, suffix);
      }
      tensor = isa<ExtractOp>(def) ? cast<ExtractOp>(def).getTensor()
                                   : cast<InsertOp>(def).getDest();
    }
    return tensor;
  };
  auto prefix = trace(left, false);
  auto split = prefix ? prefix.getDefiningOp<SplitOp>() : SplitOp{};
  if (!split || split.getLeft() != prefix ||
      split.getRight() != trace(right, true) ||
      (accesses != nullptr &&
       (!prefix.hasOneUse() || !split.getRight().hasOneUse()))) {
    return {};
  }
  return split;
}

Value JoinOp::getRejoinedTensor() {
  auto split = findSplit(getLeft(), getRight());
  return split ? split.getTensor() : Value{};
}

void JoinOp::build(OpBuilder& builder, OperationState& state, Value left,
                   Value right) {
  auto split = findSplit(left, right);
  build(builder, state,
        split ? split.getTensor().getType()
              : resized(left,
                        joinedSize(left, right).value_or(ShapedType::kDynamic)),
        left, right);
}

static LogicalResult verifySizes(Operation* op, Value whole, Value left,
                                 Value right) {
  const auto size = extent(whole);
  const auto sum = joinedSize(left, right);
  if (!sum) {
    return op->emitOpError("combined tensor size overflows");
  }
  if (!ShapedType::isDynamic(size) &&
      (extent(left) > size || extent(right) > size ||
       (!ShapedType::isDynamic(*sum) && *sum != size))) {
    return op->emitOpError("inconsistent tensor lengths");
  }
  return success();
}

LogicalResult SplitOp::verify() {
  if (auto cut = getConstantIntValue(getIndex())) {
    const auto size = extent(getTensor());
    if (*cut < 0 || (!ShapedType::isDynamic(size) && *cut > size)) {
      return emitOpError("split position out of range");
    }
    if ((!getLeft().getType().isDynamicDim(0) && extent(getLeft()) != *cut) ||
        (!ShapedType::isDynamic(size) &&
         !getRight().getType().isDynamicDim(0) &&
         extent(getRight()) != size - *cut)) {
      return emitOpError("result lengths disagree with split position");
    }
  }
  return verifySizes(*this, getTensor(), getLeft(), getRight());
}

LogicalResult JoinOp::verify() {
  return verifySizes(*this, getResult(), getLeft(), getRight());
}

LogicalResult SplitOp::canonicalize(SplitOp op, PatternRewriter& rewriter) {
  auto join = op.getTensor().getDefiningOp<JoinOp>();
  if (!join || join->getBlock() != op->getBlock() || !join->hasOneUse() ||
      join->getOperandTypes() != op->getResultTypes() ||
      join.getLeft().getType().isDynamicDim(0) ||
      getConstantIntValue(op.getIndex()) != extent(join.getLeft())) {
    return failure();
  }
  rewriter.replaceOp(op, join->getOperands());
  rewriter.eraseOp(join);
  return success();
}

/// Fold an ordered reunion even when the two halves were accessed
/// independently. Replay just the tensor accesses in block order, leaving gates
/// in place.
LogicalResult JoinOp::canonicalize(JoinOp op, PatternRewriter& rewriter) {
  SmallVector<Access> accesses;
  auto split = findSplit(op.getLeft(), op.getRight(), &accesses);
  if (!split || split->getBlock() != op->getBlock() ||
      split.getTensor().getType() != op.getType()) {
    return failure();
  }
  llvm::sort(accesses,
             [](auto a, auto b) { return a.first->isBeforeInBlock(b.first); });
  Value tensor = split.getTensor();
  for (auto [access, right] : accesses) {
    rewriter.setInsertionPoint(access);
    auto loc = access->getLoc();
    Value index = access->getOperands().back();
    if (right) {
      index =
          rewriter.createOrFold<arith::AddIOp>(loc, split.getIndex(), index);
    }
    if (auto extract = dyn_cast<ExtractOp>(access)) {
      auto replacement = ExtractOp::create(rewriter, loc, tensor, index);
      rewriter.replaceAllUsesWith(extract.getResult(), replacement.getResult());
      tensor = replacement.getOutTensor();
    } else {
      tensor = InsertOp::create(
          rewriter, loc, cast<InsertOp>(access).getScalar(), tensor, index);
    }
  }
  rewriter.replaceOp(op, tensor);
  for (auto [access, right] : llvm::reverse(accesses)) {
    rewriter.eraseOp(access);
  }
  rewriter.eraseOp(split);
  return success();
}
