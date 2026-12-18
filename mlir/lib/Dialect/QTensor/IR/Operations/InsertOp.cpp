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

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>

using namespace mlir;
using namespace mlir::qtensor;

namespace {
/// Cancel consecutive identity pairs without requeuing their producer per pair.
struct FoldInsertAfterExtract final : OpRewritePattern<InsertOp> {
  using OpRewritePattern::OpRewritePattern;

  static ExtractOp matchingExtract(InsertOp insert) {
    auto extract = insert.getScalar().getDefiningOp<ExtractOp>();
    if (!extract || insert.getDest() != extract.getOutTensor() ||
        !isEqualConstantIntOrValue(insert.getIndex(), extract.getIndex())) {
      return {};
    }
    return extract;
  }

  LogicalResult matchAndRewrite(InsertOp insert,
                                PatternRewriter& rewriter) const override {
    auto extract = matchingExtract(insert);
    if (!extract) {
      return failure();
    }
    auto* block = insert->getBlock();
    const bool checkOrder = mayBeGraphRegion(*insert->getParentRegion());
    while (auto previous = extract.getTensor().getDefiningOp<InsertOp>()) {
      auto previousExtract = matchingExtract(previous);
      if (!previousExtract || previous->getBlock() != block ||
          previousExtract->getBlock() != block ||
          extract->getBlock() != block ||
          (checkOrder && (!previous->isBeforeInBlock(insert) ||
                          !previous->isBeforeInBlock(extract)))) {
        break;
      }
      insert = previous;
      extract = previousExtract;
    }
    do {
      InsertOp next;
      auto nextExtract = dyn_cast<ExtractOp>(*insert.getResult().user_begin());
      if (nextExtract && nextExtract->getBlock() == block &&
          (!checkOrder || insert->isBeforeInBlock(nextExtract))) {
        auto candidate =
            dyn_cast<InsertOp>(*nextExtract.getOutTensor().user_begin());
        if (candidate && candidate->getBlock() == block &&
            (!checkOrder || insert->isBeforeInBlock(candidate)) &&
            matchingExtract(candidate) == nextExtract) {
          next = candidate;
        }
      }
      rewriter.replaceOp(insert, extract.getTensor());
      rewriter.eraseOp(extract);
      insert = next;
      if (insert) {
        extract = matchingExtract(insert);
      }
    } while (insert);
    return success();
  }
};

/// Group commuting extracts before inserts in one traversal of the SSA chain.
struct CommuteInsertExtractChains final : OpRewritePattern<InsertOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(InsertOp insert,
                                PatternRewriter& rewriter) const override {
    // SSA def-use chains already follow block order. Querying that order after
    // each move would repeatedly rescan the whole block.
    const bool checkOrder = mayBeGraphRegion(*insert->getParentRegion());
    auto extract = dyn_cast<ExtractOp>(*insert.getResult().getUsers().begin());
    if (!extract || insert->getBlock() != extract->getBlock() ||
        (checkOrder && !insert->isBeforeInBlock(extract))) {
      return failure();
    }

    const auto insertIndex = getConstantIntValue(insert.getIndex());
    const auto extractIndex = getConstantIntValue(extract.getIndex());
    if (!insertIndex || !extractIndex || insertIndex == extractIndex) {
      return failure();
    }

    // A bottom-up greedy walk may reach the last pair first. Include the
    // commuting prefix too, rather than normalizing every suffix separately.
    auto firstInsert = insert;
    auto* block = insert->getBlock();
    auto tensor = insert.getDest();
    while (auto* definingOp = tensor.getDefiningOp()) {
      if (definingOp->getBlock() != block ||
          (checkOrder && !definingOp->isBeforeInBlock(firstInsert))) {
        break;
      }
      if (auto previousExtract = dyn_cast<ExtractOp>(definingOp)) {
        if (!getConstantIntValue(previousExtract.getIndex())) {
          break;
        }
        tensor = previousExtract.getTensor();
      } else if (auto previousInsert = dyn_cast<InsertOp>(definingOp)) {
        if (!getConstantIntValue(previousInsert.getIndex())) {
          break;
        }
        firstInsert = previousInsert;
        tensor = previousInsert.getDest();
      } else {
        break;
      }
    }

    SmallVector<InsertOp> inserts{firstInsert};
    SmallVector<ExtractOp> extracts;
    DenseMap<int64_t, size_t> pending{
        {*getConstantIntValue(firstInsert.getIndex()), 0},
    };
    bool changed = false;
    size_t numInsertsToMove = 0;
    auto input = firstInsert.getDest();
    tensor = firstInsert.getResult();
    Operation* previous = firstInsert;
    while (true) {
      auto* user = *tensor.user_begin();
      if (user->getBlock() != block || (checkOrder && previous != nullptr &&
                                        !previous->isBeforeInBlock(user))) {
        break;
      }
      if (auto nextInsert = dyn_cast<InsertOp>(user)) {
        const auto index = getConstantIntValue(nextInsert.getIndex());
        if (!index) {
          break;
        }
        pending[*index] = inserts.size();
        inserts.push_back(nextInsert);
        tensor = nextInsert.getResult();
      } else if (auto nextExtract = dyn_cast<ExtractOp>(user)) {
        const auto index = getConstantIntValue(nextExtract.getIndex());
        if (!index) {
          break;
        }
        if (auto found = pending.find(*index); found != pending.end()) {
          // Forward a reused slot directly instead of repeatedly shuffling
          // its insert through the entire commuting suffix.
          auto& stored = inserts[found->second];
          auto qubit = stored.getScalar();
          rewriter.replaceOp(stored, stored.getDest());
          stored = {};
          tensor = nextExtract.getTensor();
          previous = tensor.getDefiningOp();
          rewriter.replaceOp(nextExtract, {tensor, qubit});
          changed = true;
          pending.erase(found);
          continue;
        }
        extracts.push_back(nextExtract);
        numInsertsToMove = inserts.size();
        tensor = nextExtract.getOutTensor();
      } else {
        break;
      }
      previous = user;
    }

    // Leave trailing inserts in place: their operands may follow the last
    // extract. Earlier inserts' operands dominate their new positions.
    inserts.resize(numInsertsToMove);
    llvm::erase_if(inserts, [](InsertOp op) { return !op; });
    if (extracts.empty() || inserts.empty()) {
      return success(changed);
    }
    auto tail = extracts.back().getOutTensor();
    tensor = input;
    for (auto nextExtract : extracts) {
      rewriter.modifyOpInPlace(
          nextExtract, [&] { nextExtract.getTensorMutable().assign(tensor); });
      tensor = nextExtract.getOutTensor();
    }
    previous = extracts.back();
    for (auto nextInsert : inserts) {
      rewriter.moveOpAfter(nextInsert, previous);
      rewriter.modifyOpInPlace(
          nextInsert, [&] { nextInsert.getDestMutable().assign(tensor); });
      tensor = nextInsert.getResult();
      previous = nextInsert;
    }
    rewriter.replaceAllUsesExcept(tail, tensor, inserts.front());
    return success();
  }
};
} // namespace

LogicalResult InsertOp::verify() {
  auto dstDim = getDest().getType().getDimSize(0);
  auto index = getConstantIntValue(getIndex());

  if (index) {
    if (*index < 0) {
      return emitOpError("Index must be non-negative");
    }
    if (!ShapedType::isDynamic(dstDim) && *index >= dstDim) {
      return emitOpError("Index exceeds tensor dimension");
    }
  }

  return success();
}

bool InsertOp::maySimplifyAccess() {
  auto source = getScalar().getDefiningOp<ExtractOp>();
  return (source && source.getOutTensor() == getDest()) ||
         llvm::any_of(getResult().getUsers(),
                      [](Operation* user) { return isa<ExtractOp>(user); });
}

void InsertOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                           MLIRContext* context) {
  results.add<FoldInsertAfterExtract, CommuteInsertExtractChains>(context);
}
