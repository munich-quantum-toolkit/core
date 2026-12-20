/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"

#include "BranchUtils.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <utility>

using namespace mlir;
using namespace mlir::qco;

void IfOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                 Value condition, ValueRange qubits,
                 function_ref<SmallVector<Value>(ValueRange)> thenBuilder,
                 function_ref<SmallVector<Value>(ValueRange)> elseBuilder) {
  // Build the empty operation
  build(odsBuilder, odsState, TypeRange{}, qubits.getTypes(), condition,
        qubits);

  // Add the blocks to the regions
  auto& thenBlock = odsState.regions.front()->emplaceBlock();
  auto& elseBlock = odsState.regions.back()->emplaceBlock();

  const OpBuilder::InsertionGuard guard(odsBuilder);
  // Add the block arguments and insert the yield operation
  thenBlock.addArguments(qubits.getTypes(),
                         SmallVector(qubits.size(), odsState.location));
  odsBuilder.setInsertionPointToStart(&thenBlock);
  YieldOp::create(odsBuilder, odsState.location,
                  thenBuilder(thenBlock.getArguments()));
  elseBlock.addArguments(qubits.getTypes(),
                         SmallVector(qubits.size(), odsState.location));
  odsBuilder.setInsertionPointToStart(&elseBlock);
  if (elseBuilder) {
    YieldOp::create(odsBuilder, odsState.location,
                    elseBuilder(elseBlock.getArguments()));
  } else {
    YieldOp::create(odsBuilder, odsState.location, elseBlock.getArguments());
  }
}

void IfOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                 Value condition, Value input,
                 function_ref<Value(Value)> thenBuilder,
                 function_ref<Value(Value)> elseBuilder) {
  build(
      odsBuilder, odsState, condition, ValueRange{input},
      [&](ValueRange args) {
        return SmallVector<Value>{thenBuilder(args.front())};
      },
      [&](ValueRange args) {
        Value value = args.front();
        return SmallVector<Value>{elseBuilder ? elseBuilder(value) : value};
      });
}

namespace {

/// Remove branches that only forward their input quantum values.
struct RemoveIdentityBranches : public OpRewritePattern<IfOp> {
  using OpRewritePattern<IfOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(IfOp op,
                                PatternRewriter& rewriter) const override {
    for (Block* block : {op.thenBlock(), op.elseBlock()}) {
      if (!llvm::hasSingleElement(*block) ||
          !llvm::equal(block->getTerminator()->getOperands(),
                       block->getArguments())) {
        return failure();
      }
    }
    rewriter.replaceOp(op, op.getQubits());
    return success();
  }
};

/// Forward redundant classical results.
///
/// Replace a result with a value yielded by both branches or with an earlier
/// result whose pair of yielded values is identical. A separate pattern removes
/// unused results. Linear results retain their explicit quantum dataflow.
struct ForwardClassicalResults : public OpRewritePattern<IfOp> {
  using OpRewritePattern<IfOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(IfOp op,
                                PatternRewriter& rewriter) const override {
    auto classicalResults = op.getClassicalResults();
    if (classicalResults.empty()) {
      return failure();
    }

    auto thenValues =
        op.thenYield().getTargets().take_front(classicalResults.size());
    auto elseValues =
        op.elseYield().getTargets().take_front(classicalResults.size());

    DenseMap<std::pair<Value, Value>, Value> representatives;
    bool changed = false;
    for (auto [index, result] : llvm::enumerate(classicalResults)) {
      Value replacement;
      if (thenValues[index] == elseValues[index]) {
        replacement = thenValues[index];
      } else {
        auto [representative, inserted] = representatives.try_emplace(
            std::pair{thenValues[index], elseValues[index]}, result);
        if (!inserted) {
          replacement = representative->second;
        }
      }

      if (replacement && !result.use_empty()) {
        rewriter.replaceAllUsesWith(result, replacement);
        changed = true;
      }
    }
    return success(changed);
  }
};

} // namespace

void IfOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                       MLIRContext* context) {
  populateFoldStaticIfPatterns(results);
  results.add<RemoveIdentityBranches, ForwardClassicalResults>(context);
  results.add(removeUnusedClassicalResults<IfOp>);
}

void mlir::qco::populateFoldStaticIfPatterns(RewritePatternSet& patterns) {
  patterns.add(foldStaticBranch<IfOp>);
}

LogicalResult IfOp::verify() { return verifyBranch(*this); }
