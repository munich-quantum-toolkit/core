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

#include "BranchUtils.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <cstdint>

using namespace mlir;
using namespace mlir::qco;

void IndexSwitchOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                          Value arg, Value target, ArrayRef<int64_t> cases,
                          ArrayRef<function_ref<Value(Value)>> caseBuilders,
                          function_ref<Value(Value)> defaultBuilder) {
  if (cases.size() != caseBuilders.size()) {
    llvm::reportFatalUsageError(
        "Each case must have a corresponding case body function");
  }

  const SmallVector<Type> linearResultTypes{target.getType()};
  build(odsBuilder, odsState, linearResultTypes, arg, cases, target,
        cases.size());

  const OpBuilder::InsertionGuard guard(odsBuilder);
  const auto buildRegion = [&](Region& region,
                               function_ref<Value(Value)> bodyBuilder) {
    auto& block = region.emplaceBlock();
    auto blockArgument = block.addArgument(target.getType(), odsState.location);
    odsBuilder.setInsertionPointToStart(&block);
    YieldOp::create(odsBuilder, odsState.location, bodyBuilder(blockArgument));
  };

  for (const auto [index, caseBuilder] : llvm::enumerate(caseBuilders)) {
    buildRegion(*odsState.regions[index + 1], caseBuilder);
  }
  buildRegion(*odsState.regions.front(), defaultBuilder);
}

void IndexSwitchOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                                MLIRContext* /*context*/) {
  results.add(foldStaticBranch<IndexSwitchOp>);
  results.add(removeUnusedClassicalResults<IndexSwitchOp>);
}

LogicalResult IndexSwitchOp::verify() {
  if (getCases().size() != getNumCases()) {
    return emitOpError(
        "must have the same number of case values and case regions");
  }

  llvm::SmallDenseSet<int64_t, 4> uniqueCases;
  for (const int64_t caseValue : getCases()) {
    if (!uniqueCases.insert(caseValue).second) {
      return emitOpError("case values must be unique");
    }
  }

  return verifyBranch(*this);
}
