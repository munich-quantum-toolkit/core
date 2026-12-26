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

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseSet.h"

#include <cstdint>

using namespace mlir;
using namespace mlir::qco;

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
