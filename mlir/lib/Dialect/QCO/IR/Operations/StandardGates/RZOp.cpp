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
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"

#include <cmath>
#include <complex>

using namespace mlir;
using namespace mlir::qco;

void RZOp::getOptimizationPatterns(RewritePatternSet& results,
                                   MLIRContext* /*context*/) {
  results.add(removeZeroRotation<RZOp>);
  results.add(&mergeOneTargetOneParameter<RZOp>);
}

Matrix2x2 RZOp::unitaryMatrix(const double theta) {
  const auto m00 = std::polar(1.0, -theta / 2);
  const auto m11 = std::polar(1.0, theta / 2);
  return Matrix2x2::fromElements(m00, 0,  // row 0
                                 0, m11); // row 1
}
