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

void POp::getOptimizationPatterns(RewritePatternSet& results,
                                  MLIRContext* /*context*/) {
  results.add(removeZeroRotation<POp>);
  results.add(&mergeOneTargetOneParameter<POp>);
}

Matrix2x2 POp::unitaryMatrix(const double theta) {
  return Matrix2x2::fromElements(1, 0,                       // row 0
                                 0, std::polar(1.0, theta)); // row 1
}
