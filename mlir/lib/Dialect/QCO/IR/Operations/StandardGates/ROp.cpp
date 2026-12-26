/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include <cmath>
#include <complex>
#include <numbers>

using namespace mlir;
using namespace mlir::qco;
using namespace mlir::mqt;

static LogicalResult simplifyR(ROp op, PatternRewriter& rewriter) {
  const auto phi = valueToDouble(op.getPhi());
  if (!phi) {
    return failure();
  }
  if (std::abs(*phi) <= PARAMETER_COMPARISON_TOLERANCE) {
    rewriter.replaceOpWithNewOp<RXOp>(op, op.getInputQubit(0), op.getTheta());
    return success();
  }
  if (std::abs(*phi - std::numbers::pi / 2.0) <=
      PARAMETER_COMPARISON_TOLERANCE) {
    rewriter.replaceOpWithNewOp<RYOp>(op, op.getInputQubit(0), op.getTheta());
    return success();
  }
  return failure();
}

static LogicalResult mergeSubsequentR(ROp op, PatternRewriter& rewriter) {
  auto nextOp = dyn_cast<ROp>(*op.getOutputQubit(0).user_begin());
  if (!nextOp || op->getBlock() != nextOp->getBlock() ||
      !valuesMatchWithinTolerance(op.getPhi(), nextOp.getPhi())) {
    return failure();
  }
  return mergeOneTargetOneParameter(op, rewriter);
}

void ROp::getOptimizationPatterns(RewritePatternSet& results,
                                  MLIRContext* /*context*/) {
  results.add(simplifyR);
  results.add(mergeSubsequentR);
}

Matrix2x2 ROp::unitaryMatrix(double theta, double phi) {
  using namespace std::complex_literals;
  const auto halfTheta = theta / 2;
  const auto c = std::cos(halfTheta);
  const auto s = std::sin(halfTheta);
  const auto m10 = -1i * s * std::exp(1i * phi);
  const auto m01 = -std::conj(m10);
  return Matrix2x2::fromElements(c, m01,  // row 0
                                 m10, c); // row 1
}
