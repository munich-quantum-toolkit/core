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

#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"

#include <cmath>
#include <complex>

namespace mlir::qco {

/// Eliminate a rotation within the explicit optimization tolerance.
template <typename Op>
static LogicalResult removeZeroRotation(Op op, PatternRewriter& rewriter) {
  const auto theta = mqt::valueToDouble(op.getTheta());
  if (!theta || !(std::abs(*theta) <= mqt::PARAMETER_COMPARISON_TOLERANCE)) {
    return failure();
  }
  rewriter.replaceOp(op, op.getInputQubits());
  return success();
}

template <typename Gate>
static void addRotationPatterns(RewritePatternSet& patterns) {
  patterns.add(removeZeroRotation<Gate>);
  patterns.add(mergeOneTargetOneParameter<Gate>);
}

void populateSingleQubitRotationPatterns(RewritePatternSet& patterns,
                                         bool rzOnly) {
  addRotationPatterns<RZOp>(patterns);
  if (!rzOnly) {
    addRotationPatterns<RXOp>(patterns);
    addRotationPatterns<RYOp>(patterns);
    addRotationPatterns<POp>(patterns);
  }
}

Matrix2x2 POp::unitaryMatrix(const double theta) {
  return Matrix2x2::fromElements(1, 0,                       // row 0
                                 0, std::polar(1.0, theta)); // row 1
}

Matrix2x2 RXOp::unitaryMatrix(const double theta) {
  using namespace std::complex_literals;

  const auto diag = std::cos(theta / 2);
  const auto offDiag = -1i * std::sin(theta / 2);
  return Matrix2x2::fromElements(diag, offDiag,  // row 0
                                 offDiag, diag); // row 1
}

Matrix2x2 RYOp::unitaryMatrix(const double theta) {
  const auto m00 = std::cos(theta / 2);
  const auto m01 = -std::sin(theta / 2);
  return Matrix2x2::fromElements(m00, m01,   // row 0
                                 -m01, m00); // row 1
}

Matrix2x2 RZOp::unitaryMatrix(const double theta) {
  const auto m00 = std::polar(1.0, -theta / 2);
  const auto m11 = std::polar(1.0, theta / 2);
  return Matrix2x2::fromElements(m00, 0,  // row 0
                                 0, m11); // row 1
}

Matrix4x4 RXXOp::unitaryMatrix(const double theta) {
  const auto [a, b, c, d] = RXOp::unitaryMatrix(theta).data;
  return Matrix4x4::fromElements(a, 0, 0, b,  // row 0
                                 0, a, b, 0,  // row 1
                                 0, c, d, 0,  // row 2
                                 c, 0, 0, d); // row 3
}

Matrix4x4 RYYOp::unitaryMatrix(const double theta) {
  const auto [a, b, c, d] = RXOp::unitaryMatrix(theta).data;
  return Matrix4x4::fromElements(a, 0, 0, -b,  // row 0
                                 0, a, b, 0,   // row 1
                                 0, c, d, 0,   // row 2
                                 -c, 0, 0, d); // row 3
}

Matrix4x4 RZZOp::unitaryMatrix(const double theta) {
  const auto [a, b, c, d] = RZOp::unitaryMatrix(theta).data;
  return Matrix4x4::fromElements(a, 0, 0, 0,  // row 0
                                 0, d, 0, 0,  // row 1
                                 0, 0, d, 0,  // row 2
                                 0, 0, 0, a); // row 3
}

Matrix4x4 RZXOp::unitaryMatrix(const double theta) {
  const auto [a, b, c, d] = RXOp::unitaryMatrix(theta).data;
  return Matrix4x4::fromElements(a, b, 0, 0,   // row 0
                                 c, d, 0, 0,   // row 1
                                 0, 0, a, -b,  // row 2
                                 0, 0, -c, d); // row 3
}

Matrix4x4 XXMinusYYOp::unitaryMatrix(const double theta, const double beta) {
  const auto [a, b, c, d] = ROp::unitaryMatrix(theta, beta).data;
  return Matrix4x4::fromElements(a, 0, 0, b,  // row 0
                                 0, 1, 0, 0,  // row 1
                                 0, 0, 1, 0,  // row 2
                                 c, 0, 0, d); // row 3
}

Matrix4x4 XXPlusYYOp::unitaryMatrix(const double theta, const double beta) {
  const auto [a, b, c, d] = ROp::unitaryMatrix(theta, beta).data;
  return Matrix4x4::fromElements(1, 0, 0, 0,  // row 0
                                 0, d, c, 0,  // row 1
                                 0, b, a, 0,  // row 2
                                 0, 0, 0, 1); // row 3
}

} // namespace mlir::qco
