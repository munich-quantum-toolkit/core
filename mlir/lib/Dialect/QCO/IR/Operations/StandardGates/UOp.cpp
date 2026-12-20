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
#include "mqt/Dialect/MQT/Utils/GatePowering.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"

#include <cmath>
#include <numbers>
#include <optional>
#include <type_traits>

using namespace mlir;
using namespace mlir::qco;
using namespace mlir::mqt;

[[nodiscard]] static bool matchesAngle(const std::optional<double> angle,
                                       const double expected) {
  return angle && std::abs(*angle - expected) <= PARAMETER_COMPARISON_TOLERANCE;
}

// U2(φ, λ) is U(π/2, φ, λ). Both have the same RX and RY special cases.
template <typename Gate>
static LogicalResult simplifyU(Gate op, PatternRewriter& rewriter) {
  constexpr double halfPi = std::numbers::pi / 2.0;
  const auto phi = valueToDouble(op.getPhi());
  const auto lambda = valueToDouble(op.getLambda());
  auto qubit = op.getInputQubit(0);
  FloatParameter theta = halfPi;
  std::optional<double> constantTheta;
  if constexpr (std::is_same_v<Gate, UOp>) {
    theta = op.getTheta();
    constantTheta = valueToDouble(op.getTheta());
    if (matchesAngle(phi, 0.) && matchesAngle(constantTheta, 0.)) {
      rewriter.replaceOpWithNewOp<POp>(op, qubit, op.getLambda());
      return success();
    }
  } else if (matchesAngle(phi, 0.) && matchesAngle(lambda, std::numbers::pi)) {
    rewriter.replaceOpWithNewOp<HOp>(op, qubit);
    return success();
  }

  if (matchesAngle(phi, -halfPi) && matchesAngle(lambda, halfPi)) {
    rewriter.replaceOpWithNewOp<RXOp>(op, qubit, theta);
    return success();
  }
  if (matchesAngle(phi, 0.) && matchesAngle(lambda, 0.)) {
    rewriter.replaceOpWithNewOp<RYOp>(op, qubit, theta);
    return success();
  }
  if (matchesAngle(constantTheta, halfPi)) {
    rewriter.replaceOpWithNewOp<U2Op>(op, qubit, op.getPhi(), op.getLambda());
    return success();
  }
  return failure();
}

void UOp::getOptimizationPatterns(RewritePatternSet& results,
                                  MLIRContext* /*context*/) {
  results.add(simplifyU<UOp>);
}

void U2Op::getOptimizationPatterns(RewritePatternSet& results,
                                   MLIRContext* /*context*/) {
  results.add(simplifyU<U2Op>);
}

Matrix2x2 UOp::unitaryMatrix(double theta, double phi, double lambda) {
  return {.data = computeUMatrix(theta, phi, lambda)};
}

Matrix2x2 U2Op::unitaryMatrix(double phi, double lambda) {
  return UOp::unitaryMatrix(std::numbers::pi / 2.0, phi, lambda);
}
