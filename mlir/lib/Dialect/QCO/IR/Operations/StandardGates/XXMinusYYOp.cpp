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
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include <cmath>
#include <complex>

using namespace mlir::qco;

Matrix4x4 XXMinusYYOp::unitaryMatrix(const double theta, const double beta) {
  using namespace std::complex_literals;
  const auto mc = std::cos(theta / 2);
  const auto s = std::sin(theta / 2);
  const auto msp = -1i * s * std::exp(1i * beta);
  const auto msm = -std::conj(msp);
  return Matrix4x4::fromElements(mc, 0, 0, msm,  // row 0
                                 0, 1, 0, 0,     // row 1
                                 0, 0, 1, 0,     // row 2
                                 msp, 0, 0, mc); // row 3
}
