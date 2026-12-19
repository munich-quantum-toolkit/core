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

Matrix4x4 RYYOp::unitaryMatrix(const double theta) {
  using namespace std::complex_literals;

  const auto mc = std::cos(theta / 2);
  const auto ms = 1i * std::sin(theta / 2);
  return Matrix4x4::fromElements(mc, 0, 0, ms,  // row 0
                                 0, mc, -ms, 0, // row 1
                                 0, -ms, mc, 0, // row 2
                                 ms, 0, 0, mc); // row 3
}
