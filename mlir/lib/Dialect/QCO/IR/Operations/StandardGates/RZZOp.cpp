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

Matrix4x4 RZZOp::unitaryMatrix(const double theta) {
  const auto mp = std::polar(1.0, theta / 2);
  const auto mm = std::polar(1.0, -theta / 2);
  return Matrix4x4::fromElements(mm, 0, 0, 0,  // row 0
                                 0, mp, 0, 0,  // row 1
                                 0, 0, mp, 0,  // row 2
                                 0, 0, 0, mm); // row 3
}
