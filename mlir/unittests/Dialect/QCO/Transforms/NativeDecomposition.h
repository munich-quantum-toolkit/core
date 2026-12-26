/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Dialect/QCO/Transforms/Decomposition/Weyl.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "llvm/ADT/STLFunctionalExtras.h"

#include <complex>

namespace mqt::test {

inline mlir::qco::Matrix4x4 reconstructNative(
    const mlir::qco::decomposition::TwoQubitNativeDecomposition& native,
    llvm::function_ref<mlir::qco::Matrix4x4(double)> entangler) {
  const auto local = [](const auto& pair) {
    return mlir::qco::Matrix4x4::kron(pair.q0, pair.q1);
  };
  auto matrix = local(native.initial);
  for (const auto& step : native.steps) {
    matrix = local(step.after) * (entangler(step.angle) * matrix);
  }
  return matrix * std::polar(1., native.globalPhase);
}

} // namespace mqt::test
