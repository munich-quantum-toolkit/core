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

#include <cstddef>

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace mqt::test {

/// Require fixed-phase agreement with Frobenius error at most the tolerance.
///
/// The fixture width caps the number of wires and bounds the normalization.
void expectFullUnitaryEqual(mlir::ModuleOp expected, mlir::ModuleOp actual,
                            size_t numQubits, double tolerance = 1e-12);

/// Compare fixtures whose static sites 0..n-1 are the input wires.
void expectStaticUnitaryEqual(mlir::ModuleOp expected, mlir::ModuleOp actual,
                              size_t numQubits, double tolerance = 1e-12);

} // namespace mqt::test
