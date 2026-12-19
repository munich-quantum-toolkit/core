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
#include <initializer_list>

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace mqt::test {

/// Verify that two QCO programs agree on every input, including global phase.
///
/// Select the marked entry or the only function in each module. The verifier
/// accounts for placement, routing and restored idle wires. The Frobenius
/// error must be at most 1e-12, which bounds every matrix entry.
///
/// @param expected Reference module.
/// @param actual Module under test.
/// @param numQubits Upper bound on the number of wires, including workspace.
void expectFullUnitaryEqual(mlir::ModuleOp expected, mlir::ModuleOp actual,
                            size_t numQubits);

/// Each row supplies the positional f64 arguments for one comparison.
using AngleSets = std::initializer_list<std::initializer_list<double>>;

/// Compare two QCO operators on the same fixed physical sites.
///
/// Use this for small synthesis fixtures that bypass placement. Site indices
/// are the wire positions on both sides, including idle sites. The comparison
/// visits nonzero matrix entries and can take exponential time. Use
/// @ref expectFullUnitaryEqual for programs with layout metadata.
///
/// @param expected Reference module.
/// @param actual Module under test.
/// @param numQubits Number of physical sites, starting at zero.
/// @param tolerance Maximum absolute entry error, including global phase.
/// @param angles Compare each supplied binding on both sides. The default
/// performs one comparison without binding any arguments.
void expectStaticUnitaryEqual(mlir::ModuleOp expected, mlir::ModuleOp actual,
                              size_t numQubits, double tolerance = 1e-12,
                              AngleSets angles = {{}});

} // namespace mqt::test
