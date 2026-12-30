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

namespace mlir {
class Value;

namespace qc {
class QCProgramBuilder;
} // namespace qc
} // namespace mlir

namespace mqt::bench {
class VQEAnsatz;

namespace detail {

/// Prepare the trial state on a register initialized to zero.
void prepareVQEAnsatz(mlir::qc::QCProgramBuilder& builder, mlir::Value qubits,
                      const VQEAnsatz& benchmark, mlir::Value angles);

} // namespace detail
} // namespace mqt::bench
