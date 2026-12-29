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

#include <cstdint>

namespace mlir {
class Value;

namespace qc {
class QCProgramBuilder;
} // namespace qc
} // namespace mlir

namespace mqt::bench::detail {

/// Apply controlled X to targets in [begin, end).
void applyFanOut(mlir::qc::QCProgramBuilder& builder, mlir::Value control,
                 mlir::Value targets, int64_t begin, int64_t end);

/// Measure the X parity of the register into result bit zero.
void measureXParity(mlir::qc::QCProgramBuilder& builder, mlir::Value data,
                    int64_t size, mlir::Value result);

/// Prepare a W state on size consecutive qubits starting at offset.
void prepareWState(mlir::qc::QCProgramBuilder& builder, mlir::Value qubits,
                   mlir::Value offset, int64_t size);

} // namespace mqt::bench::detail
