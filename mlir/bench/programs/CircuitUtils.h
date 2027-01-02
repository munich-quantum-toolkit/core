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
class ValueRange;

namespace qc {
class QCProgramBuilder;
} // namespace qc
} // namespace mlir

namespace mqt::bench {
class VQEAnsatz;

namespace detail {

/// Apply controlled X to targets in [begin, end).
void applyFanOut(mlir::qc::QCProgramBuilder& builder, mlir::Value control,
                 mlir::Value targets, int64_t begin, int64_t end);

/// Spread the first wire over a clean register, or reverse that tree.
void fanOutTree(mlir::qc::QCProgramBuilder& builder, mlir::Value data,
                int64_t size, bool inverse = false);

/// Measure the X parity of the register into result bit zero.
void measureXParity(mlir::qc::QCProgramBuilder& builder, mlir::Value data,
                    int64_t size, mlir::Value result);

/// Convert a loop index to a double for gate angle calculations.
mlir::Value indexToDouble(mlir::qc::QCProgramBuilder& builder,
                          mlir::Value index);

/// Prepare a W state by splitting disjoint groups in parallel.
void prepareWState(mlir::qc::QCProgramBuilder& builder, mlir::Value data,
                   int64_t size);

/// Prepare the two XAS mode registers in order of use.
void prepareModeRegisters(mlir::qc::QCProgramBuilder& builder,
                          mlir::ValueRange registers, int64_t size);

/// Prepare the trial state on a register initialized to zero.
void prepareVQEAnsatz(mlir::qc::QCProgramBuilder& builder, mlir::Value qubits,
                      const VQEAnsatz& benchmark, mlir::Value angles);

} // namespace detail
} // namespace mqt::bench
