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

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"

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
///
/// The callback reads angles in radians by layer, rotation, then qubit.
/// The standalone ansatz reads the input tensor. VQE reads the local angles
/// updated during training.
void prepareVQEAnsatz(
    mlir::qc::QCProgramBuilder& builder, mlir::Value qubits,
    const VQEAnsatz& benchmark,
    const mlir::function_ref<mlir::Value(mlir::Value index)>& readAngle);

} // namespace detail
} // namespace mqt::bench
