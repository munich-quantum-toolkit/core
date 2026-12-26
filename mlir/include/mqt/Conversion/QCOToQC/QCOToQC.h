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

#include "mlir/Pass/Pass.h"

#include <cstddef>

namespace mlir {
class ModuleOp;

/// Bind dynamically selected register slots to fixed wires before routing.
[[nodiscard]] LogicalResult resolveQubitRegisters(ModuleOp moduleOp,
                                                  size_t capacity);

#define GEN_PASS_DECL_QCOTOQC
#include "mqt/Conversion/QCOToQC/QCOToQC.h.inc"

#define GEN_PASS_REGISTRATION
#include "mqt/Conversion/QCOToQC/QCOToQC.h.inc"
} // namespace mlir
