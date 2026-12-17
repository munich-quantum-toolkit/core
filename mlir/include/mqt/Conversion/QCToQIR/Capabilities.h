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

namespace mlir {
class ModuleOp;
class PayloadSpecification;

namespace qir {

/// Check emitted QIR requirements against the selected payload version and
/// capabilities.
///
/// Required loop capabilities must be unconstrained because lowered QIR does
/// not retain a proof of their bounds.
LogicalResult validateCapabilities(ModuleOp moduleOp,
                                   const PayloadSpecification& payload);

} // namespace qir
} // namespace mlir
