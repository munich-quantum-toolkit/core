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

#include "mqt/Dialect/QCO/Utils/Verification.h"

#include "mlir/Support/LogicalResult.h"

namespace mlir {
class QCOProgram;

/// Compare two borrowed QCO programs at their marked entry functions.
///
/// Use QCOProgram::bindParameters for classical inputs or qco::verify for
/// explicit functions and bindings. Neither program is copied or consumed.
/// A missing entry or consumed owner returns failure.
[[nodiscard]] FailureOr<qco::VerificationResult>
verify(const QCOProgram& left, const QCOProgram& right,
       const qco::VerificationOptions& options = {});
} // namespace mlir
