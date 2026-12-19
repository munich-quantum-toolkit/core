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

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

#include <optional>

namespace mlir {
class QCProgram;
class QCOProgram;

/// Compare two programs at their marked entry functions.
///
/// Borrow QCO programs and lower a copy of each QC program without optimizing
/// it. For repeated comparisons, convert to QCO once. Auto checks unbound
/// angles symbolically with ZX. Use bindParameters to check specific values
/// or qco::verify for explicit functions and bindings.
/// A missing entry, a consumed owner or a failed conversion returns failure.
[[nodiscard]] FailureOr<qco::VerificationResult>
verify(const QCOProgram& left, const QCOProgram& right,
       const qco::VerificationOptions& options = {});

/// Compare a QC program with a borrowed QCO program.
[[nodiscard]] FailureOr<qco::VerificationResult>
verify(const QCProgram& left, const QCOProgram& right,
       const qco::VerificationOptions& options = {});

/// Compare a borrowed QCO program with a QC program.
[[nodiscard]] FailureOr<qco::VerificationResult>
verify(const QCOProgram& left, const QCProgram& right,
       const qco::VerificationOptions& options = {});

/// Compare two QC programs after lowering a copy of each.
[[nodiscard]] FailureOr<qco::VerificationResult>
verify(const QCProgram& left, const QCProgram& right,
       const qco::VerificationOptions& options = {});

/// Require equivalent QCO entries for a compilation result.
///
/// Require the same joint readout probabilities for returned classical values.
/// Without readout, accept coherent equivalence up to global phase. Emit an
/// error for a mismatch, unsupported program or inconclusive result.
[[nodiscard]] LogicalResult
verifyCompilation(ModuleOp source, ModuleOp result,
                  std::optional<double> tolerance = {});
} // namespace mlir
