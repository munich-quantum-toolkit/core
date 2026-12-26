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

#include "llvm/Support/Error.h"

#include <optional>

namespace mlir {
class QCOProgram;

/// Compare two programs at their marked entry functions.
///
/// Both QCO programs are borrowed. Convert QC inputs with intoQCO() before
/// comparison. Use copy() first to keep the QC program. Auto checks unbound
/// angles symbolically with ZX. Use bindParameters to check specific values
/// or qco::verify for explicit functions and bindings.
///
/// Invalid inputs or options return an error. For unsupported or inconclusive
/// comparisons, inspect the result's diagnostic when available.
[[nodiscard]] llvm::Expected<qco::VerificationResult>
verify(const QCOProgram& left, const QCOProgram& right,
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
