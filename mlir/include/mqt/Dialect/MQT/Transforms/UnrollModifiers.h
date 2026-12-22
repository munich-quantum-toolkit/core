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
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir {
class ModuleOp;
class RewriterBase;
namespace qc {
class CtrlOp;
} // namespace qc
namespace qco {
class CtrlOp;
class InvOp;
class PowOp;
} // namespace qco
} // namespace mlir

namespace mlir::mqt {

/// Fold and split QC modifiers for export without inlining calls.
///
/// Keep controls accepted by @p keepControl. Expand powers of 1 and -1
/// as the body and its inverse. Distribute other integer powers only over
/// operations on disjoint qubits. Fail if rewriting does not converge.
[[nodiscard]] LogicalResult
unrollModifiersForExport(ModuleOp moduleOp,
                         function_ref<bool(qc::CtrlOp)> keepControl);

/// Distribute a composite control in verified linear QCO IR; fail without
/// changing IR if the body has fewer than two unitaries.
[[nodiscard]] LogicalResult unrollModifier(qco::CtrlOp op,
                                           RewriterBase& rewriter);

/// Unroll an inverse body in reverse order.
///
/// Requires verified linear QCO IR. Fail without changing IR if it has fewer
/// than two unitaries.
[[nodiscard]] LogicalResult unrollModifier(qco::InvOp op,
                                           RewriterBase& rewriter);

/// Distribute a power in verified linear QCO IR over disjoint body operations
/// for a constant integer exponent.
///
/// Fail without changing IR for other or noncomposite bodies.
[[nodiscard]] LogicalResult unrollModifier(qco::PowOp op,
                                           RewriterBase& rewriter);

} // namespace mlir::mqt
