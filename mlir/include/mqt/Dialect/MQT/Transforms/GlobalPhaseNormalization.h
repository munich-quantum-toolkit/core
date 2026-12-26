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
class ModuleOp;
class RewriterBase;
} // namespace mlir

namespace mlir::mqt {

/// Normalize QC and QCO global phases in place.
///
/// If @p dropEntryPhase is set, discard the entry point's global phase.
/// Controlled operations retain their relative phase.
void normalizeGlobalPhases(ModuleOp moduleOp, bool dropEntryPhase = false);

/// Normalize with the caller's rewriter so its listener observes all changes.
void normalizeGlobalPhases(ModuleOp moduleOp, RewriterBase& rewriter,
                           bool dropEntryPhase = false);

} // namespace mlir::mqt
