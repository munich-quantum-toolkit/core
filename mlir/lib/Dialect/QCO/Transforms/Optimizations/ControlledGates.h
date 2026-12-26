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
class Block;
class CompilerTarget;
class IRRewriter;

namespace qco {

/// Simplify controls after explicit resets, preserving native groups.
void simplifyResetControls(Block& block, IRRewriter& rewriter,
                           const CompilerTarget* target);

/// Remove pairs of commuting multi-controlled Pauli gates before decomposition.
void cancelMultiControlledPairs(Block& block, IRRewriter& rewriter,
                                const CompilerTarget* target);

} // namespace qco
} // namespace mlir
