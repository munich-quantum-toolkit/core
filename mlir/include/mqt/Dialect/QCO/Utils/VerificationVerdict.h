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

namespace mlir::qco {

/// Outcome of a circuit equivalence check.
///
/// A function that can later be controlled requires coherent Equivalent.
/// Standalone circuits may also accept EquivalentUpToGlobalPhase. Unsupported
/// means the inputs lack a common supported interface or execution.
/// Inconclusive covers incomplete proofs, interruption, backend failures
/// and numerical uncertainty.
enum class VerificationVerdict {
  Equivalent,
  EquivalentUpToGlobalPhase,
  NotEquivalent,
  Unsupported,
  Inconclusive,
};

} // namespace mlir::qco
