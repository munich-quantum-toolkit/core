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

#include <cstddef>
#include <stop_token>

namespace mlir::qco {

/// Each block entry and non-terminator operation costs one step.
///
/// The entry function counts as one call. These limits do not bound memory.
struct VerificationLimits {
  size_t maxSteps = 1'000'000;
  size_t maxCallDepth = 64;
  size_t maxQubits = 256;
  std::stop_token stop{};
};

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
