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

#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/LogicalResult.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace mlir::qco {

/// Numerical comparison of two coherent executions.
///
/// A function that can later be controlled requires Equivalent. A standalone
/// circuit may also accept EquivalentUpToGlobalPhase. Unsupported means the
/// inputs lack a common supported interface or execution. Inconclusive covers
/// interruption, backend failures and numerical uncertainty.
enum class VerificationVerdict {
  Equivalent,
  EquivalentUpToGlobalPhase,
  NotEquivalent,
  Unsupported,
  Inconclusive,
};

/// Choose how to compare the two executions.
///
/// Construction builds each map separately and can check clean workspace.
/// Alternating combines gates from both sides in a single DD. It retains
/// the gate sequence and requires every wire to be a program qubit.
enum class VerificationMethod : uint8_t { Construction, Alternating };

/// Compare all quantum inputs with the listed program wires fixed to zero.
///
/// The zero input positions must be distinct and in range. All program
/// outputs remain observable. The tolerance is an accepted
/// normalized Frobenius distance. Visit limits apply per side and include
/// workspace and restored idle wires. Cancellation is cooperative between
/// DD operations. A single DD operation can take exponential time and memory.
struct VerificationOptions {
  double tolerance = 1e-10;
  std::vector<size_t> zeroInputs{};
  DDVisitOptions limits{.maxQubits = 256};
  VerificationMethod method = VerificationMethod::Construction;
};

/// Evidence for the supplied bindings only.
///
/// Distance is ||A - B||_F / sqrt(d) for d allowed input columns. If this
/// exceeds the tolerance plus the numerical guard, report the minimum over
/// one global phase instead. This measures average squared column error
/// under a square root and does not bound the worst input error. The distance
/// is absent if the comparison could not be evaluated.
struct VerificationResult {
  VerificationVerdict verdict;
  std::optional<double> distance = std::nullopt;
};

/// Compare two QCO functions using decision diagrams.
///
/// The checker verifies each enclosing module and its QCO linearity.
/// Program wire order follows resolveDDWireLayout. Extra workspace must
/// start and end at zero. Measurements, resets and unresolved control flow
/// are unsupported. No external change to the DD tolerance may overlap a call.
/// Invalid IR or options return failure. Distances within 1e-12 of the
/// threshold are inconclusive. Alternating widens this guard to account for
/// dense-matrix unitarity errors and DD compression. Excessive unitarity
/// error is inconclusive. The guard is not a certified error bound.
[[nodiscard]] FailureOr<VerificationResult>
verify(func::FuncOp left, func::FuncOp right,
       const VerificationOptions& options = {},
       const DDArgumentBindings& leftBindings = DDArgumentBindings(),
       const DDArgumentBindings& rightBindings = DDArgumentBindings());

} // namespace mlir::qco
