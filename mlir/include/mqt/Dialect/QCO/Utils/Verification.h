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
#include <utility>
#include <vector>

namespace mlir::qco {

/// Numerical comparison of two concrete executions.
///
/// A function that can later be controlled requires coherent Equivalent.
/// Standalone circuits may also accept EquivalentUpToGlobalPhase. Unsupported
/// means the inputs lack a common supported interface or execution.
/// Inconclusive covers interruption, backend failures and numerical
/// uncertainty.
enum class VerificationVerdict {
  Equivalent,
  EquivalentUpToGlobalPhase,
  NotEquivalent,
  Unsupported,
  Inconclusive,
};

/// Choose how to compare the two executions.
///
/// For coherent checks, Construction builds each map separately. Alternating
/// combines gates from both sides in a single DD and requires every wire
/// to be a program qubit.
///
/// Terminal readout uses a single alternating DD when all inputs are free
/// and the measured sources match up to a permutation. Otherwise Alternating
/// returns Unsupported. Construction handles those cases by building the two
/// sets of effects separately.
enum class VerificationMethod : uint8_t { Construction, Alternating };

/// Choose which observations must agree.
///
/// Coherent preserves every program qubit and distinguishes global phase.
/// TerminalProbabilities compares the joint distribution of the selected
/// classical outputs. It makes no claim about the remaining quantum state.
enum class VerificationRelation : uint8_t { Coherent, TerminalProbabilities };

/// Compare all quantum inputs with the listed program wires fixed to zero.
///
/// The zero input positions must be distinct and in range. The tolerance
/// is an accepted normalized Frobenius distance. Visit limits apply per side
/// and include workspace and restored idle wires. Cancellation is cooperative
/// between DD operations. A single DD operation can take exponential time and
/// memory.
struct VerificationOptions {
  double tolerance = 1e-10;
  std::vector<size_t> zeroInputs{};
  DDVisitOptions limits{.maxQubits = 256};
  VerificationMethod method = VerificationMethod::Construction;
  VerificationRelation relation = VerificationRelation::Coherent;

  /// Select distinct zero-based (result, bit) pairs for terminal readout.
  ///
  /// An empty list selects all bits. A Boolean result has bit index zero.
  std::vector<std::pair<size_t, size_t>> observedOutputs{};
};

/// Evidence for the supplied bindings only.
///
/// Coherent distance is ||A - B||_F / sqrt(d) for d allowed input columns. If
/// this exceeds the tolerance plus the numerical guard, report the minimum over
/// one global phase instead. This measures average squared column error
/// under a square root and does not bound the worst input error.
///
/// For terminal readout the distance is sqrt(sum_y ||E_y - F_y||_F² / (2d)).
/// E_y and F_y are the effects for joint outcome y on the allowed inputs.
/// With all inputs fixed these are outcome probabilities. Global phase has
/// no effect. Different output labels give NotEquivalent without a distance.
/// The distance is also absent when the comparison could not be evaluated.
struct VerificationResult {
  VerificationVerdict verdict;
  std::optional<double> distance = std::nullopt;
};

/// Compare two QCO functions using decision diagrams.
///
/// The checker verifies each enclosing module and its QCO linearity.
/// Program wire order follows resolveDDWireLayout. Workspace starts at zero
/// and must end at zero for coherent checks. Terminal readout accepts only
/// fully defined Boolean or CBit register results. Their identities include
/// result position, register name and bit index. Measured wires may not be
/// used by later gates. Resets, measurement-dependent control and unresolved
/// parameters are unsupported. No external change to the DD tolerance may
/// overlap a call. Invalid IR or options return failure. Distances within 1e-12
/// of the threshold are inconclusive. Alternating checks and terminal readout
/// widen this guard for dense-matrix unitarity errors and DD compression.
/// Excessive unitarity error is inconclusive. The guard is not a certified
/// error bound.
[[nodiscard]] FailureOr<VerificationResult>
verify(func::FuncOp left, func::FuncOp right,
       const VerificationOptions& options = {},
       const DDArgumentBindings& leftBindings = DDArgumentBindings(),
       const DDArgumentBindings& rightBindings = DDArgumentBindings());

} // namespace mlir::qco
