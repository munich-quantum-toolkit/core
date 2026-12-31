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

#include "dd/DDDefinitions.hpp"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/VerificationTypes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/LogicalResult.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir::qco {

/// Choose how to compare the two executions.
///
/// Auto selects ZX for named f64 inputs when neither side supplies bindings.
/// ZX checks the allowed quantum inputs for every real
/// assignment of matching parameter IDs. A global phase can depend on the
/// assignment. Explicit ZX also accepts concrete circuits. ZX requires unbound
/// inputs. Set tolerance to zero for exact ZX verification.
///
/// For numerical comparisons, Auto uses construction for circuits with
/// ancillas or small input domains. For larger coherent checks it prefers
/// alternating. A second worker may search for counterexamples. When some
/// inputs are fixed, it tries up to three uniform product inputs before
/// constructing both maps.
/// Terminal readout chooses its own algorithm. Auto may return Inconclusive
/// without trying every method.
///
/// For coherent checks, Construction builds each map separately. Alternating
/// combines gates from both sides in a single DD and requires every wire
/// to be a program qubit.
///
/// Simulation searches for a counterexample on coherent inputs without
/// ancillas. A finite search can refute equivalence or stay inconclusive.
/// If all inputs are fixed, it uses exhaustive single-column construction,
/// including the check that each ancilla returns to zero.
///
/// Terminal readout uses a single alternating DD when all inputs are free
/// and the measured sources match up to a permutation. Otherwise Auto and
/// Construction build the measurement effects separately. Alternating uses
/// the relative map and its input support projector to compare the effects.
enum class VerificationMethod : uint8_t {
  Construction,
  Alternating,
  Simulation,
  Auto,
  ZX,
};

/// Choose which observations must agree.
///
/// Coherent preserves every program qubit and distinguishes global phase.
/// TerminalProbabilities compares the joint distribution of the selected
/// classical outputs. It makes no claim about the remaining quantum state.
enum class VerificationRelation : uint8_t { Coherent, TerminalProbabilities };

/// Compare all quantum inputs with the listed program wires fixed to zero.
///
/// The zero input positions must be distinct and in range. The tolerance
/// bounds the normalized Frobenius distance.
/// Visit limits apply per side and include ancillas and restored idle wires.
/// Cancellation is cooperative between DD operations. A single DD operation
/// can take exponential time and memory.
struct VerificationOptions {
  double tolerance = 1e-10;
  std::vector<size_t> zeroInputs{};
  VerificationLimits limits{};
  VerificationMethod method = VerificationMethod::Auto;
  VerificationRelation relation = VerificationRelation::Coherent;

  /// Select distinct zero-based (result, bit) pairs for terminal readout.
  ///
  /// An empty list selects all bits. A Boolean result has bit index zero.
  /// Unselected register bits may be undefined at return.
  std::vector<std::pair<size_t, size_t>> observedOutputs{};

  /// Limit the number of product inputs tested by Simulation.
  ///
  /// The search starts with all zeros, all ones and all plus on active
  /// free wires. It then tests a reproducible sequence of superpositions
  /// of two basis states differing on one wire. Zero disables sampling.
  /// Passing samples carry no statistical guarantee.
  size_t maxSimulationSamples = 32;

  /// Cap concurrent checkers including the caller. Must be positive.
  ///
  /// Auto uses at most two DD workers from the budget shared with sampling
  /// (MQT_CORE_DD_WORKER_BUDGET). One disables parallelism. A decisive result
  /// cancels the other checker. Conflicting verdicts yield Inconclusive.
  /// ZX runs on the caller without reserving a DD worker.
  size_t workers = 2;

  /// Limit ZX rewrites and residual summation across the entire proof.
  int64_t maxZXRewrites = 100'000;
};

/// A product input that refutes coherent equivalence even up to global phase.
///
/// The states are in logical input order. For k active free inputs the
/// numerical lower bound is the phase-aligned output vector distance
/// divided by sqrt(2^k). Common idle wires cancel from the normalization.
struct SimulationCounterexample {
  std::vector<dd::BasisStates> input;
  double lowerBound;
};

/// Evidence for a program comparison.
///
/// ZX reports only a verdict. NotEquivalent means that some real assignment
/// distinguishes the coherent maps even up to phase, the joint readout
/// probabilities differ, or the selected output labels differ. DD results apply
/// only to the supplied bindings.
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
/// Sampled refutations report a counterexample instead of the full distance.
/// The distance is also absent when the comparison could not be evaluated.
struct VerificationResult {
  VerificationVerdict verdict;
  std::optional<double> distance = std::nullopt;
  std::optional<SimulationCounterexample> counterexample = std::nullopt;

  /// A diagnostic captured by program verification, when available.
  std::optional<std::string> diagnostic = std::nullopt;
};

/// Compare two QCO functions on the selected input domain.
///
/// The checker verifies each enclosing module and its QCO linearity.
/// The caller walks the IR. Use separate modules for concurrent calls.
/// Load the MQT and ZX dialects before sharing a context between calls.
///
/// Quantum arguments correspond by position. For entries without quantum
/// arguments, the layout and source slots recover program order and routing.
/// Without metadata, entry allocation order or static indices define wires.
/// Numerical checks reserve a zero ancilla for each nested scalar allocation
/// they can prove is restored within its scope, including each loop iteration.
///
/// ZX accepts scalar qubit functions and marked entries with static wires
/// or fixed-size allocations. The layout identifies the ancillas. Direct
/// nonrecursive calls and constant-bound scf.for loops use the gate and
/// angle subset of convertToZX. A register index can be a constant or a
/// loop induction variable. Cancellation is checked during expansion,
/// between proof stages and while simplifying diagrams.
///
/// Each side can have its own ancillas initialized to zero. Coherent checks
/// and ZX readout require each ancilla to return to zero for every allowed
/// input and parameter assignment. Proven leakage gives Unsupported.
/// Numerical terminal readout can discard ancillas in any final state.
///
/// Terminal readout accepts only fully defined Boolean or CBit register
/// results. Their identities include
/// result position, register name and bit index. Measured wires may not be
/// used by later gates. Resets, measurement-dependent control and unresolved
/// numerical inputs are unsupported. No external change to the DD tolerance may
/// overlap a call. Invalid IR or options return failure. DD distances within
/// 1e-12 of the threshold are inconclusive. Checks that rely on unitarity or DD
/// compression widen this guard to account for the additional error.
/// Excessive unitarity error is inconclusive. The guard is not a certified
/// error bound.
[[nodiscard]] FailureOr<VerificationResult>
verify(func::FuncOp left, func::FuncOp right,
       const VerificationOptions& options = {},
       const DDArgumentBindings& leftBindings = DDArgumentBindings(),
       const DDArgumentBindings& rightBindings = DDArgumentBindings());

} // namespace mlir::qco
