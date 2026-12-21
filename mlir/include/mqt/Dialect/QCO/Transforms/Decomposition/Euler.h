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

#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Pauli.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/LogicalResult.h"

#include <array>
#include <cstddef>
#include <optional>

namespace mlir {
class Block;
class Operation;
class RewriterBase;
} // namespace mlir

namespace mlir::qco {
class UnitaryOpInterface;
} // namespace mlir::qco

namespace mlir::qco::decomposition {

using SingleQubitBasis = CompilerTarget::SingleQubitBasis;
using RotationParameter = mqt::FloatParameter;

/// Reduce a gate angle modulo 4*pi before adding fixed Euler offsets.
///
/// This preserves SU(2) phase and avoids losing offsets for large angles.
[[nodiscard]] RotationParameter
normalizeRotationParameter(OpBuilder& builder, Location loc,
                           RotationParameter angle);

/// Normalize arithmetic built with FloatExpression without revisiting its DAG.
///
/// Only direct constants are folded. Use the overload above to evaluate an
/// existing SSA expression first.
[[nodiscard]] mqt::FloatExpression
normalizeRotationParameter(mqt::FloatExpression angle);

/// Add finite rotation angles, keeping constant arithmetic on host doubles.
///
/// Unknown SSA operands must dominate the insertion point. Exact zero angles
/// are additive identities; no angle normalization is applied.
[[nodiscard]] RotationParameter
addRotationParameters(OpBuilder& builder, Location loc,
                      const RotationParameter& lhs,
                      const RotationParameter& rhs);

struct RotationAngleTerm {
  Value value;
  double scale = 1.;
  size_t count = 1; ///< Apply only after reducing the scaled angle modulo 4π.
};

/// Count equal SSA terms and cancel opposites without creating IR.
///
/// Dyadic input scaling is recognized; different surviving coefficients remain
/// separate for accuracy.
void simplifyRotationAngles(SmallVectorImpl<RotationAngleTerm>& angles);

/// Emit a simplified angle sum, normalizing before balanced addition.
[[nodiscard]] Value emitRotationAngleSum(OpBuilder& builder, Location loc,
                                         ArrayRef<RotationAngleTerm> angles);

/// Sum commuting rotation angles with logarithmic expression depth.
///
/// Cancel inverse SSA terms before reducing each surviving angle modulo 4*pi.
[[nodiscard]] Value sumRotationAngles(OpBuilder& builder, Location loc,
                                      ArrayRef<Value> angles);

/// Parses a basis name (e.g. `zyz`, `zsxx`; case-insensitive).
///
/// @param basis The basis name.
/// @return The parsed basis, or `std::nullopt` if unrecognized.
[[nodiscard]] std::optional<SingleQubitBasis>
parseSingleQubitBasis(StringRef basis);

/// Euler angles `(theta, phi, lambda)` and global phase for a 2x2
/// unitary.
///
/// The decomposition obeys `matrix == e^{i*phase} * K(phi) * A(theta) *
/// K(lambda)` where `(K, A)` are the rotation axes of the chosen @ref
/// SingleQubitBasis.
struct EulerAngles {
  double theta = 0.0;  ///< Middle rotation angle.
  double phi = 0.0;    ///< First outer rotation angle.
  double lambda = 0.0; ///< Second outer rotation angle.
  double phase = 0.0;  ///< Global phase in radians.
};

/// Returns whether @p op belongs to @p basis.
[[nodiscard]] bool
isSingleQubitBasisGate(Operation* op,
                       const CompilerTarget::SynthesisBasis& basis);

/// Extracts `(theta, phi, lambda, phase)` of @p matrix in @p basis.
///
/// @param matrix The single-qubit unitary to decompose.
/// @param basis The single-qubit synthesis basis.
/// @return The extracted Euler angles and global phase.
[[nodiscard]] EulerAngles anglesFromUnitary(const Matrix2x2& matrix,
                                            SingleQubitBasis basis);

/// Emit a single-qubit unitary in @p basis and return the output wire.
///
/// By default the correction is emitted as a global phase. Compound
/// decompositions may instead sum it into @p accumulatedPhase and share
/// the builder for numeric angles via @p constant.
///
/// Return a null value without emitting IR if the plan fails to shorten
/// @p runSize or exceeds @p maxNonZSteps. Both limits are optional.
[[nodiscard]] Value synthesizeUnitary1QEuler(
    OpBuilder& builder, Location loc, Value qubit, const Matrix2x2& composed,
    const CompilerTarget::SynthesisBasis& basis,
    double* accumulatedPhase = nullptr,
    function_ref<Value(double)> constant = nullptr,
    std::optional<std::size_t> runSize = std::nullopt,
    std::optional<std::size_t> maxNonZSteps = std::nullopt);

/// Emit basis Euler angles `(theta, phi, lambda, phase)`.
///
/// For the U basis, phase is the correction multiplying U(theta, phi, lambda).
[[nodiscard]] Value
emitParameterizedEulerAngles(OpBuilder& builder, Location loc, Value qubit,
                             const std::array<RotationParameter, 4>& angles,
                             const CompilerTarget::SynthesisBasis& basis);

/// Synthesize an elementary Pauli rotation without evaluating its angle.
///
/// Constant frame changes and their phases use the ordinary Euler emitter.
[[nodiscard]] Value
synthesizePauliRotation1Q(OpBuilder& builder, Location loc, Value qubit,
                          PauliAxis axis, RotationParameter angle,
                          const CompilerTarget::SynthesisBasis& basis);

/// Collect numeric synthesis phases in function blocks that survive the
/// rewrites. Contributions to the given entry point can be discarded.
class SynthesisPhases {
public:
  explicit SynthesisPhases(Operation* entryToDrop)
      : entryToDrop_(entryToDrop) {}

  /// Return whether the contribution belongs to a function block we handle.
  bool record(OpBuilder& builder, Location loc, double phase);
  /// Emit each retained sum at its block terminator and clear the accumulator.
  void flush(OpBuilder& builder);

private:
  struct Contribution {
    Location loc;
    mqt::ConstantPhase sum;
  };
  Operation* entryToDrop_;
  llvm::SmallMapVector<Block*, Contribution, 1> blocks_;
};

/// Materializes one accumulated phase correction when needed.
///
/// @param builder Builder for the operation.
/// @param loc Location of the operation.
/// @param phase Global phase in radians.
/// @param phases Optional accumulator for function-body contributions.
void emitGPhaseIfNeeded(OpBuilder& builder, Location loc, double phase,
                        SynthesisPhases* phases = nullptr);

/// Reduce a generated runtime phase before later phase offsets are added.
void emitGPhaseIfNeeded(OpBuilder& builder, Location loc, Value phase);

/// Returns whether @p op supports runtime one-qubit synthesis.
[[nodiscard]] bool canSynthesizeParameterizedUnitary1Q(Operation* op);

/// Synthesizes one supported runtime-parameterized operation in @p basis.
///
/// Leaves operations that already belong to @p basis unchanged.
///
/// @pre `canSynthesizeParameterizedUnitary1Q(op)` is true.
void synthesizeParameterizedUnitary1Q(
    RewriterBase& rewriter, Operation* op,
    const CompilerTarget::SynthesisBasis& basis);

/// Extract known Euler parameters without reconstructing a symbolic matrix.
///
/// Fall back to the constant matrix if no direct identity is available.
[[nodiscard]] std::optional<std::array<RotationParameter, 4>>
eulerAnglesFromOperation(OpBuilder& builder, Location loc,
                         UnitaryOpInterface operation, SingleQubitBasis basis);

/// Extract known ZYZ angles for Z-frame propagation.
[[nodiscard]] std::optional<std::array<RotationParameter, 4>>
zyzAnglesFromOperation(OpBuilder& builder, Location loc,
                       UnitaryOpInterface operation);

} // namespace mlir::qco::decomposition
