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

#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>

#define DIALECT_NAME_QCO "qco"

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

#include "mqt/Dialect/QCO/IR/QCOOpsDialect.h.inc" // IWYU pragma: export

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

#define GET_TYPEDEF_CLASSES
#include "mqt/Dialect/QCO/IR/QCOOpsTypes.h.inc" // IWYU pragma: export

//===----------------------------------------------------------------------===//
// Interfaces
//===----------------------------------------------------------------------===//

namespace mlir::qco {

/// Match a ranked tensor of QCO qubits, optionally of a given rank.
[[nodiscard]] inline bool
isQubitTensor(Type type, std::optional<int64_t> rank = std::nullopt) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && (!rank || tensor.getRank() == *rank) &&
         isa<QubitType>(tensor.getElementType());
}

/// Match the quantum arguments and results of a QCO function.
[[nodiscard]] inline bool isQubitOrTensor(Type type) {
  return isa<QubitType>(type) || isQubitTensor(type);
}

/// Check whether a region captures a qubit or one-dimensional qubit container.
///
/// Includes uses in nested regions, but permits values defined in the scope.
[[nodiscard]] bool hasLinearQubitCapture(Operation* operation);

/// Require quantum values to enter regions through explicit block arguments.
///
/// Classical captures and quantum values defined within the scope are allowed.
[[nodiscard]] LogicalResult verifyQubitScope(Operation* operation);

/// Prevent implicit quantum captures while allowing classical captures.
template <typename ConcreteType>
class QubitScope : public OpTrait::TraitBase<ConcreteType, QubitScope> {
public:
  static LogicalResult verifyRegionTrait(Operation* operation) {
    return verifyQubitScope(operation);
  }
};

/// Build a standard gate matrix from a statically sized parameter list.
template <typename GateOp, size_t N>
[[nodiscard]] decltype(auto)
getStandardGateMatrix(const std::array<double, N>& parameters) {
  if constexpr (N == 0) {
    return GateOp::getUnitaryMatrix();
  } else {
    return std::apply(GateOp::unitaryMatrix, parameters);
  }
}

/// Trait for operations with a fixed number of target qubits and
/// parameters
///
/// This trait indicates that an operation has a fixed number of target
/// qubits and parameters, specified by the template parameters T and P. This is
/// helpful for defining operations with known arities, allowing for static
/// verification and code generation optimizations.
/// @tparam T The target arity.
/// @tparam P The parameter arity.
template <size_t T, size_t P> class TargetAndParameterArityTrait {
public:
  template <typename ConcreteType>
  class Impl : public OpTrait::TraitBase<ConcreteType, Impl> {
  public:
    static size_t getNumQubits() { return T; }
    static constexpr size_t getNumTargets() { return T; }
    static size_t getNumControls() { return 0; }

    OperandRange getInputQubits() {
      return this->getOperation()->getOperands().slice(0, T);
    }
    ResultRange getOutputQubits() { return this->getOperation()->getResults(); }

    static constexpr size_t getNumParams() { return P; }

    OperandRange getParameters() {
      return this->getOperation()->getOperands().slice(T, P);
    }

    [[nodiscard]] bool hasCompileTimeKnownUnitaryMatrix() {
      return P == 0 || getConstantParameters().has_value();
    }

    /// Compute the standard gate matrix when its parameters fold to finite
    /// values.
    [[nodiscard]] auto getUnitaryMatrix()
      requires(P > 0)
    {
      const auto parameters = getConstantParameters();
      return parameters ? std::optional{getStandardGateMatrix<ConcreteType>(
                              *parameters)}
                        : std::nullopt;
    }

  private:
    [[nodiscard]] std::optional<std::array<double, P>> getConstantParameters() {
      std::array<double, P> parameters{};
      for (auto [i, operand] : llvm::enumerate(getParameters())) {
        const auto value = mqt::valueToConstantDouble(operand);
        if (!value || !std::isfinite(*value)) {
          return std::nullopt;
        }
        parameters[i] = *value;
      }
      return parameters;
    }
  };
};

} // namespace mlir::qco
