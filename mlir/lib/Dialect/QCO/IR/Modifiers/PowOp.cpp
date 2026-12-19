/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/GatePowering.h"
#include "mqt/Dialect/MQT/Utils/ModifierPatterns.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "ModifierUtils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>

using namespace mlir;
using namespace mlir::qco;
using namespace mlir::mqt;

std::optional<double> PowOp::getExponentValue() {
  return mlir::mqt::valueToDouble(getExponent());
}

void PowOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  ValueRange qubits,
                  const std::variant<double, Value>& exponent) {
  auto expValue = variantToValue(odsBuilder, odsState.location, exponent);
  build(odsBuilder, odsState, qubits.getTypes(), expValue, qubits);
}

void PowOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  ValueRange qubits,
                  const std::variant<double, Value>& exponent,
                  function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
  build(odsBuilder, odsState, qubits, exponent);
  auto& block = odsState.regions.front()->emplaceBlock();

  const auto qubitType = QubitType::get(odsBuilder.getContext());
  for (size_t i = 0; i < qubits.size(); ++i) {
    block.addArgument(qubitType, odsState.location);
  }

  const OpBuilder::InsertionGuard guard(odsBuilder);
  odsBuilder.setInsertionPointToStart(&block);
  YieldOp::create(odsBuilder, odsState.location,
                  bodyBuilder(block.getArguments()));
}

void PowOp::build(OpBuilder& odsBuilder, OperationState& odsState, Value qubit,
                  const std::variant<double, Value>& exponent,
                  function_ref<Value(Value)> bodyBuilder) {
  auto expValue = variantToValue(odsBuilder, odsState.location, exponent);
  build(odsBuilder, odsState, qubit.getType(), expValue, qubit);
  auto& block = odsState.regions.front()->emplaceBlock();
  block.addArgument(QubitType::get(odsBuilder.getContext()), odsState.location);

  const OpBuilder::InsertionGuard guard(odsBuilder);
  odsBuilder.setInsertionPointToStart(&block);
  YieldOp::create(odsBuilder, odsState.location,
                  bodyBuilder(block.getArgument(0)));
}

LogicalResult PowOp::verifyRegions() {
  return detail::verifyModifierBody(getOperation(), *getBody());
}

void PowOp::getLoweringPatterns(RewritePatternSet& results,
                                MLIRContext* context) {
  results.add<FoldPowIntoGate<detail::PatternOps>,
              mqt::MergeNestedPow<detail::PatternOps>,
              mqt::MoveCtrlOutside<detail::PatternOps, PowOp>,
              mqt::NegPowToInvPow<detail::PatternOps>>(context);
  getCanonicalizationPatterns(results, context);
}

// This structural query deliberately avoids constructing the body matrix or
// running the eigensolver. A true result means all inputs needed to attempt the
// computation are known; getUnitaryMatrix() can still fail for unsupported
// bodies or numerical reasons.
bool PowOp::hasCompileTimeKnownUnitaryMatrix() {
  return mqt::valueToConstantDouble(getExponent()).has_value() &&
         all_of(getBody()->getOps<UnitaryOpInterface>(),
                [](UnitaryOpInterface op) {
                  return op.hasCompileTimeKnownUnitaryMatrix();
                });
}

std::optional<DynamicMatrix> PowOp::getUnitaryMatrix() {
  // Matrix queries evaluate computed exponents like gate parameters.
  const auto exponent = mqt::valueToConstantDouble(getExponent());
  return exponent ? getUnitaryMatrix(*exponent) : std::nullopt;
}

std::optional<DynamicMatrix> PowOp::getUnitaryMatrix(double p) {
  if (!std::isfinite(p)) {
    return std::nullopt;
  }
  if (getNumTargets() == 1) {
    if (auto gate = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*getBody())) {
      if (const auto period =
              getFixedGatePowerPeriod(gate->getName().stripDialect())) {
        p = std::remainder(p, static_cast<double>(period));
      }
    }
  }

  auto matrix = composeBodyMatrix(*getBody(), getNumTargets());
  if (!matrix || p == 1.) {
    return matrix;
  }
  if (p == 0.) {
    return DynamicMatrix::identity(matrix->cols());
  }
  if (p == -1.) {
    return matrix->adjoint();
  }
  if (p == 2.) {
    return *matrix * *matrix;
  }

  auto eigen = matrix->eigenDecomposition();
  if (!eigen) {
    return std::nullopt;
  }
  auto& v = eigen->eigenvectors;
  const auto adjoint = v.adjoint();
  const auto dim = v.cols();
  // Degenerate eigenspaces can yield non-orthonormal eigenvectors.
  constexpr double eigenSolverTol = 1e-10;
  if (!(v * adjoint).isApprox(DynamicMatrix::identity(dim), eigenSolverTol)) {
    return std::nullopt;
  }

  // U^p = V D^p V†. Scale the columns of V in place instead of building D^p.
  for (std::int64_t col = 0; col < dim; ++col) {
    const auto factor =
        std::pow(eigen->eigenvalues[static_cast<size_t>(col)], p);
    for (std::int64_t row = 0; row < dim; ++row) {
      v(row, col) *= factor;
    }
  }
  return v * adjoint;
}

void PowOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                        MLIRContext* context) {
  results.add(mqt::eraseEmptyModifier<UnitaryOpInterface, PowOp>);
  results.add<mqt::DropUnusedTargets<detail::PatternOps, PowOp>>(context);
}
