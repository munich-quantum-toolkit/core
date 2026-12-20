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
#include "mqt/Dialect/MQT/Utils/ModifierPatterns.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "ModifierUtils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <optional>
#include <variant>

using namespace mlir;
using namespace mlir::qc;
using namespace mlir::mqt;

std::optional<double> PowOp::getExponentValue() {
  return mlir::mqt::valueToDouble(getExponent());
}

void PowOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  const std::variant<double, Value>& exponent,
                  ValueRange qubits,
                  const function_ref<void(ValueRange)>& bodyBuilder) {
  auto expValue = variantToValue(odsBuilder, odsState.location, exponent);
  build(odsBuilder, odsState, expValue, qubits);
  auto& block = odsState.regions.front()->emplaceBlock();

  auto qubitType = QubitType::get(odsBuilder.getContext());
  for (size_t i = 0; i < qubits.size(); ++i) {
    block.addArgument(qubitType, odsState.location);
  }

  const OpBuilder::InsertionGuard guard(odsBuilder);
  odsBuilder.setInsertionPointToStart(&block);
  bodyBuilder(block.getArguments());
  YieldOp::create(odsBuilder, odsState.location);
}

void PowOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  const std::variant<double, Value>& exponent, Value qubit,
                  const function_ref<void(Value)>& bodyBuilder) {
  auto expValue = variantToValue(odsBuilder, odsState.location, exponent);
  odsState.addOperands(expValue);
  odsState.addOperands(qubit);
  odsState.addRegion();
  auto& block = odsState.regions.front()->emplaceBlock();
  block.addArgument(QubitType::get(odsBuilder.getContext()), odsState.location);

  const OpBuilder::InsertionGuard guard(odsBuilder);
  odsBuilder.setInsertionPointToStart(&block);
  bodyBuilder(block.getArgument(0));
  YieldOp::create(odsBuilder, odsState.location);
}

LogicalResult PowOp::verify() {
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

void PowOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                        MLIRContext* context) {
  results.add(mqt::eraseEmptyModifier<UnitaryOpInterface, PowOp>);
  results.add<mqt::DropUnusedTargets<detail::PatternOps, PowOp>>(context);
}
