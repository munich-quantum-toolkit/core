/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/ModifierPatterns.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "ModifierUtils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

using namespace mlir;
using namespace mlir::qco;

void InvOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  ValueRange qubits,
                  function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
  build(odsBuilder, odsState, qubits);
  mqt::buildModifierBody<QubitType>(odsBuilder, odsState, qubits.size(),
                                    [&](OpBuilder& builder, Block& block) {
                                      YieldOp::create(
                                          builder, odsState.location,
                                          bodyBuilder(block.getArguments()));
                                    });
}

void InvOp::build(OpBuilder& odsBuilder, OperationState& odsState, Value qubit,
                  function_ref<Value(Value)> bodyBuilder) {
  build(odsBuilder, odsState, qubit.getType(), qubit);
  mqt::buildModifierBody<QubitType>(
      odsBuilder, odsState, 1, [&](OpBuilder& builder, Block& block) {
        YieldOp::create(builder, odsState.location,
                        bodyBuilder(block.getArgument(0)));
      });
}

LogicalResult InvOp::verifyRegions() {
  return detail::verifyModifierBody(getOperation(), *getBody());
}

void InvOp::getLoweringPatterns(RewritePatternSet& results,
                                MLIRContext* context) {
  results.add<mqt::MoveCtrlOutside<detail::PatternOps, InvOp>,
              mqt::InvPowToNegPow<detail::PatternOps>,
              mqt::InlineSelfAdjoint<detail::PatternOps>,
              mqt::ReplaceWithKnownGates<detail::PatternOps>,
              mqt::CancelNestedInv<detail::PatternOps>>(context);
  getCanonicalizationPatterns(results, context);
}

bool InvOp::hasCompileTimeKnownUnitaryMatrix() {
  return all_of(getBody()->getOps<UnitaryOpInterface>(),
                [](UnitaryOpInterface op) {
                  return op.hasCompileTimeKnownUnitaryMatrix();
                });
}

std::optional<DynamicMatrix> InvOp::getUnitaryMatrix() {
  if (const auto composed = composeBodyMatrix(*getBody(), getNumTargets())) {
    return composed->adjoint();
  }
  return std::nullopt;
}

void InvOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                        MLIRContext* context) {
  results.add(mqt::eraseEmptyModifier<UnitaryOpInterface, InvOp>);
  results.add<mqt::DropUnusedTargets<detail::PatternOps, InvOp>>(context);
}
