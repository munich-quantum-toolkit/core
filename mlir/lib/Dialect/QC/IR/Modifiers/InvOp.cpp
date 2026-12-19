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
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "ModifierUtils.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

using namespace mlir;
using namespace mlir::qc;

void InvOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                  ValueRange qubits,
                  const function_ref<void(ValueRange)>& body) {
  build(odsBuilder, odsState, qubits);
  mqt::buildModifierBody<QubitType>(odsBuilder, odsState, qubits.size(),
                                    [&](OpBuilder& builder, Block& block) {
                                      body(block.getArguments());
                                      YieldOp::create(builder,
                                                      odsState.location);
                                    });
}

void InvOp::build(OpBuilder& odsBuilder, OperationState& odsState, Value qubit,
                  const function_ref<void(Value)>& bodyBuilder) {
  odsState.addOperands(qubit);
  odsState.addRegion();
  mqt::buildModifierBody<QubitType>(
      odsBuilder, odsState, 1, [&](OpBuilder& builder, Block& block) {
        bodyBuilder(block.getArgument(0));
        YieldOp::create(builder, odsState.location);
      });
}

LogicalResult InvOp::verify() {
  return detail::verifyModifierBody(getOperation(), *getBody());
}

void InvOp::getLoweringPatterns(RewritePatternSet& results,
                                MLIRContext* context) {
  results.add<mqt::CancelNestedInv<detail::PatternOps>,
              mqt::MoveCtrlOutside<detail::PatternOps, InvOp>,
              mqt::InvPowToNegPow<detail::PatternOps>,
              mqt::InlineSelfAdjoint<detail::PatternOps>,
              mqt::ReplaceWithKnownGates<detail::PatternOps>>(context);
  getCanonicalizationPatterns(results, context);
}

void InvOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                        MLIRContext* context) {
  results.add(mqt::eraseEmptyModifier<UnitaryOpInterface, InvOp>);
  results.add<mqt::DropUnusedTargets<detail::PatternOps, InvOp>>(context);
}
