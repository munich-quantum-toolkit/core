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

#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

using namespace mlir;
using namespace mlir::qc;

void CtrlOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                   ValueRange controls, ValueRange targets,
                   const function_ref<void(ValueRange)>& body) {
  build(odsBuilder, odsState, controls, targets);
  mqt::buildModifierBody<QubitType, YieldOp>(odsBuilder, odsState,
                                             targets.size(), body);
}

void CtrlOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                   ValueRange controls, Value target,
                   const function_ref<void(Value)>& bodyBuilder) {
  build(odsBuilder, odsState, controls, ValueRange{target},
        [&](ValueRange args) { bodyBuilder(args.front()); });
}

LogicalResult CtrlOp::verify() {
  return detail::verifyModifierBody(getOperation(), *getBody());
}

void CtrlOp::getLoweringPatterns(RewritePatternSet& results,
                                 MLIRContext* context) {
  results.add<mqt::ReduceCtrl<detail::PatternOps>>(context);
  getCanonicalizationPatterns(results, context);
}

void CtrlOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                         MLIRContext* context) {
  results.add(mqt::eraseEmptyModifier<UnitaryOpInterface, CtrlOp>);
  results.add<mqt::NormalizeModifierTargets<detail::PatternOps, CtrlOp>>(
      context);
}
