/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"

#include "llvm/ADT/DenseMap.h"

namespace mlir::mqt {

#define GEN_PASS_DEF_SIMPLIFYCLASSICALCONTROL
#include "mqt/Dialect/MQT/Transforms/Passes.h.inc"

static bool propagateConditions(Operation* root) {
  struct Condition {
    Region* region;
    Value constant;
  };
  OpBuilder builder(root->getContext());
  DenseMap<Value, Condition> conditions;
  bool changed = false;
  root->walk([&](Operation* op, const WalkStage& stage) {
    if (stage.isBeforeAllRegions() && !conditions.empty()) {
      for (OpOperand& operand : op->getOpOperands()) {
        auto it = conditions.find(operand.get());
        if (it == conditions.end()) {
          continue;
        }
        auto& [region, constant] = it->second;
        if (!constant) {
          builder.setInsertionPointToStart(&region->front());
          constant = arith::ConstantIntOp::create(
              builder, op->getLoc(), region->getRegionNumber() == 0, 1);
          changed = true;
        }
        operand.set(constant);
      }
    }
    // A nested branch using an outer condition now uses its constant.
    // Each active branch therefore has a distinct key.
    if (auto branch = dyn_cast<qco::IfOp>(op)) {
      Value condition = branch.getCondition();
      if (stage.isAfterAllRegions()) {
        conditions.erase(condition);
      } else if (!condition.hasOneUse()) {
        conditions[condition] = {&op->getRegion(stage.getNextRegion()), {}};
      }
    }
  });
  return changed;
}

namespace {
struct SimplifyClassicalControl final
    : impl::SimplifyClassicalControlBase<SimplifyClassicalControl> {
  using SimplifyClassicalControlBase::SimplifyClassicalControlBase;

protected:
  void runOnOperation() override {
    if (!propagateConditions(getOperation())) {
      markAllAnalysesPreserved();
    }
  }
};

} // namespace

void simplifyClassicalControl(Operation* operation) {
  propagateConditions(operation);
}

} // namespace mlir::mqt
