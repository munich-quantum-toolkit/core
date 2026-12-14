/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "ModifierUtils.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

using namespace mlir;
using namespace mlir::qco;

namespace {

/// Cancel adjacent controlled inverses and combine constant rotations.
struct SimplifyAdjacentControls final : OpRewritePattern<CtrlOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(CtrlOp op,
                                PatternRewriter& rewriter) const override {
    if (op.getNumControls() == 0) {
      return failure();
    }
    auto next = dyn_cast<CtrlOp>(*op.getOutputControl(0).user_begin());
    if (!next || next->getBlock() != op->getBlock() ||
        op.getNumControls() != next.getNumControls() ||
        !llvm::equal(op.getOutputQubits(), next.getInputQubits())) {
      return failure();
    }
    auto first = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
    auto second = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*next.getBody());
    if (!first || !second ||
        !llvm::equal(first.getInputQubits(), op.getBody()->getArguments()) ||
        !llvm::equal(second.getInputQubits(), next.getBody()->getArguments())) {
      return failure();
    }
    // Folding in place keeps the order of every surviving operation valid.
    if (getFixedGateInverseType(first.getOperation()) ==
        second->getName().getTypeID()) {
      rewriter.replaceOp(next, op.getInputQubits());
      rewriter.eraseOp(op);
      return success();
    }
    if (first->getName() != second->getName() ||
        !isa<POp, RXOp, RYOp, RZOp, RXXOp, RYYOp, RZZOp, RZXOp>(
            first.getOperation())) {
      return failure();
    }
    // Target-aware combining preserves native fixed-angle gates.
    auto moduleOp = op->getParentOfType<ModuleOp>();
    if (moduleOp && moduleOp->hasAttr("mqt.target_env")) {
      return failure();
    }
    const auto lhs = mqt::valueToDouble(first.getParameter(0));
    const auto rhs = mqt::valueToDouble(second.getParameter(0));
    const auto sum =
        lhs && rhs ? mqt::addConstantAngles(*lhs, *rhs) : std::nullopt;
    if (!sum) {
      return failure();
    }
    auto theta = mqt::constantFromScalar(rewriter, op.getLoc(), *sum);
    rewriter.modifyOpInPlace(first, [&] {
      first->setOperand(first.getParameters().getBeginOperandIndex(), theta);
    });
    rewriter.replaceOp(next, op.getResults());
    return success();
  }
};

/// Inline uncontrolled bodies and reduce controls around a single gate.
struct ReduceCtrl final : OpRewritePattern<CtrlOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(CtrlOp op,
                                PatternRewriter& rewriter) const override {
    if (op.getNumControls() == 0) {
      mqt::inlineModifierBody(op, *op.getBody(), op.getTargetsIn(), rewriter);
      return success();
    }

    auto inner = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
    if (!inner || inner.getNumQubits() != op.getNumTargets()) {
      return failure();
    }
    auto* innerOp = inner.getOperation();
    if (auto nested = dyn_cast<CtrlOp>(innerOp)) {
      mergeNested(op, nested, rewriter);
      return success();
    }
    // Control does not change an identity gate or barrier.
    if (isa<IdOp, BarrierOp>(innerOp)) {
      mqt::inlineModifierBody(op, *op.getBody(), op.getTargetsIn(), rewriter,
                              op.getControlsIn());
      return success();
    }

    auto gPhaseOp = dyn_cast<GPhaseOp>(innerOp);
    if (!gPhaseOp) {
      return failure();
    }

    mqt::hoistSupportingOpsBefore(*op.getBody(), gPhaseOp, op, rewriter);

    auto* relative = mqt::createControlledPhase<CtrlOp, POp>(
        rewriter, op.getLoc(), op.getControlsIn(), gPhaseOp.getTheta());
    rewriter.replaceOp(op, relative);
    return success();
  }

private:
  static void mergeNested(CtrlOp op, CtrlOp innerCtrlOp,
                          PatternRewriter& rewriter) {
    // Resolve the inner block arguments to outer targets. Preserve target
    // order so the merged control can reuse the inner body.
    auto outerTargets = op.getTargetsIn();
    auto innerControls = innerCtrlOp.getControlsIn();
    auto innerTargets = innerCtrlOp.getTargetsIn();

    SmallVector<Value> controls(op.getControlsIn());
    for (auto control : innerControls) {
      controls.push_back(mqt::getValueFromBlockArgument(control, outerTargets));
    }
    const auto targets = llvm::map_to_vector(innerTargets, [&](Value t) {
      return mqt::getValueFromBlockArgument(t, outerTargets);
    });

    mqt::hoistSupportingOpsBefore(*op.getBody(), innerCtrlOp, op, rewriter);

    auto merged =
        CtrlOp::create(rewriter, op.getLoc(), controls, targets,
                       [&](ValueRange mergedTargets) -> SmallVector<Value> {
                         return mqt::inlineBodyReturningYields(
                             *innerCtrlOp.getBody(), mergedTargets, rewriter);
                       });

    // Every qubit output of the original control follows its input qubit to the
    // corresponding output of the merged control.
    qco::detail::replacePermutedModifier(op, merged, rewriter);
  }
};

/// Drop the target qubits that the body does not use.
struct DropUnusedTargets final : OpRewritePattern<CtrlOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(CtrlOp op,
                                PatternRewriter& rewriter) const override {
    auto* body = op.getBody();
    const auto used = qco::detail::getUsedQubitIndices(*body);
    if (used.size() == op.getNumTargets()) {
      return failure();
    }

    const auto targets = llvm::map_to_vector(
        used, [&](const size_t index) { return op.getTargetsIn()[index]; });
    auto newOp =
        CtrlOp::create(rewriter, op.getLoc(), op.getControlsIn(), targets,
                       [&](ValueRange args) -> SmallVector<Value> {
                         return qco::detail::inlineNarrowedBody(
                             *body, op.getTargetsIn(), used, args, rewriter);
                       });

    SmallVector<Value> results(newOp.getControlsOut());
    llvm::append_range(results,
                       qco::detail::restoreUnusedQubits(op.getTargetsIn(), used,
                                                        newOp.getTargetsOut()));
    rewriter.replaceOp(op, results);
    return success();
  }
};

} // namespace

size_t CtrlOp::getNumBodyUnitaries() {
  return mqt::getNumBodyUnitaries<UnitaryOpInterface>(*getBody());
}

UnitaryOpInterface CtrlOp::getBodyUnitary(const size_t i) {
  return mqt::getBodyUnitary<UnitaryOpInterface>(*getBody(), i);
}

Value CtrlOp::getInputForOutput(Value output) {
  if (auto result = dyn_cast<OpResult>(output);
      result && result.getOwner() == getOperation()) {
    return getInputQubit(result.getResultNumber());
  }
  llvm::reportFatalUsageError("Given qubit is not an output of the operation");
}

Value CtrlOp::getOutputForInput(Value input) {
  for (auto [in, out] : llvm::zip_equal(getInputQubits(), getOutputQubits())) {
    if (in == input) {
      return out;
    }
  }
  llvm::reportFatalUsageError("Given qubit is not an input of the operation");
}

void CtrlOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                   ValueRange controls, ValueRange targets,
                   function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
  build(odsBuilder, odsState, controls, targets);
  mqt::buildModifierBody<QubitType>(odsBuilder, odsState, targets.size(),
                                    [&](OpBuilder& builder, Block& block) {
                                      YieldOp::create(
                                          builder, odsState.location,
                                          bodyBuilder(block.getArguments()));
                                    });
}

void CtrlOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                   ValueRange controls, Value target,
                   function_ref<Value(Value)> bodyBuilder) {
  build(odsBuilder, odsState, controls.getTypes(), target.getType(), controls,
        target);
  mqt::buildModifierBody<QubitType>(
      odsBuilder, odsState, 1, [&](OpBuilder& builder, Block& block) {
        YieldOp::create(builder, odsState.location,
                        bodyBuilder(block.getArgument(0)));
      });
}

void CtrlOp::build(OpBuilder& odsBuilder, OperationState& odsState,
                   Value control, Value target,
                   function_ref<Value(Value)> bodyBuilder) {
  build(odsBuilder, odsState, ValueRange{control}, target, bodyBuilder);
}

LogicalResult CtrlOp::verifyRegions() {
  if (getControlsIn().size() != getControlsOut().size()) {
    return emitOpError("number of output controls must match input controls");
  }
  return detail::verifyModifierBody(getOperation(), *getBody());
}

void CtrlOp::getLoweringPatterns(RewritePatternSet& results,
                                 MLIRContext* context) {
  results.add<ReduceCtrl>(context);
  getCanonicalizationPatterns(results, context);
}

bool CtrlOp::hasCompileTimeKnownUnitaryMatrix() {
  return all_of(getBody()->getOps<UnitaryOpInterface>(),
                [](UnitaryOpInterface op) {
                  return op.hasCompileTimeKnownUnitaryMatrix();
                });
}

bool CtrlOp::getUnitaryMatrix4x4(Matrix4x4& out) {
  auto gate =
      dyn_cast_if_present<UnitaryOpInterface>(getSingleTargetGate(*this));
  if (!gate || getNumOperands() != 2 || !gate.isSingleQubit()) {
    const auto matrix = getUnitaryMatrix();
    return matrix && out.assignFrom(*matrix);
  }

  Matrix2x2 target;
  if (!gate.getUnitaryMatrix2x2(target)) {
    return false;
  }
  const auto& [a, b, c, d] = target.data;
  out = {
      1, 0, 0, 0, 0, 1, 0, 0, // control off
      0, 0, a, b, 0, 0, c, d, // control on
  };
  return true;
}

std::optional<DynamicMatrix> CtrlOp::getUnitaryMatrix() {
  if (getNumQubits() > kMaxModifierTargetQubits) {
    return std::nullopt;
  }
  const auto body = composeBodyMatrix(*getBody(), getNumTargets());
  if (!body) {
    return std::nullopt;
  }
  auto matrix =
      DynamicMatrix::identity(static_cast<int64_t>(1ULL << getNumQubits()));
  matrix.setBottomRightCorner(*body);
  return matrix;
}

void CtrlOp::getCanonicalizationPatterns(RewritePatternSet& results,
                                         MLIRContext* context) {
  results.add(mqt::eraseEmptyModifier<UnitaryOpInterface, CtrlOp>);
  results.add<DropUnusedTargets>(context);
}

void CtrlOp::getOptimizationPatterns(RewritePatternSet& results,
                                     MLIRContext* context) {
  getLoweringPatterns(results, context);
  results.add<SimplifyAdjacentControls>(context);
}
