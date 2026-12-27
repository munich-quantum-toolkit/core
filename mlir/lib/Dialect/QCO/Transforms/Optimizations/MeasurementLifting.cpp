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
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/STLExtras.h"

#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_MEASUREMENTLIFTING
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

static void swapGateWithMeasurement(UnitaryOpInterface gate,
                                    MeasureOp measurement,
                                    mlir::PatternRewriter& rewriter) {
  auto measurementInput = measurement.getQubitIn();
  auto gateInput = gate.getInputForOutput(measurementInput);
  rewriter.modifyOpInPlace(
      measurement, [&] { measurement.getQubitInMutable().assign(gateInput); });
  rewriter.modifyOpInPlace(gate, [&] {
    gate->replaceUsesOfWith(gateInput, measurement.getQubitOut());
  });
  rewriter.replaceAllUsesExcept(measurement.getQubitOut(), measurementInput,
                                gate);
  rewriter.moveOpBefore(measurement, gate);
}

namespace {
/// This pattern is responsible for lifting measurements above any phase
/// gates.
struct LiftMeasurementsAbovePhaseGatesPattern final
    : mlir::OpRewritePattern<MeasureOp> {

  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(MeasureOp op,
                  mlir::PatternRewriter& rewriter) const override {
    auto gate = op.getQubitIn().getDefiningOp<UnitaryOpInterface>();

    if (!gate || !isDiagonalGate(gate.getOperation())) {
      return mlir::failure();
    }

    if (gate.isSingleQubit()) {
      rewriter.replaceOp(gate.getOperation(), gate.getInputQubits());
      return mlir::success();
    }

    swapGateWithMeasurement(gate, op, rewriter);
    return mlir::success();
  }
};

/// This pattern is responsible for lifting measurements above any
/// anti-diagonal gates.
struct LiftMeasurementsAboveInvertingGatesPattern final
    : mlir::OpRewritePattern<MeasureOp> {

  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(MeasureOp op,
                  mlir::PatternRewriter& rewriter) const override {
    auto gate = op.getQubitIn().getDefiningOp<UnitaryOpInterface>();

    if (!gate || !isa<XOp, YOp>(gate.getOperation())) {
      return mlir::failure();
    }

    swapGateWithMeasurement(gate, op, rewriter);
    rewriter.setInsertionPointAfter(op);
    mlir::Value trueConstant = mlir::arith::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getBoolAttr(true));
    auto inversion = mlir::arith::XOrIOp::create(rewriter, op.getLoc(),
                                                 op.getResult(), trueConstant);
    rewriter.replaceAllUsesExcept(op.getResult(), inversion.getResult(),
                                  inversion);
    return mlir::success();
  }
};

/// This pattern is responsible for applying the "deferred measurement
/// principle", lifting measurements above controls.
struct LiftMeasurementsAboveControlsPattern final
    : mlir::OpRewritePattern<MeasureOp> {

  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(MeasureOp op,
                  mlir::PatternRewriter& rewriter) const override {
    auto qubitVariable = op.getQubitIn();
    auto predecessorCtrl = qubitVariable.getDefiningOp<CtrlOp>();

    if (!predecessorCtrl) {
      return mlir::failure();
    }

    if (llvm::find(predecessorCtrl.getControlsOut(), qubitVariable) ==
        predecessorCtrl.getControlsOut().end()) {
      // The measured qubit is a target, not a control of the gate.
      return mlir::failure();
    }

    swapGateWithMeasurement(predecessorCtrl, op, rewriter);

    return mlir::success();
  }
};

/// Pass raises Measurements above controlled and uncontrolled gates.
struct MeasurementLifting final
    : impl::MeasurementLiftingBase<MeasurementLifting> {
  using MeasurementLiftingBase::MeasurementLiftingBase;

protected:
  void runOnOperation() override {
    auto op = getOperation();
    auto* ctx = &getContext();

    RewritePatternSet patterns(ctx);
    patterns.add<LiftMeasurementsAboveControlsPattern,
                 LiftMeasurementsAboveInvertingGatesPattern,
                 LiftMeasurementsAbovePhaseGatesPattern>(patterns.getContext());

    // Apply patterns in an iterative and greedy manner. Structured regions
    // keep one block; region DCE would only walk the IR.
    if (failed(applyPatternsGreedily(op, std::move(patterns),
                                     mqt::localRewriteConfig()))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::qco
