/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/STLExtras.h"

namespace mlir::qco {

#define GEN_PASS_DEF_REPLACECLASSICALCONTROLS
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

static Value measurementOutcome(Value qubit) {
  auto measure = qubit.getDefiningOp<MeasureOp>();
  return measure ? measure.getResult() : Value{};
}

/// Select a scalar based on @p condition and multiply @p theta by it.
static Value selectScaledAngle(PatternRewriter& rewriter, Location loc,
                               Value theta, Value condition,
                               const double trueScale,
                               const double falseScale) {
  Value trueValue = mqt::constantFromScalar(rewriter, loc, trueScale);
  Value falseValue = mqt::constantFromScalar(rewriter, loc, falseScale);
  Value scale =
      arith::SelectOp::create(rewriter, loc, condition, trueValue, falseValue);
  return arith::MulFOp::create(rewriter, loc, theta, scale);
}

/// Reduce a controlled RZ or RZZ that acts on a measured target.
static LogicalResult tryReplaceMeasuredZRotation(CtrlOp op,
                                                 UnitaryOpInterface gate,
                                                 PatternRewriter& rewriter) {
  auto targets = op.getTargetsIn();
  Value first = measurementOutcome(targets.front());
  Value second =
      targets.size() == 2 ? measurementOutcome(targets.back()) : Value{};
  if (!first && !second) {
    return failure();
  }

  auto controls = op.getControlsIn();
  const bool allTargetsMeasured = first && (targets.size() == 1 || second);
  if (allTargetsMeasured && llvm::all_of(controls, measurementOutcome)) {
    rewriter.replaceOp(op, op.getInputQubits());
    return success();
  }

  mqt::hoistSupportingOpsBefore(*op.getBody(), gate.getOperation(), op,
                                rewriter);
  rewriter.setInsertionPoint(op);
  auto loc = op.getLoc();
  Value theta = gate.getParameter(0);
  // Modifier yields continue the inputs positionally, even for reversed RZZ.
  SmallVector<Value> results(op.getInputQubits());
  if (allTargetsMeasured) {
    // Measured parity determines the phase on the remaining controls.
    Value parity = first;
    if (second) {
      parity = arith::XOrIOp::create(rewriter, loc, first, second);
    }
    Value angle = selectScaledAngle(rewriter, loc, theta, parity, 0.5, -0.5);
    auto* phase =
        mqt::createControlledPhase<CtrlOp, POp>(rewriter, loc, controls, angle);
    llvm::copy(phase->getResults(), results.begin());
  } else {
    // Fixing one RZZ target leaves a signed RZ on the other target.
    Value angle = selectScaledAngle(rewriter, loc, theta,
                                    first ? first : second, -1.0, 1.0);
    const auto rotate = [&](Value qubit) -> Value {
      return RZOp::create(rewriter, loc, qubit, angle).getResult();
    };
    auto& other = results[controls.size() + (first ? 1U : 0U)];
    if (controls.empty()) {
      other = rotate(other);
    } else {
      auto rz = CtrlOp::create(rewriter, loc, controls, other, rotate);
      llvm::copy(rz.getControlsOut(), results.begin());
      other = rz.getOutputTarget(0);
    }
  }
  rewriter.replaceOp(op, results);
  return success();
}

/// Exchange a measured phase target with an unmeasured control.
static void trySwapControlAndTargetOfPhaseGate(CtrlOp op,
                                               PatternRewriter& rewriter) {
  auto target = op.getTargetsIn().front();
  if (!measurementOutcome(target)) {
    return;
  }
  for (auto [controlIndex, control] : llvm::enumerate(op.getControlsIn())) {
    if (measurementOutcome(control)) {
      continue;
    }

    Value controlOut = op.getControlsOut()[controlIndex];
    Value targetOut = op.getTargetsOut()[0];

    rewriter.modifyOpInPlace(op, [&] {
      op.getTargetsInMutable()[0].set(control);
      op.getControlsInMutable()[controlIndex].set(target);
    });

    // This works because each qubit is only ever used once.
    auto controlUse = controlOut.getUses().begin();
    auto targetUse = targetOut.getUses().begin();
    controlUse->set(targetOut);
    targetUse->set(controlOut);

    break;
  }
}

namespace {
/// This pattern is responsible for replacing controls after measurements
/// with `if` constructs.
struct ReplaceBasisStateControlsWithIfPattern final
    : OpRewritePattern<MeasureOp> {

  explicit ReplaceBasisStateControlsWithIfPattern(MLIRContext* context)
      : OpRewritePattern(context) {}

  LogicalResult matchAndRewrite(MeasureOp measure,
                                PatternRewriter& rewriter) const override {
    auto ctrlOp = dyn_cast<CtrlOp>(*measure.getQubitOut().getUsers().begin());
    if (!ctrlOp) {
      return failure();
    }
    rewriter.setInsertionPointAfter(ctrlOp);

    // A single gate may leave other body arguments untouched.
    if (auto unitary =
            mqt::getSoleBodyUnitary<UnitaryOpInterface>(*ctrlOp.getBody());
        unitary && unitary.getNumQubits() == ctrlOp.getNumTargets()) {
      if (isa<RZOp, RZZOp>(unitary.getOperation())) {
        if (succeeded(tryReplaceMeasuredZRotation(ctrlOp, unitary, rewriter))) {
          return success();
        }
      } else if (isDiagonalSingleQubitGate(unitary.getOperation())) {
        trySwapControlAndTargetOfPhaseGate(ctrlOp, rewriter);
        rewriter.setInsertionPointAfter(ctrlOp);
      }
    }

    ValueRange controlsIn = ctrlOp.getControlsIn();
    ValueRange controlResults = ctrlOp.getControlsOut();

    SmallVector<Value> ifOperands;
    ifOperands.reserve(ctrlOp.getNumQubits());
    SmallVector<Value> oldOutputs;
    oldOutputs.reserve(ctrlOp->getNumResults());
    Value condition;
    for (auto [control, oldOutput] :
         llvm::zip_equal(controlsIn, controlResults)) {
      if (Value outcome = measurementOutcome(control)) {
        rewriter.replaceAllUsesWith(oldOutput, control);
        if (!condition) {
          condition = outcome;
        } else {
          condition = arith::AndIOp::create(rewriter, ctrlOp.getLoc(),
                                            condition, outcome);
        }
      } else {
        ifOperands.push_back(control);
        oldOutputs.push_back(oldOutput);
      }
    }

    if (!condition) {
      return failure();
    }

    const auto numRemaining = ifOperands.size();
    llvm::append_range(ifOperands, ctrlOp.getTargetsIn());
    llvm::append_range(oldOutputs, ctrlOp.getTargetsOut());

    auto ifOp = IfOp::create(
        rewriter, ctrlOp.getLoc(), condition, ifOperands,
        [&](ValueRange qubits) -> SmallVector<Value> {
          if (numRemaining == 0) {
            return mqt::inlineBodyReturningYields(*ctrlOp.getBody(), qubits,
                                                  rewriter);
          }
          auto newCtrl = CtrlOp::create(rewriter, ctrlOp.getLoc(),
                                        qubits.take_front(numRemaining),
                                        qubits.drop_front(numRemaining));
          rewriter.inlineRegionBefore(ctrlOp.getRegion(), newCtrl.getRegion(),
                                      newCtrl.getRegion().begin());
          return newCtrl.getOutputQubits();
        });

    rewriter.replaceAllUsesWith(oldOutputs, ifOp.getLinearResults());
    rewriter.eraseOp(ctrlOp);

    return success();
  }
};

/// Pass replaces controls with `IfOp` operations if the qubits'
/// control values are available classically.
struct ReplaceClassicalControls final
    : impl::ReplaceClassicalControlsBase<ReplaceClassicalControls> {
  using ReplaceClassicalControlsBase::ReplaceClassicalControlsBase;

protected:
  void runOnOperation() override {
    auto op = getOperation();
    auto* ctx = &getContext();

    // Define the set of patterns to use.
    RewritePatternSet patterns(ctx);
    patterns.add<ReplaceBasisStateControlsWithIfPattern>(patterns.getContext());

    // Apply patterns in an iterative and greedy manner. Structured regions
    // keep one block; region DCE would only walk the IR.
    if (failed(applyPatternsGreedily(
            op, std::move(patterns),
            GreedyRewriteConfig{}.setRegionSimplificationLevel(
                GreedySimplifyRegionLevel::Disabled)))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::qco
