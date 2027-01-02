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
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstddef>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_REPLACECLASSICALCONTROLS
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

static Value measurementOutcome(Value qubit) {
  auto measure = qubit.getDefiningOp<MeasureOp>();
  return measure ? measure.getResult() : Value{};
}

/// A measured parity changes only the sign. Keep gate parameters
/// independent of measurement results, including for symbolic angles.
static SmallVector<Value> signedRotation(PatternRewriter& rewriter,
                                         Location loc, ValueRange inputs,
                                         Value parity, Value angle,
                                         bool phase) {
  const OpBuilder::InsertionGuard guard(rewriter);
  Value negative = arith::NegFOp::create(rewriter, loc, angle);
  // Odd parity gives a positive half phase or a negative RZ.
  if (!phase) {
    std::swap(angle, negative);
  }
  auto branch = IfOp::create(rewriter, loc, parity, inputs);
  for (auto [region, a] :
       llvm::zip_equal(branch->getRegions(), std::array{angle, negative})) {
    auto* block =
        rewriter.createBlock(&region, {}, inputs.getTypes(),
                             SmallVector<Location>(inputs.size(), loc));
    ValueRange wires = block->getArguments();
    auto rotate = [&](Value qubit) -> Value {
      return RZOp::create(rewriter, loc, qubit, a).getResult();
    };
    if (phase) {
      auto* gate =
          mqt::createControlledPhase<CtrlOp, POp>(rewriter, loc, wires, a);
      YieldOp::create(rewriter, loc, gate->getResults());
    } else if (wires.size() == 1) {
      YieldOp::create(rewriter, loc, rotate(wires.front()));
    } else {
      auto gate = CtrlOp::create(rewriter, loc, wires.drop_back(), wires.back(),
                                 rotate);
      YieldOp::create(rewriter, loc, gate.getOutputQubits());
    }
  }
  return branch.getLinearResults();
}

static LogicalResult replaceControls(MeasureOp measure,
                                     PatternRewriter& rewriter) {
  auto op = dyn_cast<CtrlOp>(*measure.getQubitOut().user_begin());
  if (!op) {
    return failure();
  }
  rewriter.setInsertionPoint(op);
  const auto loc = op.getLoc();
  auto targets = op.getTargetsIn();
  auto gate = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
  // A body may act on only a subset of its arguments.
  Operation* sole = gate && gate.getNumQubits() == targets.size()
                        ? gate.getOperation()
                        : nullptr;
  const bool rotation = isa_and_present<RZOp, RZZOp>(sole);
  const bool diagonal = rotation || isDiagonalSingleQubitGate(sole);

  // Measured controls must all be set. A measured phase target is
  // another control, whereas a measured Z factor contributes its parity.
  Value enabled, parity;
  SmallVector<Value> inputs, outputs;
  for (auto [index, in, out] :
       llvm::enumerate(op.getInputQubits(), op.getOutputQubits())) {
    const bool target = index >= op.getNumControls();
    Value outcome = measurementOutcome(in);
    if (!outcome || (target && !diagonal)) {
      inputs.push_back(in);
      outputs.push_back(out);
      continue;
    }
    rewriter.replaceAllUsesWith(out, in);
    if (target && rotation) {
      parity = parity ? arith::XOrIOp::create(rewriter, loc, parity, outcome)
                            .getResult()
                      : outcome;
    } else {
      enabled = enabled ? arith::AndIOp::create(rewriter, loc, enabled, outcome)
                              .getResult()
                        : outcome;
    }
  }
  if (!enabled && !parity) {
    return failure();
  }
  // A diagonal gate on entirely measured wires gives only a branch phase.
  if (inputs.empty() && diagonal) {
    rewriter.eraseOp(op);
    return success();
  }
  const bool phase = parity && llvm::all_of(targets, measurementOutcome);
  Value angle;
  if (parity) {
    mqt::hoistSupportingOpsBefore(*op.getBody(), sole, op, rewriter);
    rewriter.setInsertionPoint(op);
    angle = gate.getParameter(0);
    if (phase) {
      angle = arith::MulFOp::create(
          rewriter, loc, angle, mqt::constantFromScalar(rewriter, loc, 0.5));
    }
  }
  const auto apply = [&](ValueRange wires) -> SmallVector<Value> {
    if (parity) {
      return signedRotation(rewriter, loc, wires, parity, angle, phase);
    }
    // For a phase with measured target, any coherent control can be the target.
    const size_t n = wires.size() - targets.size();
    if (n == 0) {
      return mqt::inlineBodyReturningYields(*op.getBody(), wires, rewriter);
    }
    auto ctrl =
        CtrlOp::create(rewriter, loc, wires.take_front(n), wires.drop_front(n));
    rewriter.inlineRegionBefore(op.getRegion(), ctrl.getRegion(),
                                ctrl.getRegion().begin());
    return ctrl.getOutputQubits();
  };
  if (enabled) {
    auto branch = IfOp::create(rewriter, loc, enabled, inputs, apply);
    rewriter.replaceAllUsesWith(outputs, branch.getLinearResults());
  } else {
    rewriter.replaceAllUsesWith(outputs, apply(inputs));
  }
  rewriter.eraseOp(op);
  return success();
}

namespace {
struct ReplaceClassicalControls final
    : impl::ReplaceClassicalControlsBase<ReplaceClassicalControls> {
  using ReplaceClassicalControlsBase::ReplaceClassicalControlsBase;

protected:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add(replaceControls);

    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     mqt::localRewriteConfig()))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::qco
