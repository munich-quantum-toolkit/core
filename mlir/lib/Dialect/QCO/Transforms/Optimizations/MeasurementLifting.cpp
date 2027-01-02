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
#include "mqt/Dialect/MQT/Utils/Parameters.h"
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

/// Each X or Y flips the reported bit. Local diagonal gates only
/// contribute a scalar on the measured branch.
static LogicalResult liftMeasurement(MeasureOp measure,
                                     PatternRewriter& rewriter) {
  Value wire = measure.getQubitIn();
  Operation* first = nullptr;
  bool inverted = false;
  bool erased = false;
  while (auto gate = wire.getDefiningOp<UnitaryOpInterface>()) {
    auto* op = gate.getOperation();
    if (isa<XOp, YOp>(op)) {
      inverted = !inverted;
    } else if (isDiagonalGate(op)) {
      if (gate.isSingleQubit()) {
        wire = gate.getInputForOutput(wire);
        rewriter.replaceOp(op, wire);
        erased = true;
        continue;
      }
    } else if (auto ctrl = dyn_cast<CtrlOp>(op);
               !ctrl || !llvm::is_contained(ctrl.getControlsOut(), wire)) {
      break;
    }
    wire = gate.getInputForOutput(wire);
    first = op;
  }

  if (first != nullptr) {
    // Only the two ends of the retained sequence change.
    auto last = measure.getQubitIn();
    rewriter.modifyOpInPlace(measure,
                             [&] { measure.getQubitInMutable().assign(wire); });
    rewriter.modifyOpInPlace(
        first, [&] { first->replaceUsesOfWith(wire, measure.getQubitOut()); });
    rewriter.replaceAllUsesExcept(measure.getQubitOut(), last, first);
    rewriter.moveOpBefore(measure, first);
  }
  if (inverted) {
    rewriter.setInsertionPointAfter(measure);
    auto loc = measure.getLoc();
    auto bit = measure.getResult();
    auto flip = arith::XOrIOp::create(
        rewriter, loc, bit, mqt::constantFromScalar(rewriter, loc, true));
    rewriter.replaceAllUsesExcept(bit, flip.getResult(), flip);
  }
  return success(first != nullptr || erased);
}

namespace {
struct MeasurementLifting final
    : impl::MeasurementLiftingBase<MeasurementLifting> {
  using MeasurementLiftingBase::MeasurementLiftingBase;

protected:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add(liftMeasurement);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     mqt::localRewriteConfig()))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::qco
