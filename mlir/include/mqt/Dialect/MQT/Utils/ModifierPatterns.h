/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/GatePowering.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <optional>

// These rewrite patterns serve both the QC and the QCO dialect. Their `Ops`
// parameter names the dialect's modifiers, unitary interface, and gates, and
// adapts the accessors and builders that differ between the dialects. QC
// operations have no results, so replacing a QC operation erases it.

namespace mlir::mqt {

/// Rebuild a modifier with new targets, retaining its controls or exponent.
template <typename Ops, typename ModifierOp>
ModifierOp rebuildModifier(ModifierOp op, ValueRange targets,
                           function_ref<SmallVector<Value>(ValueRange)> body,
                           PatternRewriter& rewriter) {
  if constexpr (std::same_as<ModifierOp, typename Ops::CtrlOp>) {
    return Ops::createCtrl(rewriter, op.getLoc(),
                           Ops::getQubits(op).take_front(op.getNumControls()),
                           targets, body);
  } else if constexpr (std::same_as<ModifierOp, typename Ops::PowOp>) {
    return Ops::createPow(rewriter, op.getLoc(), targets, op.getExponent(),
                          body);
  } else {
    return Ops::createInv(rewriter, op.getLoc(), targets, body);
  }
}

/// Move a sole control outside an inverse or power, preserving wire order.
template <typename Ops, typename ModifierOp>
struct MoveCtrlOutside final : OpRewritePattern<ModifierOp> {
  using OpRewritePattern<ModifierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ModifierOp op,
                                PatternRewriter& rewriter) const override {
    auto inner =
        getSoleBodyUnitary<typename Ops::UnitaryOpInterface>(*op.getBody());
    if (!inner) {
      return failure();
    }
    auto ctrl = dyn_cast<typename Ops::CtrlOp>(inner.getOperation());
    if (!ctrl) {
      return failure();
    }
    // A QCO replacement must provide every output of the outer modifier.
    if (op->getNumResults() != 0 && ctrl.getNumQubits() != op.getNumQubits()) {
      return failure();
    }

    auto qubits = Ops::getQubits(op);
    auto inputs = llvm::map_to_vector(Ops::getQubits(ctrl), [&](Value arg) {
      return getValueFromBlockArgument(arg, qubits);
    });
    const auto count = ctrl.getNumControls();
    hoistSupportingOpsBefore(*op.getBody(), ctrl, op, rewriter);
    auto replacement = Ops::createCtrl(
        rewriter, op.getLoc(), ValueRange(inputs).take_front(count),
        ValueRange(inputs).drop_front(count),
        [&](ValueRange targets) -> SmallVector<Value> {
          return rebuildModifier<Ops>(
                     op, targets,
                     [&](ValueRange args) {
                       return inlineBodyReturningYields(*ctrl.getBody(), args,
                                                        rewriter);
                     },
                     rewriter)
              ->getResults();
        });
    Ops::replacePermutedGate(op, replacement, rewriter);
    return success();
  }
};

/// Inline uncontrolled bodies and reduce controls around a single gate.
template <typename Ops>
struct ReduceCtrl final : OpRewritePattern<typename Ops::CtrlOp> {
  using CtrlOp = typename Ops::CtrlOp;
  using OpRewritePattern<CtrlOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CtrlOp op,
                                PatternRewriter& rewriter) const override {
    auto controls = Ops::getQubits(op).take_front(op.getNumControls());
    auto targets = Ops::getQubits(op).drop_front(op.getNumControls());
    if (controls.empty()) {
      inlineModifierBody(op, *op.getBody(), targets, rewriter);
      return success();
    }

    auto inner =
        getSoleBodyUnitary<typename Ops::UnitaryOpInterface>(*op.getBody());
    if (!inner) {
      return failure();
    }
    // A QCO replacement must provide every output of the outer modifier.
    const bool hasResults = op->getNumResults() != 0;
    if (hasResults && inner.getNumQubits() != targets.size()) {
      return failure();
    }
    auto* innerOp = inner.getOperation();
    if (auto nested = dyn_cast<CtrlOp>(innerOp)) {
      // Resolve the inner block arguments to outer targets. Preserve target
      // order so the merged control can reuse the inner body.
      SmallVector<Value> qubits(controls);
      for (auto qubit : Ops::getQubits(nested)) {
        qubits.push_back(getValueFromBlockArgument(qubit, targets));
      }
      const auto count = controls.size() + nested.getNumControls();
      hoistSupportingOpsBefore(*op.getBody(), nested, op, rewriter);
      auto merged = Ops::createCtrl(
          rewriter, op.getLoc(), ValueRange(qubits).take_front(count),
          ValueRange(qubits).drop_front(count), [&](ValueRange args) {
            return inlineBodyReturningYields(*nested.getBody(), args, rewriter);
          });
      Ops::replacePermutedGate(op, merged, rewriter);
      return success();
    }
    // Control does not change an identity gate or barrier.
    if (isa<typename Ops::IdOp, typename Ops::BarrierOp>(innerOp)) {
      inlineModifierBody(op, *op.getBody(), targets, rewriter,
                         hasResults ? ValueRange(controls) : ValueRange{});
      return success();
    }

    auto phase = dyn_cast<typename Ops::GPhaseOp>(innerOp);
    if (!phase) {
      return failure();
    }
    hoistSupportingOpsBefore(*op.getBody(), phase, op, rewriter);
    rewriter.replaceOp(op,
                       createControlledPhase<CtrlOp, typename Ops::POp>(
                           rewriter, op.getLoc(), controls, phase.getTheta()));
    return success();
  }
};

/// Drop untouched targets. For a single QCO gate, put the remaining targets
/// in gate order so that exporters can consume the whole modifier chain.
template <typename Ops, typename ModifierOp>
struct NormalizeModifierTargets final : OpRewritePattern<ModifierOp> {
  using OpRewritePattern<ModifierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ModifierOp op,
                                PatternRewriter& rewriter) const override {
    auto& body = *op.getBody();
    auto yields = body.getTerminator()->getOperands();
    using UnitaryOpInterface = typename Ops::UnitaryOpInterface;
    auto gate = yields.size() > 1 ? getSoleBodyUnitary<UnitaryOpInterface>(body)
                                  : UnitaryOpInterface{};
    SmallVector<size_t> used;
    if (gate) {
      auto qubits = Ops::getQubits(gate);
      if (llvm::equal(qubits, body.getArguments())) {
        return failure();
      }
      // A sole QCO gate consumes its active block arguments in gate order.
      for (auto qubit : qubits) {
        used.push_back(cast<BlockArgument>(qubit).getArgNumber());
      }
    } else {
      for (auto [index, arg] : llvm::enumerate(body.getArguments())) {
        if (yields.empty() ? !arg.use_empty() : yields[index] != arg) {
          used.push_back(index);
        }
      }
      if (used.size() == op.getNumTargets()) {
        return failure();
      }
    }

    auto inputs = Ops::getQubits(op);
    const auto numControls = op.getNumControls();
    auto targets = inputs.drop_front(numControls);
    const auto ordered =
        llvm::map_to_vector(used, [&](size_t i) { return targets[i]; });
    auto replacement = rebuildModifier<Ops>(
        op, ordered,
        [&](ValueRange args) -> SmallVector<Value> {
          SmallVector<Value> replacements(targets);
          for (auto [index, arg] : llvm::zip_equal(used, args)) {
            replacements[index] = arg;
          }
          auto values = inlineBodyReturningYields(body, replacements, rewriter);
          if (values.empty()) {
            return {};
          }
          return llvm::map_to_vector(used, [&](size_t i) { return values[i]; });
        },
        rewriter);

    if (op->getNumResults() == 0) {
      rewriter.eraseOp(op);
      return success();
    }
    auto outputs = replacement->getResults();
    SmallVector<Value> results(outputs.take_front(numControls));
    llvm::append_range(results, targets);
    for (auto [index, output] :
         llvm::zip_equal(used, outputs.drop_front(numControls))) {
      results[numControls + index] = output;
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

/// Erase a zero power or inline a unit power of any body. For a single
/// named gate, use its exact period when known and apply these folds.
///
/// - Fixed one-qubit gates: any constant or runtime exponent, using their exact
///   period and rotation axis
/// - Rotation and phase gates: scale a constant angle when the exponent is
///   integral or the gate's eigenphases lie in (−π, π)
/// - U gates: positive integral exponents
/// - iSWAP: `xx_plus_yy(−r·π, 0)`
/// - Identity and barrier: unchanged
template <typename Ops>
struct FoldPowIntoGate final : OpRewritePattern<typename Ops::PowOp> {
  using PowOp = typename Ops::PowOp;
  using UnitaryOpInterface = typename Ops::UnitaryOpInterface;
  using GPhaseOp = typename Ops::GPhaseOp;
  using BarrierOp = typename Ops::BarrierOp;
#define MQT_PROGRAM_GATE(TARGETS, PARAMS, OP, ...) using OP = typename Ops::OP;
#include "mqt/Conversion/GateTable.def"

  using OpRewritePattern<PowOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(PowOp op,
                                PatternRewriter& rewriter) const override {
    auto exponent = op.getExponentValue();
    UnitaryOpInterface gate;
    unsigned period = 0;
    if (exponent != 0. && exponent != 1.) {
      gate = getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
      if (!gate) {
        return failure();
      }
      // A call can have the same base symbol as a built-in gate.
      period = getFixedGatePowerPeriod(gate->getName().stripDialect());
      if (exponent) {
        exponent = reduceGateExponent(*exponent, period);
      }
    }
    if (exponent == 0.) {
      rewriter.replaceOp(op, qubits(op).take_front(op->getNumResults()));
      return success();
    }
    if (exponent == 1.) {
      inlineModifierBody(op, *op.getBody(), qubits(op), rewriter);
      return success();
    }
    auto* inner = gate.getOperation();
    if (isa<XOp, YOp, ZOp, HOp, SOp, SdgOp, TOp, TdgOp, SXOp, SXdgOp>(inner)) {
      return foldFixedGate(op, inner, exponent, period, rewriter);
    }
    if (isa<IdOp, BarrierOp>(inner)) {
      inlineModifierBody(op, *op.getBody(), qubits(op), rewriter);
      return success();
    }
    if (!exponent) {
      return failure();
    }
    const double r = *exponent;

    // pow(r) { iswap } → xx_plus_yy(−r·π, 0): β = 0 aligns the axis with XX.
    if (isa<iSWAPOp>(inner)) {
      auto first = getValueFromBlockArgument(inner->getOperand(0), qubits(op));
      auto second = getValueFromBlockArgument(inner->getOperand(1), qubits(op));
      return replace(op,
                     XXPlusYYOp::create(rewriter, op.getLoc(), first, second,
                                        -r * std::numbers::pi, 0.),
                     rewriter);
    }

    // pow(n) { u(θ, φ, λ) } → gphase(δ); u(θ', φ', λ')
    if (isa<UOp>(inner)) {
      const auto theta = valueToDouble(gate.getParameter(0));
      const auto phi = valueToDouble(gate.getParameter(1));
      const auto lambda = valueToDouble(gate.getParameter(2));
      if (!theta || !phi || !lambda) {
        return failure();
      }
      const auto power = powerUParameters(*theta, *phi, *lambda, r);
      if (!power) {
        return failure();
      }
      if (std::abs(normalizeAngle(power->phase)) >
          PARAMETER_COMPARISON_TOLERANCE) {
        GPhaseOp::create(rewriter, op.getLoc(), power->phase);
      }
      return inlineWithParameters(
          op, gate, {power->theta, power->phi, power->lambda}, rewriter);
    }

    // pow(r) { g(θ, …) } → g(r·θ, …)
    if (!isa<GPhaseOp, RXOp, RYOp, RZOp, POp, ROp, RXXOp, RYYOp, RZXOp, RZZOp,
             XXPlusYYOp, XXMinusYYOp>(inner)) {
      return failure();
    }
    auto parameter = valueToDouble(gate.getParameter(0));
    if (!parameter) {
      return failure();
    }
    // A fractional power takes the principal branch of each eigenphase: θ for
    // phase gates (period 2π) and ±θ/2 for rotations (period 4π). Scaling the
    // reduced angle matches it, except for the eigenvalue −1 at period/2.
    if (!isIntegerExponent(r)) {
      const double period = isa<GPhaseOp, POp>(inner) ? 2. * std::numbers::pi
                                                      : 4. * std::numbers::pi;
      parameter = reduceAngle(*parameter, period);
      if (*parameter == period / 2.) {
        return failure();
      }
    }
    const auto scaled = scaleConstantAngle(*parameter, r);
    if (!scaled ||
        (isa<GPhaseOp>(inner) && !isValidGlobalPhaseAngle(*scaled))) {
      return failure();
    }
    return inlineWithParameters(op, gate, *scaled, rewriter);
  }

private:
  /// Return the qubit operands of @p op; the exponent precedes them.
  static OperandRange qubits(PowOp op) {
    return op->getOperands().drop_front();
  }

  /// Each yield is an idle qubit or a result of the sole body gate.
  static LogicalResult replace(PowOp op, Operation* replacement,
                               PatternRewriter& rewriter) {
    auto outputs = llvm::map_to_vector(
        op.getBody()->getTerminator()->getOperands(),
        [&](Value yielded) -> Value {
          if (auto result = dyn_cast<OpResult>(yielded)) {
            return replacement->getResult(result.getResultNumber());
          }
          return getValueFromBlockArgument(yielded, qubits(op));
        });
    rewriter.replaceOp(op, outputs);
    return success();
  }

  /// Replace the leading parameters of @p gate and inline it.
  static LogicalResult inlineWithParameters(PowOp op, UnitaryOpInterface gate,
                                            ArrayRef<double> values,
                                            PatternRewriter& rewriter) {
    const auto parameters = llvm::map_to_vector(values, [&](double value) {
      return constantFromScalar(rewriter, op.getLoc(), value);
    });
    const auto first = gate.getParameters().getBeginOperandIndex();
    rewriter.modifyOpInPlace(
        gate, [&] { gate->setOperands(first, parameters.size(), parameters); });
    inlineModifierBody(op, *op.getBody(), qubits(op), rewriter);
    return success();
  }

  /// Fold a power of a fixed one-qubit gate with an exact @p period.
  static LogicalResult foldFixedGate(PowOp op, Operation* gate,
                                     std::optional<double> exponent,
                                     unsigned period,
                                     PatternRewriter& rewriter) {
    const auto loc = op.getLoc();
    Value qubit = getValueFromBlockArgument(gate->getOperand(0), qubits(op));
    const auto done = [&](Operation* replacement) {
      return replace(op, replacement, rewriter);
    };
    const double sign = isa<SdgOp, TdgOp, SXdgOp>(gate) ? -1. : 1.;
    const double scale =
        sign * 2. * std::numbers::pi / static_cast<double>(period);

    Value angle;
    if (exponent) {
      const double r = *exponent;
      if (isa<XOp>(gate) &&
          std::abs(std::abs(r) - 0.5) < PARAMETER_COMPARISON_TOLERANCE) {
        return done(r > 0. ? SXOp::create(rewriter, loc, qubit).getOperation()
                           : SXdgOp::create(rewriter, loc, qubit));
      }
      if (isa<SXOp, SXdgOp>(gate) &&
          std::abs(std::abs(r) - 2.) < PARAMETER_COMPARISON_TOLERANCE) {
        return done(XOp::create(rewriter, loc, qubit));
      }
      if (isa<ZOp, SOp, SdgOp, TOp, TdgOp>(gate)) {
        return foldPhaseGate(op, qubit, r * scale, rewriter);
      }
      angle = constantFromScalar(rewriter, loc, r * scale);
    } else {
      auto reduced = arith::RemFOp::create(
          rewriter, loc, op.getExponent(),
          constantFromScalar(rewriter, loc, static_cast<double>(period)));
      angle = rewriter.createOrFold<arith::MulFOp>(
          loc, reduced, constantFromScalar(rewriter, loc, scale));
    }

    if (isa<ZOp, SOp, SdgOp, TOp, TdgOp>(gate)) {
      return done(POp::create(rewriter, loc, qubit, angle));
    }
    // X, Y, H, SX, and SXdg have eigenvalues 1 and exp(i·scale).
    GPhaseOp::create(rewriter, loc,
                     rewriter.createOrFold<arith::MulFOp>(
                         loc, angle, constantFromScalar(rewriter, loc, 0.5)));
    if (isa<YOp>(gate)) {
      return done(RYOp::create(rewriter, loc, qubit, angle));
    }
    if (!isa<HOp>(gate)) {
      return done(RXOp::create(rewriter, loc, qubit, angle));
    }
    // H rotates about (X + Z)/√2, which RY(π/4) maps onto Z.
    const auto thread = [&](Operation* created) {
      qubit = created->getNumResults() == 0 ? qubit : created->getResult(0);
    };
    thread(RYOp::create(rewriter, loc, qubit, -std::numbers::pi / 4.));
    thread(RZOp::create(rewriter, loc, qubit, angle));
    return done(RYOp::create(rewriter, loc, qubit, std::numbers::pi / 4.));
  }

  /// Replace a power of a diagonal phase gate by a named gate or a P gate.
  static LogicalResult foldPhaseGate(PowOp op, Value qubit, double angle,
                                     PatternRewriter& rewriter) {
    const auto loc = op.getLoc();
    const auto done = [&](Operation* replacement) {
      return replace(op, replacement, rewriter);
    };
    const auto phaseGate = classifyPhaseGate(angle);
    if (!phaseGate) {
      return done(POp::create(rewriter, loc, qubit, angle));
    }
    switch (*phaseGate) {
    case PhaseGate::Identity:
      rewriter.replaceOp(op, qubits(op).take_front(op->getNumResults()));
      return success();
    case PhaseGate::Z:
      return done(ZOp::create(rewriter, loc, qubit));
    case PhaseGate::S:
      return done(SOp::create(rewriter, loc, qubit));
    case PhaseGate::Sdg:
      return done(SdgOp::create(rewriter, loc, qubit));
    case PhaseGate::T:
      return done(TOp::create(rewriter, loc, qubit));
    case PhaseGate::Tdg:
      return done(TdgOp::create(rewriter, loc, qubit));
    }
    llvm_unreachable("unknown phase gate");
  }
};

/// Rewrite `pow(−n) { U }` with a positive integer n to `pow(n) { inv { U } }`.
template <typename Ops>
struct NegPowToInvPow final : OpRewritePattern<typename Ops::PowOp> {
  using PowOp = typename Ops::PowOp;
  using OpRewritePattern<PowOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(PowOp op,
                                PatternRewriter& rewriter) const override {
    const auto exponent = op.getExponentValue();
    // U^{-r} = (U^{-1})^r only when r is an integer: for fractional r,
    // eigenvalue -1 yields (-1)^{-r} ≠ (-1)^r (conjugated phase factors).
    if (!exponent || *exponent >= 0.0 || !isIntegerExponent(-*exponent)) {
      return failure();
    }
    auto newPow = Ops::createPow(
        rewriter, op.getLoc(), Ops::getQubits(op), -*exponent,
        [&](ValueRange powArgs) -> SmallVector<Value> {
          return Ops::createInv(rewriter, op.getLoc(), powArgs,
                                [&](ValueRange invArgs) {
                                  return inlineBodyReturningYields(
                                      *op.getBody(), invArgs, rewriter);
                                })
              ->getResults();
        });
    rewriter.replaceOp(op, newPow);
    return success();
  }
};

/// Rewrite `pow(a) { pow(b) { U } }` with an integer a to `pow(a·b) { U }`.
template <typename Ops>
struct MergeNestedPow final : OpRewritePattern<typename Ops::PowOp> {
  using PowOp = typename Ops::PowOp;
  using OpRewritePattern<PowOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(PowOp op,
                                PatternRewriter& rewriter) const override {
    const auto outerExponent = op.getExponentValue();
    // Principal matrix powers do not generally satisfy (U^b)^a = U^(a*b)
    // across branch cuts. The rewrite is valid for integral outer powers,
    // where any branch phase is raised to an integer and cancels.
    if (!outerExponent || !isIntegerExponent(*outerExponent)) {
      return failure();
    }
    auto inner =
        getSoleBodyUnitary<typename Ops::UnitaryOpInterface>(*op.getBody());
    if (!inner) {
      return failure();
    }
    auto innerPow = dyn_cast<PowOp>(inner.getOperation());
    if (!innerPow) {
      return failure();
    }
    const auto innerExponent = innerPow.getExponentValue();
    if (!innerExponent) {
      return failure();
    }
    const auto mergedExponent =
        scaleConstantAngle(*innerExponent, *outerExponent);
    if (!mergedExponent) {
      return failure();
    }
    auto exponent = constantFromScalar(rewriter, op.getLoc(), *mergedExponent);
    rewriter.modifyOpInPlace(
        innerPow, [&] { innerPow.getExponentMutable().set(exponent); });
    inlineModifierBody(op, *op.getBody(), Ops::getQubits(op), rewriter);
    return success();
  }
};

/// Rewrite `inv { pow(p) { U } }` to `pow(−p) { U }`, since (U^p)† = U^{−p}.
///
/// `NegPowToInvPow` can then rewrite `pow(−p) { U }` to `pow(p) { inv { U } }`
/// when p is an integer.
template <typename Ops>
struct InvPowToNegPow final : OpRewritePattern<typename Ops::InvOp> {
  using InvOp = typename Ops::InvOp;
  using PowOp = typename Ops::PowOp;
  using OpRewritePattern<InvOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(InvOp op,
                                PatternRewriter& rewriter) const override {
    auto inner =
        getSoleBodyUnitary<typename Ops::UnitaryOpInterface>(*op.getBody());
    if (!inner) {
      return failure();
    }
    auto innerPow = dyn_cast<PowOp>(inner.getOperation());
    if (!innerPow) {
      return failure();
    }

    // The exponent may be computed inside the inverse.
    rewriter.setInsertionPoint(innerPow);
    Value negExponent = rewriter.createOrFold<arith::NegFOp>(
        op.getLoc(), innerPow.getExponent());
    rewriter.modifyOpInPlace(
        innerPow, [&] { innerPow.getExponentMutable().set(negExponent); });
    inlineModifierBody(op, *op.getBody(), Ops::getQubits(op), rewriter);
    return success();
  }
};

/// Remove inverse modifiers around self-adjoint gates, since U† = U.
template <typename Ops>
struct InlineSelfAdjoint final : OpRewritePattern<typename Ops::InvOp> {
  using InvOp = typename Ops::InvOp;
  using OpRewritePattern<InvOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(InvOp op,
                                PatternRewriter& rewriter) const override {
    auto inner =
        getSoleBodyUnitary<typename Ops::UnitaryOpInterface>(*op.getBody());
    if (!inner ||
        !isa<typename Ops::IdOp, typename Ops::HOp, typename Ops::XOp,
             typename Ops::YOp, typename Ops::ZOp, typename Ops::ECROp,
             typename Ops::RCCXOp, typename Ops::SWAPOp,
             typename Ops::BarrierOp>(inner.getOperation())) {
      return failure();
    }
    inlineModifierBody(op, *op.getBody(), Ops::getQubits(op), rewriter);
    return success();
  }
};

/// Replace an inverse modifier around a gate whose inverse is a known gate.
///
/// For example, inv(T) becomes Tdg and inv(dcx(a, b)) becomes dcx(b, a).
template <typename Ops>
struct ReplaceWithKnownGates final : OpRewritePattern<typename Ops::InvOp> {
  using InvOp = typename Ops::InvOp;
  using GPhaseOp = typename Ops::GPhaseOp;
#define MQT_PROGRAM_GATE(TARGETS, PARAMS, OP, ...) using OP = typename Ops::OP;
#include "mqt/Conversion/GateTable.def"

  using OpRewritePattern<InvOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(InvOp op,
                                PatternRewriter& rewriter) const override {
    auto inner =
        getSoleBodyUnitary<typename Ops::UnitaryOpInterface>(*op.getBody());
    if (!inner) {
      return failure();
    }
    auto* innerOp = inner.getOperation();

    // Replace the body gate in place with its inverse, operating on the same
    // (block-argument) operands; inlining the body afterwards substitutes those
    // block arguments with the modifier's qubits.
    const auto loc = innerOp->getLoc();
    rewriter.setInsertionPoint(innerOp);
    const auto neg = [&](Value value) -> Value {
      return rewriter.createOrFold<arith::NegFOp>(loc, value);
    };
    const auto replaced =
        TypeSwitch<Operation*, LogicalResult>(innerOp)
            .Case<GPhaseOp, POp, ROp, RXOp, RYOp, RZOp, RXXOp, RYYOp, RZXOp,
                  RZZOp, XXMinusYYOp, XXPlusYYOp>([&](auto g) {
              Value theta = neg(g.getTheta());
              rewriter.modifyOpInPlace(g,
                                       [&] { g.getThetaMutable().set(theta); });
              return success();
            })
            .Case([&](TOp g) { return replaceWith<TdgOp>(g, rewriter); })
            .Case([&](TdgOp g) { return replaceWith<TOp>(g, rewriter); })
            .Case([&](SOp g) { return replaceWith<SdgOp>(g, rewriter); })
            .Case([&](SdgOp g) { return replaceWith<SOp>(g, rewriter); })
            .Case([&](SXOp g) { return replaceWith<SXdgOp>(g, rewriter); })
            .Case([&](SXdgOp g) { return replaceWith<SXOp>(g, rewriter); })
            .Case([&](UOp g) {
              Value phi = neg(g.getLambda());
              Value lambda = neg(g.getPhi());
              Value theta = neg(g.getTheta());
              rewriter.replaceOpWithNewOp<UOp>(g, Ops::getTarget(g, 0), theta,
                                               phi, lambda);
              return success();
            })
            .Case([&](U2Op g) {
              Value theta = arith::ConstantOp::create(
                  rewriter, loc,
                  rewriter.getF64FloatAttr(-std::numbers::pi / 2.0));
              Value phi = neg(g.getLambda());
              Value lambda = neg(g.getPhi());
              rewriter.replaceOpWithNewOp<UOp>(g, Ops::getTarget(g, 0), theta,
                                               phi, lambda);
              return success();
            })
            .Case([&](DCXOp g) {
              auto reversed = DCXOp::create(rewriter, loc, Ops::getTarget(g, 1),
                                            Ops::getTarget(g, 0));
              Ops::replacePermutedGate(g, reversed, rewriter);
              return success();
            })
            .Case([&](iSWAPOp g) {
              rewriter.replaceOpWithNewOp<XXPlusYYOp>(g, Ops::getTarget(g, 0),
                                                      Ops::getTarget(g, 1),
                                                      std::numbers::pi, 0.);
              return success();
            })
            .Default(failure());
    if (failed(replaced)) {
      return failure();
    }

    inlineModifierBody(op, *op.getBody(), Ops::getQubits(op), rewriter);
    return success();
  }

private:
  /// Replace the one-qubit @p gate by @p Inverse on the same qubit.
  template <typename Inverse>
  static LogicalResult replaceWith(typename Ops::UnitaryOpInterface gate,
                                   PatternRewriter& rewriter) {
    rewriter.replaceOpWithNewOp<Inverse>(gate, Ops::getTarget(gate, 0));
    return success();
  }
};

/// Cancel nested inverse modifiers, i.e., `inv { inv { U } } → U`.
template <typename Ops>
struct CancelNestedInv final : OpRewritePattern<typename Ops::InvOp> {
  using InvOp = typename Ops::InvOp;
  using OpRewritePattern<InvOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(InvOp op,
                                PatternRewriter& rewriter) const override {
    auto inner =
        getSoleBodyUnitary<typename Ops::UnitaryOpInterface>(*op.getBody());
    if (!inner) {
      return failure();
    }
    auto innerInv = dyn_cast<InvOp>(inner.getOperation());
    if (!innerInv) {
      return failure();
    }
    // Inline each region separately so both yield mappings are preserved.
    inlineModifierBody(innerInv, *innerInv.getBody(), Ops::getQubits(innerInv),
                       rewriter);
    inlineModifierBody(op, *op.getBody(), Ops::getQubits(op), rewriter);
    return success();
  }
};

} // namespace mlir::mqt
