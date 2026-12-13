/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Transforms/UnrollModifiers.h"
#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/DenseUnitary.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

namespace mlir::mqt {
#define GEN_PASS_DEF_SIMPLIFYQUANTUM
#define GEN_PASS_DEF_LOWERQUANTUMMODIFIERS
#include "mqt/Dialect/MQT/Transforms/Passes.h.inc"
// Programs contain QC or QCO, never both.
static StringRef getQuantumDialect(Operation* operation) {
  StringRef dialect;
  operation->walk([&](Operation* op) {
    auto name = op->getName().getDialectNamespace();
    if (name != "qc" && name != "qco") {
      return WalkResult::advance();
    }
    dialect = name;
    return WalkResult::interrupt();
  });
  return dialect;
}

namespace {
struct LowerQuantumModifiers final
    : impl::LowerQuantumModifiersBase<LowerQuantumModifiers> {
  using LowerQuantumModifiersBase::LowerQuantumModifiersBase;

protected:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    const auto dialect = getQuantumDialect(getOperation());
    if (dialect == "qc") {
      qc::CtrlOp::getLoweringPatterns(patterns, &getContext());
      qc::InvOp::getLoweringPatterns(patterns, &getContext());
      qc::PowOp::getLoweringPatterns(patterns, &getContext());
    } else if (dialect == "qco") {
      qco::CtrlOp::getLoweringPatterns(patterns, &getContext());
      qco::InvOp::getLoweringPatterns(patterns, &getContext());
      qco::PowOp::getLoweringPatterns(patterns, &getContext());
    }
    // Structural cleanup owns CFG simplification.
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
    }
  }
};

using SiteMap = DenseMap<Value, CompilerTarget::SiteId>;

template <typename Gate> struct MergeRotations final : OpRewritePattern<Gate> {
  MergeRotations(MLIRContext* context, const CompilerTarget* target,
                 const SiteMap* sites)
      : OpRewritePattern<Gate>(context), target_(target), sites_(sites) {}

  LogicalResult matchAndRewrite(Gate op,
                                PatternRewriter& rewriter) const override {
    const auto theta = valueToDouble(op.getTheta());
    if (!theta) {
      return failure();
    }
    if (sites_ == nullptr &&
        std::abs(*theta) <= PARAMETER_COMPARISON_TOLERANCE) {
      rewriter.replaceOp(op, op.getInputQubits());
      return success();
    }

    // Try every pair, but scan longer prefixes and suffixes only from the
    // ends. This keeps a run of rejected sums linear.
    auto last = successor(op);
    auto sum = extend(op, *theta, last);
    const bool backwards = !sum;
    if (backwards && target_ != nullptr) {
      last = predecessor(op);
      sum = extend(op, *theta, last);
    }
    while (sum) {
      const bool cancels = std::abs(*sum) <= PARAMETER_COMPARISON_TOLERANCE;
      if (!cancels && target_ != nullptr && !canEmit(op, *sum)) {
        if (!backwards && extend(op, *theta, predecessor(op))) {
          return failure();
        }
        auto next = backwards ? predecessor(last) : successor(last);
        // Respect the same axis and rounding boundaries from either end.
        if (!extend(last, *valueToDouble(last.getTheta()), next)) {
          return failure();
        }
        sum = extend(op, *sum, next);
        last = next;
        continue;
      }

      while (last != op) {
        auto next = backwards ? successor(last) : predecessor(last);
        rewriter.replaceOp(last, last.getInputQubits());
        last = next;
      }
      if (cancels) {
        rewriter.replaceOp(op, op.getInputQubits());
      } else {
        auto angle = constantFromScalar(rewriter, op.getLoc(), *sum);
        rewriter.modifyOpInPlace(op,
                                 [&] { op.getThetaMutable().assign(angle); });
      }
      return success();
    }
    return failure();
  }

private:
  const CompilerTarget* target_;
  const SiteMap* sites_;

  static constexpr bool SYMMETRIC = !std::is_same_v<Gate, qco::RZXOp> &&
                                    !std::is_same_v<Gate, qco::XXPlusYYOp>;

  static std::optional<double> extend(Gate op, double sum, Gate next) {
    if (!next) {
      return std::nullopt;
    }
    if constexpr (requires { op.getBeta(); }) {
      if (!qco::valuesMatchWithinTolerance(op.getBeta(), next.getBeta())) {
        return std::nullopt;
      }
    }
    const auto theta = valueToDouble(next.getTheta());
    return theta ? addConstantAngles(sum, *theta) : std::nullopt;
  }

  static Gate predecessor(Gate op) {
    auto prev = op.getInputQubit(0).template getDefiningOp<Gate>();
    return prev && successor(prev) == op ? prev : Gate{};
  }

  static Gate successor(Gate op) {
    auto next = dyn_cast<Gate>(*op.getOutputQubit(0).user_begin());
    if (!next || next->getBlock() != op->getBlock() ||
        *op.getOutputQubit(1).user_begin() != next ||
        (!SYMMETRIC && op.getOutputQubit(0) != next.getInputQubit(0))) {
      return {};
    }
    return next;
  }

  [[nodiscard]] bool canEmit(Gate op, double sum) const {
    if constexpr (requires { op.getBeta(); }) {
      // XX±YY with a runtime axis has no matrix for decomposition.
      if (!target_->synthesisEntanglers().empty() &&
          valueToDouble(op.getBeta())) {
        return true;
      }
    } else {
      if (!target_->synthesisEntanglers().empty()) {
        return true;
      }
      // Pauli rotations at multiples of π lower to local gates and phase.
      const auto phase = classifyPhaseGate(sum);
      if (phase == PhaseGate::Identity || phase == PhaseGate::Z) {
        return true;
      }
    }
    const auto parameterAt = [&](size_t i) {
      return i == 0 ? sum : valueToConstantDouble(op.getParameter(i));
    };
    const auto supported =
        [&](std::optional<ArrayRef<CompilerTarget::SiteId>> sites) {
          const auto match = target_->findOperation(Gate::getBaseSymbol(), 2,
                                                    Gate::getNumParams(),
                                                    parameterAt, sites, 0);
          return match.capability != nullptr;
        };
    if (sites_ == nullptr) {
      return supported(std::nullopt);
    }
    auto first = sites_->find(op.getInputQubit(0));
    auto second = sites_->find(op.getInputQubit(1));
    if (first == sites_->end() || second == sites_->end() ||
        first->second < 0 || second->second < 0) {
      return supported(std::nullopt);
    }
    const std::array pair{first->second, second->second};
    if (supported(pair)) {
      return true;
    }
    if constexpr (std::is_same_v<Gate, qco::RZXOp>) {
      return false;
    }
    // Swapping the wires of XX+YY negates beta.
    return supported(std::array{pair[1], pair[0]}) &&
           (SYMMETRIC || parameterAt(1) == 0.);
  }
};

} // namespace

void populateTwoQubitRotationPatterns(RewritePatternSet& patterns,
                                      const CompilerTarget* target,
                                      const SiteMap* sites) {
  patterns
      .add<MergeRotations<qco::RXXOp>, MergeRotations<qco::RYYOp>,
           MergeRotations<qco::RZXOp>, MergeRotations<qco::RZZOp>,
           MergeRotations<qco::XXPlusYYOp>, MergeRotations<qco::XXMinusYYOp>>(
          patterns.getContext(), target, sites);
}

/// Pull the Z generator of a rotation back through a short Clifford circuit.
///
/// A rotation can pass another RZ only if its generator commutes with that Z.
/// Leave all Clifford gates in place so their phases and wire order are exact.
static LogicalResult mergeCommutingZRotations(qco::RZOp rotation,
                                              PatternRewriter& rewriter) {
  // Only search when removing this rotation exposes two cancelling CX gates.
  auto before = rotation.getQubitIn().getDefiningOp<qco::CtrlOp>();
  if (!qco::isCX(before) ||
      before.getOutputTarget(0) != rotation.getQubitIn() ||
      !isEntryPoint(rotation->getParentOp()) ||
      !llvm::hasSingleElement(*rotation->getParentRegion())) {
    return failure();
  }
  auto after = dyn_cast<qco::CtrlOp>(*rotation->user_begin());
  if (!qco::isCX(after) ||
      after.getInputControl(0) != before.getOutputControl(0) ||
      after.getInputTarget(0) != rotation.getQubitOut()) {
    return failure();
  }
  const auto angle = valueToDouble(rotation.getTheta());
  if (!angle || !std::isfinite(*angle)) {
    return failure();
  }

  // Write the generator as (-1)^negative X^x Z^z, with all X factors first.
  // CX preserves that order. H reverses it on one wire when both bits are set.
  struct Pauli {
    bool x = false;
    bool z = false;
  };
  llvm::SmallDenseMap<Value, Pauli, 8> support;
  support.try_emplace(rotation.getQubitIn(), Pauli{.z = true});
  bool negative = false;
  const auto take = [&](Value qubit) {
    auto it = support.find(qubit);
    if (it == support.end()) {
      return Pauli{};
    }
    const auto pauli = it->second;
    support.erase(it);
    return pauli;
  };
  const auto put = [&](Value qubit, Pauli pauli) {
    if (pauli.x || pauli.z) {
      support.try_emplace(qubit, pauli);
    }
  };

  // Bound both the work per rotation and the number of wires in its support.
  constexpr size_t maxSteps = 128;
  Operation* op = rotation->getPrevNode();
  for (size_t step = 0; op != nullptr && step < maxSteps;
       ++step, op = op->getPrevNode()) {
    if (isa<arith::ConstantOp>(op)) {
      continue;
    }
    if (auto ctrl = dyn_cast<qco::CtrlOp>(op)) {
      if (!qco::isCX(ctrl)) {
        return failure();
      }
      auto control = take(ctrl.getOutputControl(0));
      auto target = take(ctrl.getOutputTarget(0));
      target.x = target.x != control.x;
      control.z = control.z != target.z;
      put(ctrl.getInputControl(0), control);
      put(ctrl.getInputTarget(0), target);
      continue;
    }
    if (!isa<qco::HOp, qco::XOp, qco::YOp, qco::ZOp, qco::RZOp>(op)) {
      return failure();
    }
    auto pauli = take(op->getResult(0));
    if (auto earlier = dyn_cast<qco::RZOp>(op)) {
      if (pauli.x) {
        return failure();
      }
      if (pauli.z && support.empty()) {
        const auto lhs = valueToDouble(earlier.getTheta());
        if (!lhs) {
          return failure();
        }
        const auto sum = addConstantAngles(*lhs, negative ? -*angle : *angle);
        if (!sum) {
          return failure();
        }
        rewriter.setInsertionPoint(earlier);
        auto parameter = constantFromScalar(rewriter, earlier.getLoc(), *sum);
        rewriter.modifyOpInPlace(earlier,
                                 [&] { earlier->setOperand(1, parameter); });
        rewriter.replaceOp(rotation, rotation.getQubitIn());
        return success();
      }
    } else if (isa<qco::HOp>(op)) {
      negative = negative != (pauli.x && pauli.z);
      std::swap(pauli.x, pauli.z);
    } else {
      const bool flip = isa<qco::XOp>(op)   ? pauli.z
                        : isa<qco::ZOp>(op) ? pauli.x
                                            : pauli.x != pauli.z;
      negative = negative != flip;
    }
    put(op->getOperand(0), pauli);
  }
  return failure();
}

namespace {

struct SimplifyQuantum final : impl::SimplifyQuantumBase<SimplifyQuantum> {
  using SimplifyQuantumBase::SimplifyQuantumBase;

protected:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    const auto dialect = getQuantumDialect(getOperation());
    const auto target = dialect == "qco" ? rotationTarget() : std::nullopt;
    if (dialect == "qc") {
      qc::UnitaryOp::getOptimizationPatterns(patterns, &getContext());
      qc::PowOp::getLoweringPatterns(patterns, &getContext());
      qc::CtrlOp::getLoweringPatterns(patterns, &getContext());
      qc::InvOp::getLoweringPatterns(patterns, &getContext());
    } else if (dialect == "qco") {
      qco::PowOp::getLoweringPatterns(patterns, &getContext());
      // Inlining can expose a phase alongside a rotation. Distribute integer
      // powers over disjoint operations while the resulting powers can fold.
      patterns.add(+[](qco::PowOp op, PatternRewriter& rewriter) {
        return unrollModifier(op, rewriter);
      });
      qco::CtrlOp::getOptimizationPatterns(patterns, &getContext());
      qco::InvOp::getLoweringPatterns(patterns, &getContext());
      qco::DCXOp::getOptimizationPatterns(patterns, &getContext());
      qco::ECROp::getOptimizationPatterns(patterns, &getContext());
      qco::GPhaseOp::getOptimizationPatterns(patterns, &getContext());
      qco::HOp::getOptimizationPatterns(patterns, &getContext());
      qco::POp::getOptimizationPatterns(patterns, &getContext());
      qco::RCCXOp::getOptimizationPatterns(patterns, &getContext());
      qco::ROp::getOptimizationPatterns(patterns, &getContext());
      populateTwoQubitRotationPatterns(patterns, target ? &*target : nullptr);
      qco::RXOp::getOptimizationPatterns(patterns, &getContext());
      qco::RYOp::getOptimizationPatterns(patterns, &getContext());
      qco::RZOp::getOptimizationPatterns(patterns, &getContext());
      patterns.add(mergeCommutingZRotations);
      qco::SOp::getOptimizationPatterns(patterns, &getContext());
      qco::SWAPOp::getOptimizationPatterns(patterns, &getContext());
      qco::SXOp::getOptimizationPatterns(patterns, &getContext());
      qco::SXdgOp::getOptimizationPatterns(patterns, &getContext());
      qco::SdgOp::getOptimizationPatterns(patterns, &getContext());
      qco::TOp::getOptimizationPatterns(patterns, &getContext());
      qco::TdgOp::getOptimizationPatterns(patterns, &getContext());
      qco::U2Op::getOptimizationPatterns(patterns, &getContext());
      qco::UOp::getOptimizationPatterns(patterns, &getContext());
      qco::XOp::getOptimizationPatterns(patterns, &getContext());
      qco::YOp::getOptimizationPatterns(patterns, &getContext());
      qco::ZOp::getOptimizationPatterns(patterns, &getContext());

      patterns.add(+[](qco::IdOp op, PatternRewriter& rewriter) {
        rewriter.replaceOp(op, op.getQubitIn());
        return success();
      });
      patterns.add(+[](qco::UnitaryOp op, PatternRewriter& rewriter) {
        if (!isExactIdentityMatrix(op.getMatrix())) {
          return failure();
        }
        rewriter.replaceOp(op, op.getQubitsIn());
        return success();
      });
    }
    // Structural cleanup owns CFG simplification.
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
    }
  }

private:
  std::optional<CompilerTarget> rotationTarget() {
    auto moduleOp = dyn_cast<ModuleOp>(getOperation());
    if (!moduleOp) {
      moduleOp = getOperation()->getParentOfType<ModuleOp>();
    }
    if (!moduleOp || !moduleOp->hasAttr(TargetEnvAttr::name)) {
      return std::nullopt;
    }
    std::optional<TargetEnvironmentAnalysis> enclosing;
    const auto& env = moduleOp == getOperation()
                          ? getAnalysis<TargetEnvironmentAnalysis>()
                          : enclosing.emplace(moduleOp);
    if (!env || env.environment().target().nativeOperationsKind() ==
                    CompilerTarget::NativeOperations::Kind::Unrestricted) {
      return std::nullopt;
    }
    return env.environment().target();
  }
};
} // namespace
} // namespace mlir::mqt
