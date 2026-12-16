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
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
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
    // Structured regions keep one block; region DCE would only walk the IR.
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

/// Can the CXs around this rotation cancel if it disappears?
static bool exposesPair(Operation* rotation) {
  using namespace qco;
  auto input = rotation->getOperand(0);
  auto before = input.getDefiningOp<CtrlOp>();
  auto after = dyn_cast<CtrlOp>(*rotation->user_begin());
  if (!isCX(before) || !isCX(after)) {
    return false;
  }
  // An RX on the target or RZ on the control commutes with CX.
  const bool onControl = input == before.getOutputControl(0);
  const size_t other = onControl ? 1 : 0;
  auto wire = before.getOutputQubit(other);
  auto* gate = *wire.user_begin();
  if (onControl ? isa<RXOp>(gate) : isa<RZOp>(gate)) {
    wire = gate->getResult(0);
  }
  return wire == after.getInputQubit(other);
}

/// Pull a rotation's signed Pauli generator back along the affected wires.
static LogicalResult pullRotation(Operation* rotation, Value wire,
                                  PatternRewriter& rewriter) {
  using namespace qco;
  // Write the generator as i^phase X^x Z^z, with all X factors first.
  struct Pauli {
    bool x = false;
    bool z = false;
    bool operator==(const Pauli&) const = default;
  };
  const auto generator = [](Operation* op) {
    return Pauli{.x = !isa<RZOp, ZOp>(op), .z = !isa<RXOp, XOp>(op)};
  };
  struct Pending {
    Operation* op;
    Pauli first, second;
  };
  // Distinguish an isolated parity from one that branches at a CX or
  // overlaps another rotation about the same axis.
  bool spread = false;
  bool shared = false;
  bool interior = false;
  const auto profitable = [&](Operation* earlier, double sum) {
    // Inside a multi-wire phase network, merge repeated terms directly.
    if (interior) {
      return true;
    }
    // A zero sum removes both rotations. Otherwise only the later one
    // disappears. Leave isolated two-wire parities to network synthesis.
    if (std::abs(sum) <= PARAMETER_COMPARISON_TOLERANCE) {
      return exposesPair(rotation) || exposesPair(earlier);
    }
    return exposesPair(rotation) &&
           (!spread || (shared && exposesPair(earlier)));
  };
  unsigned phase = isa<RYOp>(rotation) ? 1U : 0U;
  SmallVector<Pending> pending;
  // Visit the latest producer first so both outputs of a CX are known.
  const auto push = [&](Value value, Pauli axis) {
    if (!axis.x && !axis.z) {
      return true;
    }
    auto* def = value.getDefiningOp();
    if (def == nullptr || def->getBlock() != rotation->getBlock()) {
      return false;
    }
    auto* pos = pending.end();
    while (pos != pending.begin() && !pos[-1].op->isBeforeInBlock(def)) {
      --pos;
    }
    if (pos == pending.end() || pos->op != def) {
      pos = pending.insert(pos, {def, {}, {}});
    }
    (value == def->getResult(0) ? pos->first : pos->second) = axis;
    return true;
  };

  // Bound work per rotation independently of circuit width and depth.
  const auto initial = generator(rotation);
  auto axis = initial;
  for (size_t step = 0; step < 128 && push(wire, axis); ++step) {
    auto [op, a, b] = pending.pop_back_val();
    if (auto ctrl = dyn_cast<CtrlOp>(op); isCX(ctrl)) {
      if (a.x || b.z) {
        spread = true;
        shared |= !pending.empty();
      }
      b.x = b.x != a.x;
      a.z = a.z != b.z;
      if (!push(op->getOperand(1), b)) {
        return failure();
      }
    } else if (isa<RXOp, RYOp, RZOp>(op)) {
      // A nonidentity factor must match the rotation axis to commute.
      if (a != generator(op)) {
        return failure();
      }
      if (pending.empty()) {
        const auto lhs = valueToDouble(op->getOperand(1));
        const auto rhs = valueToDouble(rotation->getOperand(1));
        // Y = iXZ. The high bit of the phase modulo four gives the sign.
        const auto sum =
            lhs && rhs
                ? addConstantAngles(*lhs, (phase & 2U) != 0 ? -*rhs : *rhs)
                : std::nullopt;
        if (!sum || !profitable(op, *sum)) {
          return failure();
        }
        rewriter.setInsertionPoint(op);
        auto parameter = constantFromScalar(rewriter, op->getLoc(), *sum);
        rewriter.modifyOpInPlace(op, [&] { op->setOperand(1, parameter); });
        rewriter.replaceOp(rotation, rotation->getOperand(0));
        return success();
      }
      shared |= a == initial;
      // This rotation lies on one of at least three active wires.
      interior |= pending.size() > 1;
    } else if (isa<HOp>(op)) {
      phase += a.x && a.z ? 2U : 0U;
      std::swap(a.x, a.z);
    } else if (isa<SOp, SdgOp>(op)) {
      if (a.x) {
        phase += isa<SOp>(op) ? 3U : 1U;
        a.z = !a.z;
      }
    } else if (isa<XOp, YOp, ZOp>(op)) {
      phase += a != generator(op) ? 2U : 0U;
    } else {
      return failure();
    }
    wire = op->getOperand(0);
    axis = a;
  }
  return failure();
}

template <typename Gate>
static LogicalResult mergeCommutingRotations(Gate rotation,
                                             PatternRewriter& rewriter) {
  using namespace qco;
  Value input = rotation.getQubitIn();
  if (!input.getDefiningOp<CtrlOp>() ||
      !isEntryPoint(rotation->getParentOp())) {
    return failure();
  }
  return pullRotation(rotation, input, rewriter);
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
      patterns.add(mergeCommutingRotations<qco::RXOp>);
      patterns.add(mergeCommutingRotations<qco::RYOp>);
      patterns.add(mergeCommutingRotations<qco::RZOp>);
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
    // Structured regions keep one block; region DCE would only walk the IR.
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
    bool changed = false;
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config, &changed))) {
      signalPassFailure();
    } else if (!changed) {
      markAllAnalysesPreserved();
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
