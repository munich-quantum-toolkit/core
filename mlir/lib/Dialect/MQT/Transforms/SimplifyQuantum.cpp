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
#include "mqt/Support/Pauli.h"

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
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

namespace mlir::mqt {
GreedyRewriteConfig localRewriteConfig() {
  return GreedyRewriteConfig{}.setRegionSimplificationLevel(
      GreedySimplifyRegionLevel::Disabled);
}

std::unique_ptr<Pass> createStructuredCanonicalizer(bool cseBetweenIterations) {
  return createCanonicalizerPass(
      localRewriteConfig().setUseTopDownTraversal().enableCSEBetweenIterations(
          cseBetweenIterations));
}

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
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     localRewriteConfig()))) {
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

static bool isNegation(Value value, Value other) {
  if (auto neg = value.getDefiningOp<arith::NegFOp>()) {
    return neg.getOperand() == other;
  }
  if (auto mul = value.getDefiningOp<arith::MulFOp>()) {
    return (mul.getLhs() == other && valueToDouble(mul.getRhs()) == -1.) ||
           (mul.getRhs() == other && valueToDouble(mul.getLhs()) == -1.);
  }
  return false;
}

/// Pull a rotation's signed Pauli generator back along the affected wires.
static LogicalResult pullRotation(Operation* rotation,
                                  PatternRewriter& rewriter) {
  using namespace qco;
  auto angle = rotation->getOperands().back();
  const bool symbolic = !valueToDouble(angle);
  if (!symbolic && (!isa<RXOp, RYOp, RZOp>(rotation) ||
                    !rotation->getOperand(0).getDefiningOp<CtrlOp>())) {
    return failure();
  }
  if (symbolic && isa<BlockArgument>(angle) && angle.hasOneUse()) {
    return failure();
  }
  // Write the generator as i^phase X^x Z^z, with all X factors first.
  struct Pauli {
    bool x = false;
    bool z = false;
    bool operator==(const Pauli&) const = default;

    [[nodiscard]] bool anticommutes(Pauli other) const {
      return (x && other.z) != (z && other.x);
    }

    [[nodiscard]] unsigned phase() const { return x && z ? 1U : 0U; }
  };
  const auto generator = [](Operation* op, unsigned index = 0) -> Pauli {
    using enum PauliAxis;
    const auto axis = getPauliAxes(op)[index];
    return {.x = axis == X || axis == Y, .z = axis == Z || axis == Y};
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
    // Cancel local inverses before Clifford synthesis can change their
    // basis. Leave isolated two-wire parities to network synthesis.
    if (std::abs(sum) <= PARAMETER_COMPARISON_TOLERANCE) {
      return !spread || exposesPair(rotation) || exposesPair(earlier);
    }
    return exposesPair(rotation) &&
           (!spread || (shared && exposesPair(earlier)));
  };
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
  const auto second = generator(rotation, 1);
  unsigned phase = initial.phase() + second.phase();
  if (rotation->getNumResults() == 2 &&
      !push(rotation->getOperand(1), second)) {
    return failure();
  }
  auto wire = rotation->getOperand(0);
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
    } else if (symbolic && isSingleAngleRotation(op)) {
      const auto firstAxis = generator(op);
      const auto secondAxis = generator(op, 1);
      // Two local anticommutations cancel on a Pauli product.
      if (a.anticommutes(firstAxis) != b.anticommutes(secondAxis)) {
        return failure();
      }
      if (pending.empty() && a == firstAxis && b == secondAxis &&
          isa<POp>(op) == isa<POp>(rotation)) {
        auto earlier = op->getOperands().back();
        const bool reversed = ((phase - a.phase() - b.phase()) & 2U) != 0;
        if (reversed
                ? angle == earlier
                : isNegation(angle, earlier) || isNegation(earlier, angle)) {
          // P(t) = exp(i t/2) RZ(t). Equal P angles with opposite
          // generators cancel the rotations and retain the full phase.
          if (reversed && isa<POp>(rotation)) {
            GPhaseOp::create(rewriter, rotation->getLoc(), angle);
          }
          rewriter.replaceOp(rotation, rotation->getOperands().drop_back());
          rewriter.replaceOp(op, op->getOperands().drop_back());
          return success();
        }
      }
      if (op->getNumResults() == 2 && !push(op->getOperand(1), b)) {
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
  if (!isEntryPoint(rotation->getParentOp())) {
    return failure();
  }
  return pullRotation(rotation, rewriter);
}

// A change of basis can cross a branch when every active arm can absorb it.
static bool sinkInversePair(Value input, OpResult result, unsigned index,
                            const CompilerTarget* target,
                            PatternRewriter& rewriter) {
  using namespace qco;
  auto* before = input.getDefiningOp();
  auto* after = *result.user_begin();
  if (before == nullptr || before->getNumOperands() != 1 ||
      getFixedGateInverseType(before) != after->getName().getTypeID() ||
      !before->getDiscardableAttrs().empty() ||
      !after->getDiscardableAttrs().empty()) {
    return false;
  }
  const auto slot = result.getResultNumber();
  using enum CompilerTarget::GateKind;
  const bool canDuplicate =
      target == nullptr || target->supportsUnrestricted(U);
  SmallVector<Operation*, 2> rotations;
  SmallVector<Block*, 2> runs;
  for (auto& region : result.getOwner()->getRegions()) {
    auto& arm = region.front();
    auto arg = arm.getArgument(index);
    Value wire = arm.getTerminator()->getOperand(slot);
    if (wire == arg) {
      continue;
    }
    auto* gate = wire.getDefiningOp();
    // H exchanges X and Z without evaluating the angle or introducing a phase.
    if (isa<HOp>(before) && isa_and_present<RXOp, RZOp>(gate) &&
        gate->getOperand(0) == arg && gate->getDiscardableAttrs().empty() &&
        (canDuplicate ||
         target->supportsUnrestricted(isa<RZOp>(gate) ? RX : RZ))) {
      rotations.push_back(gate);
      continue;
    }
    // Other bases can expand the shared pair into several pulses per arm.
    if (!canDuplicate && !runs.empty()) {
      return false;
    }
    runs.push_back(&arm);
    while (wire != arg) {
      auto member = wire.getDefiningOp<UnitaryOpInterface>();
      if (!member || !member.isSingleQubit() || isa<BarrierOp>(member)) {
        return false;
      }
      wire = member.getInputQubit(0);
    }
  }
  for (auto* gate : rotations) {
    rewriter.setInsertionPoint(gate);
    if (auto rz = dyn_cast<RZOp>(gate)) {
      rewriter.replaceOpWithNewOp<RXOp>(rz, rz.getQubitIn(), rz.getTheta());
    } else {
      auto rx = cast<RXOp>(gate);
      rewriter.replaceOpWithNewOp<RZOp>(rx, rx.getQubitIn(), rx.getTheta());
    }
  }
  const auto insert = [&](Operation* gate, OpOperand& use) {
    rewriter.setInsertionPoint(use.getOwner());
    auto* copy =
        rewriter.create(gate->getLoc(), gate->getName().getIdentifier(),
                        use.get(), use.get().getType());
    rewriter.modifyOpInPlace(use.getOwner(),
                             [&] { use.set(copy->getResult(0)); });
  };
  for (auto* arm : runs) {
    insert(before, *arm->getArgument(index).use_begin());
    insert(after, arm->getTerminator()->getOpOperand(slot));
  }
  rewriter.replaceOp(after, result);
  rewriter.replaceOp(before, before->getOperand(0));
  return true;
}

namespace {

template <typename Branch>
struct SimplifyBranch final : OpRewritePattern<Branch> {
  SimplifyBranch(MLIRContext* context, const CompilerTarget* target)
      : OpRewritePattern<Branch>(context), target_(target) {}

  LogicalResult matchAndRewrite(Branch op,
                                PatternRewriter& rewriter) const override {
    auto inputs = op.getInputQubits();
    llvm::BitVector forwarded(inputs.size());
    bool changed = false;
    for (auto [i, input, result] :
         llvm::enumerate(inputs, op.getLinearResults())) {
      const auto slot = result.getResultNumber();
      if (llvm::all_of(op->getRegions(), [&](Region& region) {
            return region.getArgument(i) ==
                   region.front().getTerminator()->getOperand(slot);
          })) {
        forwarded.set(i);
        rewriter.replaceAllUsesWith(result, input);
      } else {
        changed |= sinkInversePair(input, result, i, target_, rewriter);
      }
    }
    if (forwarded.none()) {
      return success(changed);
    }
    auto dead = forwarded;
    dead.resize(op.getNumResults());
    dead <<= op.getClassicalResults().size();
    for (auto& region : op->getRegions()) {
      auto& arm = region.front();
      auto* yield = arm.getTerminator();
      rewriter.modifyOpInPlace(yield, [&] { yield->eraseOperands(dead); });
      arm.eraseArguments(forwarded);
    }
    forwarded.resize(op->getNumOperands());
    forwarded <<= inputs.getBeginOperandIndex();
    rewriter.modifyOpInPlace(op, [&] { op->eraseOperands(forwarded); });
    auto replacement = cast<Branch>(rewriter.eraseOpResults(op, dead));
    rewriter.modifyOpInPlace(replacement, [&] {
      replacement.getProperties().resultSegmentSizes[1] =
          static_cast<int32_t>(replacement.getInputQubits().size());
    });
    return success();
  }

private:
  const CompilerTarget* target_;
};

struct SimplifyQuantum final : impl::SimplifyQuantumBase<SimplifyQuantum> {
  using SimplifyQuantumBase::SimplifyQuantumBase;

protected:
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    const auto dialect = getQuantumDialect(getOperation());
    const auto target = dialect == "qco" ? rotationTarget() : std::nullopt;
    if (dialect == "qc") {
      patterns.add(+[](qc::UnitaryOp op, PatternRewriter& rewriter) {
        if (!isExactIdentityMatrix(op.getMatrix())) {
          return failure();
        }
        rewriter.eraseOp(op);
        return success();
      });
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
      // Expose adjoints while the surrounding gates can still cancel.
      if (target) {
        patterns.add(+[](qco::InvOp op, PatternRewriter& rewriter) {
          return unrollModifier(op, rewriter);
        });
      }
      qco::CtrlOp::getOptimizationPatterns(patterns, &getContext());
      qco::InvOp::getLoweringPatterns(patterns, &getContext());
      patterns
          .add<SimplifyBranch<qco::IfOp>, SimplifyBranch<qco::IndexSwitchOp>>(
              &getContext(), target ? &*target : nullptr);
      qco::populateFixedGatePatterns(patterns);
      qco::GPhaseOp::getOptimizationPatterns(patterns, &getContext());
      qco::ROp::getOptimizationPatterns(patterns, &getContext());
      populateTwoQubitRotationPatterns(patterns, target ? &*target : nullptr);
      qco::populateSingleQubitRotationPatterns(patterns);
      patterns.add(mergeCommutingRotations<qco::RXOp>);
      patterns.add(mergeCommutingRotations<qco::RYOp>);
      patterns.add(mergeCommutingRotations<qco::RZOp>);
      patterns.add(mergeCommutingRotations<qco::RXXOp>);
      patterns.add(mergeCommutingRotations<qco::RYYOp>);
      patterns.add(mergeCommutingRotations<qco::RZXOp>);
      patterns.add(mergeCommutingRotations<qco::RZZOp>);
      patterns.add(mergeCommutingRotations<qco::POp>);
      qco::U2Op::getOptimizationPatterns(patterns, &getContext());
      qco::UOp::getOptimizationPatterns(patterns, &getContext());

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
    bool changed = false;
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     localRewriteConfig(), &changed))) {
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
