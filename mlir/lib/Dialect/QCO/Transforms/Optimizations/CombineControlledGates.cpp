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
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/GatePowering.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <deque>
#include <memory>
#include <numbers>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_COMBINECONTROLLEDGATES
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {

// A matched expansion stays on the two-qubit path even if the proof fails.
struct Toffoli {
  SmallVector<Operation*, 15> ops;
  std::array<Value, 3> out;
  std::array<bool, 2> retry{};

  // The second CX follows all three inputs and precedes all three outputs.
  [[nodiscard]] Operation* anchor() const {
    return ops.size() == 1 ? ops.front() : ops[3];
  }

  // Read live operands. An earlier reduction may have replaced a producer.
  [[nodiscard]] std::array<Value, 3> inputs() const {
    const auto operands = anchor()->getOperands();
    if (ops.size() == 1) {
      return {operands[0], operands[1], operands[2]};
    }
    return {operands[0], ops[1]->getOperand(0), ops[0]->getOperand(0)};
  }

  template <typename Op> bool take(Value& q) {
    auto* op = *q.user_begin();
    if (!isa<Op>(op) || op->getBlock() != ops.front()->getBlock()) {
      return false;
    }
    ops.push_back(op);
    q = op->getResult(0);
    return true;
  }

  bool takeCX(Value& control, Value& target) {
    auto op = dyn_cast<CtrlOp>(*target.user_begin());
    if (!isCX(op) || op->getBlock() != ops.front()->getBlock() ||
        op.getInputTarget(0) != target ||
        (control && control != op.getInputControl(0))) {
      return false;
    }
    ops.push_back(op);
    control = op.getOutputControl(0);
    target = op.getOutputTarget(0);
    return true;
  }

  bool match(Operation& op) {
    ops.push_back(&op);
    if (auto ctrl = dyn_cast<CtrlOp>(op)) {
      if (ctrl.getNumControls() != 2 || !isControlledX(ctrl)) {
        return false;
      }
      llvm::copy(ctrl.getResults(), out.begin());
      return true;
    }
    auto& [a, b, t] = out;
    t = op.getResult(0);
    return takeCX(b, t) && take<TdgOp>(t) && takeCX(a, t) && take<TOp>(t) &&
           takeCX(b, t) && take<TdgOp>(t) && takeCX(a, t) && take<TOp>(b) &&
           take<TOp>(t) && take<HOp>(t) && takeCX(a, b) && take<TOp>(a) &&
           take<TdgOp>(b) && takeCX(a, b);
  }
};

using Toffolis = DenseMap<Operation*, Toffoli*>;

} // namespace

static void rewriteToffolis(ArrayRef<std::pair<Toffoli*, unsigned>> reduced,
                            bool keepCX, Toffolis& gates,
                            IRRewriter& rewriter) {
  for (auto [gate, keep] : reduced) {
    auto values = gate->inputs();
    if (keepCX) {
      auto loc = gate->anchor()->getLoc();
      rewriter.setInsertionPoint(gate->anchor());
      auto cx = CtrlOp::create(
          rewriter, loc, ValueRange{values[keep]}, values[2],
          [&](Value q) { return XOp::create(rewriter, loc, q).getQubitOut(); });
      values[keep] = cx.getOutputControl(0);
      values[2] = cx.getOutputTarget(0);
    }
    rewriter.replaceAllUsesWith(ValueRange(gate->out), ValueRange(values));
    for (auto* op : llvm::reverse(gate->ops)) {
      gates.erase(op);
      rewriter.eraseOp(op);
    }
    gate->ops.clear();
  }
}

// For control one a CX already agrees with its CCX. Compare the two
// networks on zero, where only the proposed CX flips the target.
static void reduceNetwork(Toffoli& first, unsigned i, bool sameTarget,
                          bool routing, Toffolis& gates, IRRewriter& rewriter) {
  struct Wire {
    Value tail;
    uint64_t before;
    uint64_t after;
  };
  // The target starts at x in the original and x XOR y after reduction.
  SmallVector<Wire, 4> wires{
      {first.out[i], 0, 0},
      {first.out[2], 1, 3},
      {first.out[1 - i], 2, 2},
  };
  SmallVector<std::pair<Toffoli*, unsigned>> reduced{{&first, 1 - i}};
  auto find = [&](Value v) { return std::ranges::find(wires, v, &Wire::tail); };
  auto wireFor = [&](Value v) -> Wire& {
    if (auto* w = find(v); w != wires.end()) {
      return *w;
    }
    const auto bit = uint64_t{1} << (wires.size() - 1);
    return wires.emplace_back(v, bit, bit);
  };
  // Z and CZ contribute signs (-1)^x and (-1)^(xy). Expand products of
  // wire parities over GF(2). Row i records terms x_i x_j with j >= i,
  // including the linear term x_i since x_i squared is x_i.
  SmallVector<uint64_t, 4> signs;
  auto addProduct = [&](uint64_t a, uint64_t b) {
    while ((a | b) != 0) {
      const auto row = static_cast<unsigned>(std::countr_zero(a | b));
      const auto bit = uint64_t{1} << row;
      if (signs.size() <= row) {
        signs.resize(row + 1);
      }
      if ((a & bit) != 0) {
        signs[row] ^= b;
      }
      // Count the diagonal only once when both parities contain x_i.
      a &= ~bit;
      if ((b & bit) != 0) {
        signs[row] ^= a;
      }
      b &= ~bit;
    }
  };
  // Cancel exact opposites on equal parities, even across intervening CXs.
  SmallVector<std::pair<uint64_t, double>> phases;
  auto addPhase = [&](uint64_t parity, double angle) {
    auto* it = llvm::find(phases, std::pair{parity, -angle});
    if (it == phases.end()) {
      phases.emplace_back(parity, angle);
    } else {
      phases.erase(it);
    }
  };
  bool keepCX = false;
  // A CX can introduce two more parity bits. The shared control needs none.
  for (unsigned step = 1; step < 128 && wires.size() <= 63; ++step) {
    auto shared = wires.front().tail;
    Operation* next = nullptr;
    for (auto& w : wires) {
      auto* op = *w.tail.user_begin();
      if (auto* gate = gates.lookup(op)) {
        op = gate->anchor();
      }
      if (op->getBlock() != first.anchor()->getBlock()) {
        return;
      }
      if (!isa<CtrlOp>(op) && !isDiagonalSingleQubitGate(op)) {
        // An unchanged wire can leave unless its parity is the missing
        // XOR on the first target. If it returns it gets a fresh bit.
        if (w.tail == shared || w.before != w.after ||
            w.after == (wires[1].before ^ wires[1].after)) {
          return;
        }
        continue;
      }
      if (next == nullptr || op->isBeforeInBlock(next)) {
        next = op;
      }
    }
    auto ctrl = dyn_cast<CtrlOp>(next);
    if (!ctrl) {
      auto phase = cast<UnitaryOpInterface>(next);
      auto& w = *find(phase.getInputQubit(0));
      w.tail = phase.getOutputQubit(0);
      if (w.before == w.after || isa<IdOp>(next)) {
        continue;
      }
      const auto angle =
          isa<POp, RZOp>(next)
              ? mqt::valueToDouble(phase.getParameter(0))
              : (isa<SdgOp, TdgOp>(next) ? -2. : 2.) * std::numbers::pi /
                    mqt::getFixedGatePowerPeriod(phase.getBaseSymbol());
      if (!angle || !std::isfinite(*angle)) {
        return;
      }
      if (std::abs(*angle) == std::numbers::pi) {
        // The global factor of an RZ is common to both circuits.
        const auto difference = w.before ^ w.after;
        addProduct(difference, difference);
      } else {
        addPhase(w.before, -*angle);
        addPhase(w.after, *angle);
      }
      continue;
    }

    auto* gate = gates.lookup(next);
    const bool isToffoli = gate != nullptr;
    auto* body = isToffoli ? nullptr : getSingleTargetGate(ctrl);
    const auto in = isToffoli ? gate->inputs() : std::array<Value, 3>{};
    const auto inputs =
        isToffoli ? ValueRange(in) : ValueRange(ctrl->getOperands());
    const auto outputs =
        isToffoli ? ValueRange(gate->out) : ValueRange(ctrl->getResults());
    if (isToffoli && (!sameTarget || in[2] == wires[1].tail)) {
      const unsigned keep = in[0] == shared ? 1 : 0;
      if (in[1 - keep] != shared) {
        return;
      }
      // Preserve fanout along a chain of explicit gates for placement.
      if (routing && step > 1 && first.out[2] == in[2] &&
          first.ops.size() == 1 && gate->ops.size() == 1 &&
          llvm::any_of(
              cast<CtrlOp>(first.anchor()).getControlsIn(),
              [&](Value c) { return gates.contains(c.getDefiningOp()); })) {
        return;
      }
      first.retry[i] |= in[2] != wires[1].tail;
      const auto mask = wireFor(in[keep]).after;
      wireFor(in[2]).after ^= mask;
      reduced.emplace_back(gate, keep);
      if (phases.empty() &&
          llvm::all_of(signs, [](uint64_t row) { return row == 0; }) &&
          llvm::all_of(wires, [](auto& w) { return w.before == w.after; })) {
        rewriteToffolis(reduced, keepCX, gates, rewriter);
        return;
      }
    } else if (llvm::is_contained(
                   inputs.take_front(isToffoli ? 2 : ctrl.getNumControls()),
                   shared) ||
               (isa_and_present<POp, ZOp, SOp, SdgOp, TOp, TdgOp>(body) &&
                ctrl.getInputTarget(0) == shared)) {
      // A diagonal action on unchanged bits agrees even if we delete
      // the CCXs. Reversed RZ above is excluded because it phases zero.
      keepCX |=
          !isDiagonalSingleQubitGate(body) || llvm::any_of(wires, [&](auto& w) {
            return w.before != w.after && llvm::is_contained(inputs, w.tail);
          });
    } else if (isa_and_present<ZOp>(body) && ctrl.getNumControls() == 1) {
      const auto control = wireFor(inputs[0]);
      const auto& t = wireFor(inputs[1]);
      addProduct(control.before, t.before);
      addProduct(control.after, t.after);
    } else if (!isToffoli && isCX(ctrl) && inputs[1] != shared) {
      const auto control = wireFor(inputs[0]);
      auto& t = wireFor(inputs[1]);
      t.before ^= control.before;
      t.after ^= control.after;
    } else {
      return;
    }
    for (auto [input, output] : llvm::zip_equal(inputs, outputs)) {
      if (auto* w = find(input); w != wires.end()) {
        w->tail = output;
      }
    }
  }
}

static void reduceToffoliControls(Block& block, IRRewriter& rewriter,
                                  bool routing) {
  std::deque<Toffoli> matches;
  Toffolis gates;
  for (auto& op : block) {
    if (!isa<CtrlOp>(op) && (!isa<HOp>(op) || gates.contains(&op))) {
      continue;
    }
    if (Toffoli gate; gate.match(op)) {
      auto& match = matches.emplace_back(std::move(gate));
      // Index the three entry points. Only the closing H could start
      // an overlapping expansion.
      for (auto v : match.inputs()) {
        gates.try_emplace(*v.user_begin(), &match);
      }
      gates.try_emplace(match.out[2].getDefiningOp(), &match);
    }
  }
  // Prefer whole networks. Retry one target only across other Toffolis.
  for (bool sameTarget : {false, true}) {
    for (auto& gate : matches) {
      for (unsigned i : {0U, 1U}) {
        if (!gate.ops.empty() && (!sameTarget || gate.retry[i])) {
          reduceNetwork(gate, i, sameTarget, routing, gates, rewriter);
        }
      }
    }
  }
}

/// Append a body once, at the point where its parameters are available.
static void combine(CtrlOp op, IRRewriter& rewriter,
                    const CompilerTarget* target, bool nativeToffoli) {
  if (op.getNumControls() == 0) {
    return;
  }
  auto first = op.getInputControl(0).getDefiningOp<CtrlOp>();
  if (!first || first->getBlock() != op->getBlock() ||
      first.getNumControls() != op.getNumControls() ||
      !llvm::equal(first.getOutputQubits(), op.getInputQubits()) ||
      (nativeToffoli && op.getNumControls() == 2 &&
       (isControlledX(first) || isControlledX(op))) ||
      (target != nullptr && target->supports(first))) {
    return;
  }
  if (target != nullptr) {
    for (auto unitary = cast<UnitaryOpInterface>(op.getOperation()); unitary;
         unitary = unitary->getParentOfType<UnitaryOpInterface>()) {
      if (target->supports(unitary)) {
        return;
      }
    }
  }
  rewriter.moveOpBefore(first, op);
  auto* yield = first.getBody()->getTerminator();
  rewriter.inlineBlockBefore(op.getBody(), yield, yield->getOperands());
  rewriter.eraseOp(yield);
  rewriter.replaceOp(op, first.getResults());
}

namespace {

struct CombineControlledGates final
    : impl::CombineControlledGatesBase<CombineControlledGates> {
  using Base::Base;

  CombineControlledGates() = default;

  explicit CombineControlledGates(const CompilerTarget& target)
      : target_(target) {}

protected:
  void runOnOperation() override {
    const auto* target = target_ ? &*target_ : nullptr;
    if (useTarget) {
      const auto& environment = getAnalysis<TargetEnvironmentAnalysis>();
      if (!environment) {
        getOperation().emitError()
            << "expected a valid mqt.target_env: " << environment.error();
        signalPassFailure();
        return;
      }
      target = &environment.environment().target();
    }
    // Keep CCX if even one triple supports it before placement.
    const bool nativeToffoli =
        target != nullptr && (target->supportsOperation("ccx", 3, 0) ||
                              target->supportsOperation("x", 3, 0));
    const auto basis =
        target != nullptr ? target->synthesisBasis() : std::nullopt;
    const bool reduce =
        target == nullptr || (!nativeToffoli && basis && basis->entangler);
    const bool routing =
        target != nullptr && target->connectivityKind() !=
                                 CompilerTarget::Connectivity::Kind::AllToAll;
    // Site-specific control groups need the placement-aware native checks
    // in decomposition before we can change their arity.
    const bool uniform =
        target == nullptr || target->hasUniformOperationSupport();
    IRRewriter rewriter(&getContext());
    bool hasControls = false;
    getOperation().walk<WalkOrder::PreOrder>([&](Block* block) {
      if (mayBeGraphRegion(*block->getParent()) ||
          block->getOps<CtrlOp>().empty()) {
        return;
      }
      hasControls = true;
      if (uniform && !isa<UnitaryOpInterface>(block->getParentOp())) {
        if (!block->getOps<ResetOp>().empty()) {
          simplifyResetControls(*block, rewriter, target);
        }
        cancelCommutingPairs(*block, rewriter, /*multi=*/true, target);
      }
      if (reduce && isa<func::FuncOp>(block->getParentOp())) {
        reduceToffoliControls(*block, rewriter, routing);
      }
      for (auto op : llvm::make_early_inc_range(block->getOps<CtrlOp>())) {
        combine(op, rewriter, target, nativeToffoli);
      }
    });
    if (!hasControls) {
      markAllAnalysesPreserved();
    }
  }

private:
  std::optional<CompilerTarget> target_;
};

} // namespace

std::unique_ptr<Pass>
createCombineControlledGates(const CompilerTarget& target) {
  return std::make_unique<CombineControlledGates>(target);
}

} // namespace mlir::qco
