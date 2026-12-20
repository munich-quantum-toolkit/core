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
#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Support/Pauli.h"

#include "ControlledGates.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <numbers>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_COMBINECONTROLLEDGATES
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

static std::optional<double> rotationAngle(Operation* op) {
  if (op->getNumOperands() > 1 || isa<IdOp>(op)) {
    return getLiteralRotationAngle(op);
  }
  return fixedGateAngle(op);
}

namespace {

// Direction of the rotated |0> state. H is its own inverse.
// RX tilts towards -Y and RY towards X on the Bloch sphere.
struct Basis {
  double tilt;
  double azimuth;

  static std::optional<Basis> get(Operation* op, bool inverse) {
    constexpr auto half = std::numbers::pi / 2;
    if (isa<HOp>(op)) {
      return Basis{.tilt = half, .azimuth = 0.};
    }
    if (isa<SXOp, SXdgOp, RXOp, RYOp>(op)) {
      if (auto angle = rotationAngle(op)) {
        const auto tilt = inverse ? -*angle : *angle;
        return Basis{.tilt = tilt, .azimuth = isa<RYOp>(op) ? 0. : -half};
      }
    }
    return std::nullopt;
  }

  // A half turn around Z reverses the tilt.
  [[nodiscard]] bool matches(Basis other, double phase) const {
    constexpr auto pi = std::numbers::pi;
    const auto offset = other.azimuth - azimuth;
    return (phase == offset && tilt == other.tilt) ||
           ((phase == offset + pi || phase == offset - pi) &&
            tilt == -other.tilt);
  }
};

// A matched expansion stays on the two-qubit path even if the proof fails.
struct Toffoli {
  SmallVector<Operation*, 15> ops;
  std::array<Value, 3> out;
  std::array<bool, 2> retry{};
  bool startsReduction = false;
  CtrlOp replacement;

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

struct Reduction {
  SmallVector<std::pair<Toffoli*, unsigned>> gates;
  bool keepCX = true;
};

struct Wire {
  Value tail;
  uint64_t before;
  uint64_t after;

  void flip(const Wire& control) {
    before ^= control.before;
    after ^= control.after;
  }
};

struct PhaseDifference {
  // A quarter turn on a parity adds S on each bit and CZ on each pair.
  // The masks hold linear coefficients modulo four. Each row of pairs
  // holds the signs of the products with higher-numbered bits.
  uint64_t low = 0;
  uint64_t high = 0;
  SmallVector<uint64_t, 4> pairs;
  SmallVector<std::pair<uint64_t, double>> terms;

  void add(uint64_t parity, double angle) {
    constexpr auto pi = std::numbers::pi;
    // Merge terms only when their sum is exact. A rounded sum could
    // erase a relative phase.
    while (angle != 0. && std::abs(angle) != pi && std::abs(angle) != pi / 2) {
      auto* it = llvm::find_if(terms, [&](auto term) {
        return term.first == parity &&
               mqt::twoSum(term.second, angle).second == 0.;
      });
      if (it == terms.end()) {
        terms.emplace_back(parity, angle);
        return;
      }
      angle += it->second;
      terms.erase(it);
    }
    if (std::abs(angle) == pi) {
      high ^= parity;
    } else if (angle != 0.) {
      // Carry for S and borrow for Sdg on all participating bits at once.
      high ^= parity & (angle < 0 ? ~low : low);
      low ^= parity;
      pairs.resize(std::max<size_t>(pairs.size(), std::bit_width(parity)));
      while (parity != 0) {
        const auto row = static_cast<unsigned>(std::countr_zero(parity));
        parity &= parity - 1;
        pairs[row] ^= parity;
      }
    }
  }

  void add(const Wire& w, double angle) {
    // Subtracting one turn is exact in this range.
    constexpr auto pi = std::numbers::pi;
    if (std::abs(angle) > pi && std::abs(angle) <= 2 * pi) {
      angle -= std::copysign(2 * pi, angle);
    }
    if (w.before != w.after) {
      add(w.before, -angle);
      add(w.after, angle);
    }
  }

  bool observe(Operation* phase, const Wire& c, Wire t, double angle) {
    // A controlled phase uses 2ct = c + t - (c XOR t). Controlled RZ
    // subtracts the control term. RZZ acts on the parity directly.
    if (c.tail && !isa<RZZOp>(phase)) {
      const auto half = angle / 2;
      if (2 * half != angle) {
        return false;
      }
      if (!isa<RZOp>(phase)) {
        add(c, half);
      }
      add(t, half);
      angle = -half;
    }
    t.flip(c);
    add(t, angle);
    return true;
  }

  [[nodiscard]] bool empty() const {
    return low == 0 && high == 0 && terms.empty() &&
           llvm::all_of(pairs, [](uint64_t row) { return row == 0; });
  }
};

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
      // Expansions can interleave, so only record CXs in block order.
      if (gate->ops.size() == 1) {
        gate->replacement = cx;
        gate->startsReduction = gate == reduced.front().first;
      }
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

static constexpr unsigned MAX_STEPS = 128;

// Cancel unconditional X pairs across gates preserving the target's X
// axis before searching for controlled Pauli pairs.
static void cancelTargetFlips(Block& block, IRRewriter& rewriter) {
  for (auto last : llvm::make_early_inc_range(block.getOps<XOp>())) {
    if (!last->getDiscardableAttrs().empty()) {
      continue;
    }
    Value wire = last.getQubitIn();
    for (unsigned step = 0; step < MAX_STEPS; ++step) {
      auto* op = wire.getDefiningOp();
      if (op == nullptr || op->getBlock() != &block ||
          !op->getDiscardableAttrs().empty()) {
        break;
      }
      if (auto first = dyn_cast<XOp>(op)) {
        rewriter.replaceOp(last, last.getQubitIn());
        rewriter.replaceOp(first, first.getQubitIn());
        break;
      }
      auto ctrl = dyn_cast<CtrlOp>(op);
      if (isControlledX(ctrl) && ctrl.getOutputTarget(0) == wire) {
        wire = ctrl.getInputTarget(0);
      } else if (isa<RXOp, SXOp, SXdgOp>(op)) {
        wire = op->getOperand(0);
      } else {
        break;
      }
    }
  }
}

// On control zero only the basis changes and phases act. A diagonal
// remainder is harmless because it acts on the same bit in both circuits.
static Value restoredControl(Operation* first, Value shared,
                             const Toffolis& gates, unsigned& step) {
  auto ctrl = dyn_cast<CtrlOp>(*shared.user_begin());
  const auto from = Basis::get(first, false);
  if (!from || !ctrl || ctrl.getNumControls() != 1 ||
      ctrl.getNumTargets() != 1 || ctrl.getInputControl(0) != shared) {
    return {};
  }
  // The shared wire will visit ctrl separately.
  Value out = first->getResult(0);
  double phase = 0.;
  while (++step < MAX_STEPS) {
    auto* op = *out.user_begin();
    if (op->getBlock() != first->getBlock() || gates.contains(op)) {
      return {};
    }
    if (op == ctrl) {
      out = ctrl.getOutputTarget(0);
      ctrl = nullptr;
      continue;
    }
    if (!isDiagonalSingleQubitGate(op)) {
      const auto to = Basis::get(op, true);
      return !ctrl && to && from->matches(*to, phase) ? op->getResult(0)
                                                      : Value{};
    }
    const auto angle = rotationAngle(op);
    if (!angle) {
      return {};
    }
    const auto [sum, error] = mqt::twoSum(phase, *angle);
    if (error != 0.) {
      return {};
    }
    phase = sum;
    out = op->getResult(0);
  }
  return {};
}

// For control one a CX already agrees with its CCX. Compare the two
// networks on zero, where only the proposed CX flips the target.
static void findReduction(Toffoli& first, unsigned i, bool sameTarget,
                          bool routing, const Toffolis& gates,
                          Reduction& best) {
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
  auto advance = [&](ValueRange inputs, ValueRange outputs) {
    for (auto [input, output] : llvm::zip_equal(inputs, outputs)) {
      if (auto* w = find(input); w != wires.end()) {
        w->tail = output;
      }
    }
  };
  PhaseDifference phases;
  bool keepCX = false;
  // A CX can introduce two more parity bits. The shared control needs none.
  for (unsigned step = 1; step < MAX_STEPS && wires.size() <= 63; ++step) {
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
      if (!isa<CtrlOp, RZZOp>(op) && !isDiagonalSingleQubitGate(op) &&
          getLiteralRotationAngle(op) != 0.) {
        // An unchanged wire can leave unless its parity is the missing
        // XOR on the first target. If it returns it gets a fresh bit.
        if (w.tail == shared || w.before != w.after) {
          return;
        }
        // The shared wire comes first. Process earlier gates before
        // trying to recover the missing bit in a different basis.
        if (w.after == (wires[1].before ^ wires[1].after) &&
            !next->isBeforeInBlock(op)) {
          w.tail = restoredControl(op, shared, gates, step);
          if (!w.tail) {
            return;
          }
          // The gate can change this bit on one, even for a diagonal
          // operation in the intermediate basis.
          keepCX = true;
        }
        continue;
      }
      if (next == nullptr || op->isBeforeInBlock(next)) {
        next = op;
      }
    }
    auto ctrl = dyn_cast<CtrlOp>(next);
    auto* match = gates.lookup(next);
    const bool isToffoli = match != nullptr;
    const auto in = isToffoli ? match->inputs() : std::array<Value, 3>{};
    auto outputs =
        isToffoli ? ValueRange(match->out) : ValueRange(next->getResults());
    // The input wires precede the angle operands of these gates.
    auto inputs =
        isToffoli ? ValueRange(in)
                  : ValueRange(next->getOperands().take_front(outputs.size()));
    auto* body = ctrl && !isToffoli ? getSingleTargetGate(ctrl) : next;
    // Uncontrolled gates here are diagonal or exact identities.
    if (!ctrl || (body != nullptr && isDiagonalSingleQubitGate(body))) {
      const bool guarded = llvm::is_contained(inputs, shared);
      const bool changed = llvm::any_of(inputs, [&](Value input) {
        auto* w = find(input);
        return w != wires.end() && w->before != w->after;
      });
      const auto angle = changed ? rotationAngle(body) : 0.;
      if (guarded && angle != 0.) {
        if (!best.gates.empty()) {
          return;
        }
        keepCX = true;
      }
      // A zero target disables a controlled phase. Controlled RZ phases zero.
      if (angle == 0. ||
          (ctrl && guarded && (inputs.back() != shared || !isa<RZOp>(body)))) {
        advance(inputs, outputs);
        continue;
      }
      if (!angle) {
        return;
      }
      const auto c = inputs.size() == 2 ? wireFor(inputs.front()) : Wire{};
      if (inputs.size() > 2 ||
          !phases.observe(body, c, wireFor(inputs.back()), *angle)) {
        return;
      }
    } else if (isToffoli && (!sameTarget || in[2] == wires[1].tail)) {
      const unsigned keep = in[0] == shared ? 1 : 0;
      if (in[1 - keep] != shared) {
        return;
      }
      // Preserve fanout along a chain of explicit gates for placement.
      if (routing && step > 1 && first.out[2] == in[2] &&
          first.ops.size() == 1 && match->ops.size() == 1 &&
          llvm::any_of(
              cast<CtrlOp>(first.anchor()).getControlsIn(),
              [&](Value c) { return gates.contains(c.getDefiningOp()); })) {
        return;
      }
      first.retry[i] |= in[2] != wires[1].tail;
      const auto mask = wireFor(in[keep]).after;
      wireFor(in[2]).after ^= mask;
      reduced.emplace_back(match, keep);
      if (llvm::all_of(wires,
                       [](const Wire& w) { return w.before == w.after; }) &&
          phases.empty()) {
        best = {std::move(reduced), keepCX};
        return;
      }
    } else if (llvm::is_contained(
                   inputs.take_front(isToffoli ? 2 : ctrl.getNumControls()),
                   shared)) {
      keepCX = true;
    } else if (inputs.size() == 2 && isa_and_present<XOp>(body) &&
               inputs[1] != shared) {
      const auto control = wireFor(inputs[0]);
      wireFor(inputs[1]).flip(control);
    } else {
      return;
    }
    // The other control can only improve on CXs by deleting the gates.
    if (!best.gates.empty() && (keepCX || best.gates.back().first == match)) {
      return;
    }
    advance(inputs, outputs);
  }
}

// A new reduction can close a CX chain left by an earlier reduction.
// Fold it before CNOT synthesis tries a second mapping.
// CX(a,b) CX(b,c) CX(a,b) restores b and adds both a and b to c.
static void foldCXChains(const std::deque<Toffoli>& matches,
                         IRRewriter& rewriter) {
  CtrlOp first, second;
  for (const auto& match : matches) {
    auto last = match.replacement;
    if (match.startsReduction && first && second && last &&
        first.getOutputControl(0) == last.getInputControl(0) &&
        first.getOutputTarget(0) == second.getInputControl(0) &&
        second.getOutputControl(0) == last.getInputTarget(0)) {
      rewriter.moveOpBefore(first, second);
      auto b = first.getInputTarget(0);
      first.getTargetsInMutable()[0].set(second.getInputTarget(0));
      second->setOperands({b, first.getOutputTarget(0)});
      rewriter.replaceOp(last, last.getInputQubits());
      continue;
    }
    first = second;
    second = last;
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
      // The other control may allow deletion of the entire network.
      Reduction best;
      for (unsigned i : {0U, 1U}) {
        if (!gate.ops.empty() && best.keepCX &&
            (!sameTarget || gate.retry[i])) {
          findReduction(gate, i, sameTarget, routing, gates, best);
        }
      }
      rewriteToffolis(best.gates, best.keepCX, gates, rewriter);
    }
  }
  foldCXChains(matches, rewriter);
}

// Remove exact identities. Only fold inverse pairs between controls to
// preserve surrounding rotations for fusion.
static void simplifyInput(Operation& op, IRRewriter& rewriter,
                          llvm::SmallPtrSetImpl<Operation*>* exposed) {
  const auto angle = getLiteralRotationAngle(&op);
  if (!angle && (op.getNumOperands() != 1 || op.getNumResults() != 1)) {
    return;
  }
  auto* first = &op;
  if (angle != 0.) {
    const auto wires = op.getOperands().take_front(op.getNumResults());
    first = wires.front().getDefiningOp();
    if (first == nullptr || first->getBlock() != op.getBlock() ||
        !llvm::equal(first->getResults(), wires)) {
      return;
    }
    const bool inverse =
        angle ? first->getName() == op.getName() &&
                    getLiteralRotationAngle(first) == -*angle
              : getFixedGateInverseType(first) == op.getName().getTypeID();
    if (!inverse || !first->getOperand(0).getDefiningOp<CtrlOp>() ||
        llvm::none_of(op.getUsers(), llvm::IsaPred<CtrlOp>)) {
      return;
    }
  }
  if (exposed != nullptr) {
    exposed->insert_range(
        llvm::make_filter_range(op.getUsers(), llvm::IsaPred<CtrlOp>));
  }
  rewriter.replaceOp(&op, first->getOperands().take_front(op.getNumResults()));
  if (angle != 0.) {
    rewriter.eraseOp(first);
  }
}

namespace {

struct CombineControlledGates final
    : impl::CombineControlledGatesBase<CombineControlledGates> {
  using Base::Base;

  CombineControlledGates() = default;

  CombineControlledGates(const CompilerTarget& target,
                         OwningOpRef<ModuleOp>* alternative)
      : target_(target), alternative_(alternative) {}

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
    // Each rewrite erases at least one operation.
    struct Changes final : RewriterBase::Listener {
      bool changed = false;
      void notifyOperationErased(Operation*) override { changed = true; }
    } changes;
    IRRewriter rewriter(&getContext(), &changes);
    const auto preserveRuns = [&] { return alternative_ && *alternative_; };
    llvm::SmallPtrSet<Operation*, 8> exposed;
    std::pair<TypeID, size_t> lastInverse;
    const auto combine = [&](CtrlOp op) {
      const auto controls = op.getNumControls();
      if (controls == 0) {
        return;
      }
      auto first = op.getInputControl(0).getDefiningOp<CtrlOp>();
      if (!first || first->getBlock() != op->getBlock() ||
          first.getNumControls() != controls ||
          !llvm::equal(first.getResults(), op.getOperands()) ||
          (nativeToffoli && controls == 2 &&
           (isControlledX(first) || isControlledX(op)))) {
        return;
      }
      auto* lhs = getSingleTargetGate(first);
      auto& body = *op.getBody();
      const std::pair key{body.front().getName().getTypeID(), controls};
      const bool inverse = lhs && getSingleTargetGate(op) &&
                           getFixedGateInverseType(lhs) == key.first;
      // A fixed gate and control count identify the whole inverse pair.
      if (target != nullptr && (!inverse || lastInverse != key) &&
          (target->supports(first) || target->supports(op))) {
        return;
      }
      if (alternative_ && exposed.contains(op)) {
        auto next = dyn_cast<CtrlOp>(*op.getOutputControl(0).user_begin());
        if (!inverse || (next && next.getNumControls() == controls &&
                         llvm::equal(op.getResults(), next.getOperands()))) {
          // A, A^-1, A leaves A either way. Keep the existing run so the
          // surviving gate stays at its original position.
          auto* rhs = getSingleTargetGate(next);
          if (!preserveRuns() &&
              !(inverse && rhs && lhs->getName() == rhs->getName())) {
            *alternative_ = getOperation().clone();
          }
          return;
        }
      }
      if (inverse) {
        lastInverse = key;
        rewriter.replaceOp(op, first.getOperands());
        rewriter.eraseOp(first);
        return;
      }
      rewriter.moveOpBefore(first, op);
      auto* yield = first.getBody()->getTerminator();
      rewriter.inlineBlockBefore(&body, yield, yield->getOperands());
      rewriter.eraseOp(yield);
      rewriter.replaceOp(op, first.getResults());
    };

    getOperation().walk<WalkOrder::PreOrder>([&](Block* block) {
      if (block->getOps<CtrlOp>().empty() ||
          mayBeGraphRegion(*block->getParent())) {
        return;
      }
      for (auto parent =
               block->getParent()->getParentOfType<UnitaryOpInterface>();
           target != nullptr && parent;
           parent = parent->getParentOfType<UnitaryOpInterface>()) {
        if (target->supports(parent)) {
          return;
        }
      }

      const bool inGate = isa<UnitaryOpInterface>(block->getParentOp());
      // Every six-CX Toffoli contains Tdg. A reset can expose nested controls.
      if (!inGate && llvm::any_of(*block, [](Operation& op) {
            return isa<ResetOp, TdgOp>(op) ||
                   (isa<CtrlOp>(op) && op.getNumOperands() > 2);
          })) {
        if (uniform) {
          // Preserve surrounding X gates for Toffoli pairing unless
          // reset propagation has exposed simpler controlled flips.
          if (!block->getOps<ResetOp>().empty()) {
            simplifyResetControls(*block, rewriter, target);
            cancelTargetFlips(*block, rewriter);
          }
          cancelMultiControlledPairs(*block, rewriter, target);
        }
        if (reduce && isa<func::FuncOp>(block->getParentOp())) {
          reduceToffoliControls(*block, rewriter, routing);
        }
      } else if (!inGate && uniform) {
        cancelTargetFlips(*block, rewriter);
      }
      // Share the prefix up to the first competing grouping. Only the
      // alternative continues folding across gaps after that point.
      exposed.clear();
      for (auto& op : llvm::make_early_inc_range(*block)) {
        if (auto ctrl = dyn_cast<CtrlOp>(op)) {
          combine(ctrl);
        } else if (!inGate && !preserveRuns()) {
          simplifyInput(op, rewriter, alternative_ ? &exposed : nullptr);
        }
      }
    });
    if (!changes.changed) {
      markAllAnalysesPreserved();
    }
  }

private:
  std::optional<CompilerTarget> target_;
  OwningOpRef<ModuleOp>* alternative_ = nullptr;
};

} // namespace

std::unique_ptr<Pass>
createCombineControlledGates(const CompilerTarget& target,
                             OwningOpRef<ModuleOp>* alternative) {
  return std::make_unique<CombineControlledGates>(target, alternative);
}

} // namespace mlir::qco
