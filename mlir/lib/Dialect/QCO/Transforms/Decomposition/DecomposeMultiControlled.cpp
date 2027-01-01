/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Transforms/UnrollModifiers.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/Mapping/Mapping.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/FunctionUtils.h"
#include "mqt/Dialect/QCO/Utils/WireIterator.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/Pauli.h"

#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep (Passes.h.inc)
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <list>
#include <numbers>
#include <optional>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace mlir::qco {

#define GEN_PASS_DEF_DECOMPOSEMULTICONTROLLED
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {

// The synthesis routines below are independent implementations derived from
// the publications cited at the respective algorithms.

enum class ControlledTarget : uint8_t { X, Z };

constexpr double K_PI = std::numbers::pi;
constexpr double K_PI8 = K_PI / 8.0;

class GateEmitter {
public:
  GateEmitter(OpBuilder& builder, Location loc, MutableArrayRef<Value> wires)
      : builder_(&builder), loc_(loc), wires_(wires) {}

  // Elementary gates and controlled X and P
  void h(size_t q) {
    setWire(q, HOp::create(*builder_, loc_, wire(q)).getOutputQubit(0));
  }

  void x(ArrayRef<size_t> wires) {
    emitControlled(wires, [&](Value arg) {
      return XOp::create(*builder_, loc_, arg).getOutputQubit(0);
    });
  }

  void p(ArrayRef<size_t> wires, const mqt::FloatParameter& theta) {
    emitControlled(wires, [&](Value arg) {
      return POp::create(*builder_, loc_, arg, theta).getOutputQubit(0);
    });
  }

  void rx(ArrayRef<size_t> wires, const mqt::FloatParameter& theta) {
    emitControlled(wires, [&](Value arg) {
      return RXOp::create(*builder_, loc_, arg, theta).getOutputQubit(0);
    });
  }

  void rz(size_t q, const mqt::FloatParameter& theta) {
    setWire(q, RZOp::create(*builder_, loc_, wire(q), theta).getOutputQubit(0));
  }

  void ry(size_t q, const mqt::FloatParameter& theta) {
    setWire(q, RYOp::create(*builder_, loc_, wire(q), theta).getOutputQubit(0));
  }

  void t(size_t q) {
    setWire(q, TOp::create(*builder_, loc_, wire(q)).getOutputQubit(0));
  }

  void tdg(size_t q) {
    setWire(q, TdgOp::create(*builder_, loc_, wire(q)).getOutputQubit(0));
  }

  void cx(size_t control, size_t target) { x({control, target}); }

  void crz(size_t control, size_t target, const mqt::FloatParameter& theta) {
    const auto half = mqt::scaleParameter(*builder_, loc_, theta, 0.5);
    p(target, half);
    cx(control, target);
    p(target, mqt::scaleParameter(*builder_, loc_, half, -1.0));
    cx(control, target);
  }

  // Controlled-RX via RX(θ) = H RZ(θ) H, reusing crz.
  void crx(size_t control, size_t target, const mqt::FloatParameter& theta) {
    h(target);
    crz(control, target, theta);
    h(target);
  }

  void emitRCCX(size_t c0, size_t c1, size_t target) {
    auto rccxOp =
        RCCXOp::create(*builder_, loc_, wire(c0), wire(c1), wire(target));
    setWire(c0, rccxOp.getOutputQubit(0));
    setWire(c1, rccxOp.getOutputQubit(1));
    setWire(target, rccxOp.getOutputQubit(2));
  }

  // Fully expanded elementary sequences
  void emitRCCXSequence(size_t c0, size_t c1, size_t target) {
    h(target);
    t(target);
    cx(c1, target);
    tdg(target);
    cx(c0, target);
    t(target);
    cx(c1, target);
    tdg(target);
    h(target);
  }

  void emitTwoControlledXSequence(size_t c0, size_t c1, size_t target) {
    h(target);
    cx(c1, target);
    tdg(target);
    cx(c0, target);
    t(target);
    cx(c1, target);
    tdg(target);
    cx(c0, target);
    t(c1);
    t(target);
    h(target);
    cx(c0, c1);
    t(c0);
    tdg(c1);
    cx(c0, c1);
  }

  void emitThreeControlledXSequence() {
    h(3);
    p(0, K_PI8);
    p(1, K_PI8);
    p(2, K_PI8);
    p(3, K_PI8);
    cx(0, 1);
    p(1, -K_PI8);
    cx(0, 1);
    cx(1, 2);
    p(2, -K_PI8);
    cx(0, 2);
    p(2, K_PI8);
    cx(1, 2);
    p(2, -K_PI8);
    cx(0, 2);
    cx(2, 3);
    p(3, -K_PI8);
    cx(1, 3);
    p(3, K_PI8);
    cx(2, 3);
    p(3, -K_PI8);
    cx(0, 3);
    p(3, K_PI8);
    cx(2, 3);
    p(3, -K_PI8);
    cx(1, 3);
    p(3, K_PI8);
    cx(2, 3);
    p(3, -K_PI8);
    cx(0, 3);
    h(3);
  }

private:
  // The target follows the controls in both the plan and the QCO results.
  void emitControlled(ArrayRef<size_t> wires, function_ref<Value(Value)> body) {
    const auto target = wires.back();
    if (wires.size() == 1) {
      setWire(target, body(wire(target)));
      return;
    }
    const auto controls = llvm::map_to_vector(
        wires.drop_back(), [&](size_t i) { return wire(i); });
    auto op = CtrlOp::create(*builder_, loc_, controls, wire(target), body);
    for (auto [index, result] : llvm::zip_equal(wires, op->getResults())) {
      setWire(index, result);
    }
  }

  [[nodiscard]] Value wire(size_t local) const { return wires_[local]; }

  void setWire(size_t local, Value value) { wires_[local] = value; }

  OpBuilder* builder_;
  Location loc_;
  MutableArrayRef<Value> wires_;
};

//===----------------------------------------------------------------------===//
// Circuit plan
//===----------------------------------------------------------------------===//

/// X and P take zero or more controls followed by their target.
enum class PlanOpKind : uint8_t { H, X, P, RZ, RY, CRX, CRZ, RCCX };

/// One plan op. `wires` are local indices for `lowerPlan`.
struct PlanOp {
  PlanOpKind kind{};
  SmallVector<size_t, 4> wires;
  mqt::FloatParameter angle = 0.0;
};

/// Ordered plan ops lowered by `lowerPlan`.
using CircuitPlan = SmallVector<PlanOp>;

/// A qubit available at the gate, either directly or in an occupied tensor
/// slot.
///
/// Extracting a hole would duplicate a qubit.
struct BorrowedAncilla {
  Value value;
  std::optional<int64_t> slot;
  bool clean;
};

// The input-gate sweep only erases its current gate. Keep a surviving
// predecessor so the next search includes the emitted replacement operations.
class AncillaSearch {
public:
  const std::list<Value>& availableBefore(CtrlOp op) {
    auto* block = op->getBlock();
    const auto append = [&](Value value) {
      auto tensor = dyn_cast<RankedTensorType>(value.getType());
      if ((isa<QubitType>(value.getType()) ||
           (tensor && tensor.getRank() == 1 && tensor.hasStaticShape() &&
            isa<QubitType>(tensor.getElementType()))) &&
          (*value.getUsers().begin())->getBlock() == block) {
        positions_.try_emplace(value, values_.insert(values_.end(), value));
      }
    };
    if (block != block_) {
      block_ = block;
      previous_ = nullptr;
      values_.clear();
      positions_.clear();
      for (auto argument : block->getArguments()) {
        append(argument);
      }
    }
    const auto consume = [&](Operation* operation) {
      for (auto operand : operation->getOperands()) {
        const auto position = positions_.find(operand);
        if (position != positions_.end()) {
          values_.erase(position->second);
          positions_.erase(position);
        }
      }
    };
    auto* next =
        previous_ != nullptr ? previous_->getNextNode() : &block->front();
    while (next != op.getOperation()) {
      consume(next);
      for (auto result : next->getResults()) {
        append(result);
      }
      previous_ = next;
      next = next->getNextNode();
    }
    consume(op);
    return values_;
  }

private:
  Block* block_ = nullptr;
  Operation* previous_ = nullptr;
  std::list<Value> values_;
  DenseMap<Value, std::list<Value>::iterator> positions_;
};

/// Phase gates and Pauli rotations differ by a conditional scalar phase.
/// SX and its inverse are phase gates in the X basis.
struct ControlledAngle {
  mqt::FloatParameter theta;
  bool rotation;
};

} // namespace

static std::optional<ControlledAngle>
controlledAngle(UnitaryOpInterface inner) {
  auto* gate = inner.getOperation();
  if (isa<SOp, SdgOp, TOp, TdgOp, SXOp, SXdgOp>(gate)) {
    return ControlledAngle{fixedGateAngle(gate), false};
  }
  if (!isa<POp, RXOp, RYOp, RZOp>(gate)) {
    return std::nullopt;
  }
  const auto theta = mqt::foldParameter(inner.getParameter(0));
  const bool rotation = !isa<POp>(gate);
  // P(±π) is Z and can use the cheaper Pauli construction.
  if (const auto* angle = std::get_if<double>(&theta);
      !rotation && angle != nullptr &&
      std::abs(std::abs(*angle) - K_PI) <=
          mqt::PARAMETER_COMPARISON_TOLERANCE) {
    return std::nullopt;
  }
  return ControlledAngle{theta, rotation};
}

/// Undo a numeric block of self-inverse gates, phases and controlled RXs.
static void appendAdjoint(CircuitPlan& plan, size_t begin, size_t end) {
  for (size_t i = end; i-- > begin;) {
    auto op = plan[i];
    if (op.kind == PlanOpKind::P || op.kind == PlanOpKind::CRX) {
      op.angle = -std::get<double>(op.angle);
    } else {
      assert(op.kind == PlanOpKind::H || op.kind == PlanOpKind::X ||
             op.kind == PlanOpKind::RCCX);
    }
    plan.push_back(std::move(op));
  }
}

/// Lower every `PlanOp` in `plan` onto `emitter`, in order.
static void lowerPlan(GateEmitter& emitter, ArrayRef<PlanOp> plan) {
  for (const PlanOp& op : plan) {
    switch (op.kind) {
    case PlanOpKind::H:
      emitter.h(op.wires[0]);
      break;
    case PlanOpKind::X:
      emitter.x(op.wires);
      break;
    case PlanOpKind::P:
      emitter.p(op.wires, op.angle);
      break;
    case PlanOpKind::RZ:
      emitter.rz(op.wires[0], op.angle);
      break;
    case PlanOpKind::RY:
      emitter.ry(op.wires[0], op.angle);
      break;
    case PlanOpKind::CRX:
      emitter.crx(op.wires[0], op.wires[1], op.angle);
      break;
    case PlanOpKind::CRZ:
      emitter.crz(op.wires[0], op.wires[1], op.angle);
      break;
    case PlanOpKind::RCCX:
      emitter.emitRCCX(op.wires[0], op.wires[1], op.wires[2]);
      break;
    }
  }
}

/// Append `src` into `dest`, remapping each wire `w` to `map[w]`.
static void appendRemapped(CircuitPlan& dest, ArrayRef<PlanOp> src,
                           ArrayRef<size_t> map) {
  dest.reserve(dest.size() + src.size());
  for (const PlanOp& op : src) {
    auto& mapped = dest.emplace_back(op);
    for (size_t& wire : mapped.wires) {
      assert(wire < map.size() && "plan wire out of remap range");
      wire = map[wire];
    }
  }
}

//===----------------------------------------------------------------------===//
// HP24 MCZ core (Huang & Palsberg, PACMPL 2024, doi:10.1145/3656436)
//===----------------------------------------------------------------------===//
// Phase-π core on all-ones; no clean ancillas (borrow target / a control as
// dirty). Callers use `MCZ = core` and `MCX = H . core . H` on the target.

// Relative-phase HP24 Fig. 5 carries: same basis permutation, cheaper phases.
static void appendRelativeCarry(CircuitPlan& plan, size_t carry, size_t hi,
                                size_t lo) {
  plan.push_back({.kind = PlanOpKind::X, .wires = {carry, lo}});
  plan.push_back({.kind = PlanOpKind::X, .wires = {carry, hi}});
  plan.push_back({.kind = PlanOpKind::RCCX, .wires = {hi, lo, carry}});
}

static void appendRelativeUncarry(CircuitPlan& plan, size_t carry, size_t hi,
                                  size_t lo) {
  plan.push_back({.kind = PlanOpKind::RCCX, .wires = {hi, lo, carry}});
  plan.push_back({.kind = PlanOpKind::X, .wires = {carry, hi}});
  plan.push_back({.kind = PlanOpKind::X, .wires = {hi, lo}});
}

/// Hermitian carry block shared by the borrowed-MCX and rotation plans.
static CircuitPlan planBorrowedMcxCarry(size_t k) {
  CircuitPlan carry;
  carry.reserve(10 * (k - 3) + 1);
  // HP24 §4.3 relative-phase Toffoli gadgets.
  for (size_t i = k - 3; i-- > 0;) {
    const auto target = k + 2 + i;
    carry.push_back({.kind = PlanOpKind::H, .wires = {target}});
    carry.push_back(
        {.kind = PlanOpKind::P, .wires = {target}, .angle = K_PI / 4});
    carry.push_back({.kind = PlanOpKind::X, .wires = {i + 2, target}});
    carry.push_back(
        {.kind = PlanOpKind::P, .wires = {target}, .angle = -K_PI / 4});
    carry.push_back({.kind = PlanOpKind::X, .wires = {target - 1, target}});
  }
  const auto prefix = carry.size();
  carry.push_back({.kind = PlanOpKind::RCCX, .wires = {0, 1, k + 1}});
  appendAdjoint(carry, 0, prefix);
  return carry;
}

// HP24 Eq. (2) borrowed-ancilla MCX (controls, target, then dirty ancillas).
static CircuitPlan planBorrowedMcx(size_t numControls) {
  CircuitPlan plan;
  if (numControls <= 3) {
    plan.push_back({
        .kind = PlanOpKind::X,
        .wires = llvm::to_vector<4>(llvm::seq<size_t>(0, numControls + 1)),
    });
    return plan;
  }

  const size_t target = numControls;
  const size_t topControl = numControls - 1;
  const size_t lastAncilla = 2 * numControls - 2;
  const CircuitPlan carry = planBorrowedMcxCarry(numControls);
  plan.reserve(2 * (1 + carry.size()));

  for (size_t pass = 0; pass < 2; ++pass) {
    plan.push_back(
        {.kind = PlanOpKind::X, .wires = {topControl, lastAncilla, target}});
    plan.append(carry);
  }
  return plan;
}

// Relative-phase incrementer: restore ancillas' bits, not their phases yet.
static CircuitPlan planRelativeIncrementerPartitioned(size_t n) {
  CircuitPlan plan;
  plan.reserve((16 * n) + 4);
  const size_t lastRegister = n - 1;
  const size_t carry = n;

  const auto conditionOnCarry = [&] {
    plan.push_back({.kind = PlanOpKind::X, .wires = {carry}});
    for (size_t q = 0; q < n; ++q) {
      plan.push_back({.kind = PlanOpKind::X, .wires = {carry, q}});
    }
    plan.push_back({.kind = PlanOpKind::X, .wires = {carry}});
  };
  const auto sweepUp = [&] {
    for (size_t i = 0; i < n - 1; ++i) {
      appendRelativeCarry(plan, carry, carry + 1 + i, i);
    }
  };
  const auto sweepDown = [&] {
    for (size_t i = n - 1; i-- > 0;) {
      appendRelativeUncarry(plan, carry, carry + 1 + i, i);
    }
  };
  const auto flipAncillas = [&] {
    for (size_t i = 0; i < n - 1; ++i) {
      plan.push_back({.kind = PlanOpKind::X, .wires = {carry + 1 + i}});
    }
  };

  conditionOnCarry();
  for (size_t repeat = 0; repeat < 2; ++repeat) {
    sweepUp();
    plan.push_back({.kind = PlanOpKind::X, .wires = {carry, lastRegister}});
    sweepDown();
    flipAncillas();
  }
  plan.push_back({.kind = PlanOpKind::X, .wires = {lastRegister}});
  conditionOnCarry();
  return plan;
}

// The HP24 incrementer (Figs. 6 and 8) borrows the last control for even
// control counts and the target for odd counts. Pair it with its exact
// adjoint around a diagonal phase ladder to cancel the relative phases.
static CircuitPlan planRelativeBorrowedIncrementer(size_t n) {
  assert(n % 2 == 1 && "the incremented register has odd width");
  const size_t k = (n + 1) / 2;
  const size_t ancilla = n;
  const CircuitPlan increment = planRelativeIncrementerPartitioned(k);
  const CircuitPlan toggle = planBorrowedMcx(k);
  CircuitPlan plan;
  plan.reserve(3 * increment.size() + 2 * toggle.size() + 2 * (n - k) + 2);

  // Sub-incrementer over the low half: wire order [ancilla, high half, low
  // half]. `U_{+1}` borrows the trailing wires as ancillas.
  SmallVector<size_t> lowIncrementWires;
  lowIncrementWires.push_back(ancilla);
  for (size_t q = k; q < n; ++q) {
    lowIncrementWires.push_back(q);
  }
  for (size_t q = 0; q < k; ++q) {
    lowIncrementWires.push_back(q);
  }

  // Half-register MCX: wire order [low half, ancilla, high half]
  // with the borrowed ancilla as its target.
  SmallVector<size_t> halfMcxWires;
  for (size_t q = 0; q < k; ++q) {
    halfMcxWires.push_back(q);
  }
  halfMcxWires.push_back(ancilla);
  for (size_t q = k; q < n; ++q) {
    halfMcxWires.push_back(q);
  }
  const auto fanOutAncilla = [&] {
    for (size_t q = k; q < n; ++q) {
      plan.push_back({.kind = PlanOpKind::X, .wires = {ancilla, q}});
    }
  };

  appendRemapped(plan, increment, lowIncrementWires);
  plan.push_back({.kind = PlanOpKind::X, .wires = {ancilla}});
  fanOutAncilla();
  appendRemapped(plan, toggle, halfMcxWires);
  appendRemapped(plan, increment, lowIncrementWires);
  plan.push_back({.kind = PlanOpKind::X, .wires = {ancilla}});
  appendRemapped(plan, toggle, halfMcxWires);
  fanOutAncilla();
  plan.append(increment);
  return plan;
}

// HP24 Theorem 4.4 with relative-phase incrementers. If V = D U, where U
// is the exact increment and D is diagonal on all wires (including ancillas),
// then V† L V = U† L U for a diagonal ladder L. Use the literal adjoint:
// complementing an incrementer's input/output bits would not undo its phases.
static CircuitPlan planHp24Core(size_t numControls) {
  assert(numControls >= 9 && "narrower widths use the phase-corrected RZ plan");
  const bool secondAncilla = numControls % 2 == 0;
  const size_t registerWidth = numControls - static_cast<size_t>(secondAncilla);
  auto plan = planRelativeBorrowedIncrementer(registerWidth);
  const auto computeSize = plan.size();
  plan.reserve(2 * computeSize + 2 * registerWidth - 1);
  const auto appendPhase = [&](size_t control, double angle) {
    PlanOp phase{.kind = PlanOpKind::P, .wires = {control}, .angle = angle};
    if (secondAncilla) {
      phase.wires.push_back(numControls - 1);
    }
    phase.wires.push_back(numControls);
    plan.push_back(std::move(phase));
  };
  const auto appendLadder = [&](bool inverse) {
    double angle = inverse ? -K_PI : K_PI;
    for (size_t q = registerWidth - 1; q > 0; --q) {
      angle /= 2.0;
      appendPhase(q, angle);
    }
    if (!inverse) {
      appendPhase(0, angle);
    }
  };

  appendLadder(true);
  appendAdjoint(plan, 0, computeSize);
  appendLadder(false);
  return plan;
}

//===----------------------------------------------------------------------===//
// Rewrite entry points (called by patterns)
//===----------------------------------------------------------------------===//

static SmallVector<Value> synthesizeRCCX(OpBuilder& builder, Location loc,
                                         Value control0, Value control1,
                                         Value target) {
  SmallVector<Value> wires = {control0, control1, target};
  GateEmitter(builder, loc, wires).emitRCCXSequence(0, 1, 2);
  return wires;
}

static CircuitPlan mczCoreForWidth(OpBuilder& builder, Location loc,
                                   size_t numControls);

static SmallVector<Value>
synthesizeControlledPauli(OpBuilder& builder, Location loc, ValueRange controls,
                          Value target, ControlledTarget gate) {
  SmallVector<Value> wires(controls);
  wires.push_back(target);
  const size_t k = controls.size();
  GateEmitter emitter(builder, loc, wires);
  // Small cores implement X; larger cores implement Z.
  const bool conjugate =
      k < 4 ? gate == ControlledTarget::Z : gate == ControlledTarget::X;
  if (conjugate) {
    emitter.h(k);
  }
  if (k == 2) {
    emitter.emitTwoControlledXSequence(0, 1, 2);
  } else if (k == 3) {
    emitter.emitThreeControlledXSequence();
  } else {
    lowerPlan(emitter, mczCoreForWidth(builder, loc, k));
  }
  if (conjugate) {
    emitter.h(k);
  }
  return wires;
}

//===----------------------------------------------------------------------===//
// Balanced-control rotations and phase correction
//===----------------------------------------------------------------------===//

static CircuitPlan planMultiControlledRz(OpBuilder& builder, Location loc,
                                         const mqt::FloatParameter& theta,
                                         size_t k);

/// Optimized ancilla-free `C^2(P(θ))`.
///
/// Wires: `c0`, `c1`, target.
static CircuitPlan planMcpTwoControlled(OpBuilder& builder, Location loc,
                                        const mqt::FloatParameter& theta) {
  CircuitPlan plan;
  plan.reserve(10);
  const auto quarter = mqt::scaleParameter(builder, loc, theta, 0.25);
  const auto negativeQuarter = mqt::scaleParameter(builder, loc, quarter, -1.0);
  const auto half = mqt::scaleParameter(builder, loc, theta, 0.5);
  constexpr size_t c0 = 0;
  constexpr size_t c1 = 1;
  constexpr size_t target = 2;
  for (size_t repeat = 0; repeat < 2; ++repeat) {
    plan.push_back({.kind = PlanOpKind::X, .wires = {c0, target}});
    plan.push_back(
        {.kind = PlanOpKind::P, .wires = {target}, .angle = negativeQuarter});
    plan.push_back({.kind = PlanOpKind::X, .wires = {c1, target}});
    plan.push_back(
        {.kind = PlanOpKind::P, .wires = {target}, .angle = quarter});
  }
  plan.push_back({.kind = PlanOpKind::CRZ, .wires = {c0, c1}, .angle = half});
  plan.push_back({.kind = PlanOpKind::P, .wires = {c0}, .angle = quarter});
  return plan;
}

//===----------------------------------------------------------------------===//
// SP22 linear-depth multi-controlled phase
//===----------------------------------------------------------------------===//

/// SP22 Eq. (1) `P_m` as single-controlled CRX ladder; `sign = -1` → dagger.
static void appendSp22PRx(CircuitPlan& plan, size_t m, double sign) {
  for (size_t c = 1; c < m; ++c) {
    plan.push_back({
        .kind = PlanOpKind::CRX,
        .wires = {c, m},
        .angle = sign * std::ldexp(K_PI, -static_cast<int>(m - c)),
    });
  }
}

/// SP22 Theorem 2: expand `Q_m` into CRX gates for `m >= 5`.
static void appendSp22Q(CircuitPlan& q, size_t m) {
  // Q_m = P_{m-1} CRX Q_{m-1} P_{m-1}^dagger. Emit the nested
  // prefixes first, then their suffixes, without moving child plans.
  for (size_t level = m; level > 1; --level) {
    appendSp22PRx(q, level - 1, 1.0);
    q.push_back({
        .kind = PlanOpKind::CRX,
        .wires = {0, level - 1},
        .angle = std::ldexp(K_PI, -static_cast<int>(level - 2)),
    });
  }
  for (size_t level = 2; level <= m; ++level) {
    appendSp22PRx(q, level - 1, -1.0);
  }
}

/// SP22 LDD MCP (arXiv:2203.11882 Them. 1): CP ladder + CRX `Q_n` conjugation.
///
/// Controls `0..n-1`, target `n`; requires `n >= 5`.
static CircuitPlan planMcpSp22(OpBuilder& builder, Location loc,
                               const mqt::FloatParameter& theta,
                               size_t numControls) {
  CircuitPlan plan;
  const size_t n = numControls;
  const size_t target = n;
  plan.reserve((2 * n * n) - (2 * n) + 1);

  const auto rootAngle = [&](double sign, size_t exponent) {
    if (const auto* constant = std::get_if<double>(&theta)) {
      return mqt::FloatParameter{
          std::ldexp(sign * *constant, -static_cast<int>(exponent))};
    }
    return mqt::scaleParameter(builder, loc, theta,
                               std::ldexp(sign, -static_cast<int>(exponent)));
  };

  // P_n(U)
  for (size_t c = 1; c < n; ++c) {
    plan.push_back({
        .kind = PlanOpKind::P,
        .wires = {c, target},
        .angle = rootAngle(1.0, n - c),
    });
  }

  // Mid-root
  plan.push_back({
      .kind = PlanOpKind::P,
      .wires = {0, target},
      .angle = rootAngle(1.0, n - 1),
  });

  // Q_n
  const auto qStart = plan.size();
  appendSp22Q(plan, n);
  const auto qEnd = plan.size();

  // P_n(U)^dagger
  for (size_t c = 1; c < n; ++c) {
    plan.push_back({
        .kind = PlanOpKind::P,
        .wires = {c, target},
        .angle = rootAngle(-1.0, n - c),
    });
  }

  appendAdjoint(plan, qStart, qEnd);
  return plan;
}

static CircuitPlan planMcpForWidth(OpBuilder& builder, Location loc,
                                   const mqt::FloatParameter& theta, size_t k) {
  // The recursive RZ construction costs 6k²−26k+38 for k>=3; SP22 costs
  // 4k²−4k+2. The costs tie at nine controls, above which SP22 is cheaper.
  if (k >= 9) {
    return planMcpSp22(builder, loc, theta, k);
  }
  const auto scaledAngle = [&](size_t width) {
    return mqt::scaleParameter(builder, loc, theta,
                               std::ldexp(1.0, -static_cast<int>(k - width)));
  };
  CircuitPlan plan = planMcpTwoControlled(builder, loc, scaledAngle(2));
  // MCP(k, θ) = MCRZ(k, θ) MCP(k−1, θ/2) on the controls. Omitting the
  // second factor would lose a conditional scalar phase, not a global phase.
  for (size_t width = 3; width <= k; ++width) {
    plan.append(planMultiControlledRz(builder, loc, scaledAngle(width), width));
  }
  return plan;
}

/// Exact MCZ core for Pauli/SWAP lowering.
static CircuitPlan mczCoreForWidth(OpBuilder& builder, Location loc,
                                   size_t numControls) {
  // For k >= 9, SP22 costs 4k²−4k+2 CX equivalents; HP24 costs 88k−54
  // for odd k and 96k−154 for even k. HP24 first wins at k=23. Select
  // before constructing a plan; both algorithms retain the conditional phase.
  if (numControls < 23) {
    return planMcpForWidth(builder, loc, K_PI, numControls);
  }
  return planHp24Core(numControls);
}

/// Apply the residual gate and uncompute its clean ancillas.
///
/// The residual gate preserves the controls and ancilla wires, so the relative
/// phases of the RCCX compute ladder cancel with its inverse. Leave at least
/// two controls: another compute/uncompute pair costs more than it saves.
static CircuitPlan planWithCleanAncillas(ArrayRef<PlanOp> residual, size_t k,
                                         size_t ancillas) {
  CircuitPlan plan;
  plan.reserve(2 * ancillas + residual.size());
  plan.push_back({.kind = PlanOpKind::RCCX, .wires = {0, 1, k + 1}});
  for (size_t i = 1; i < ancillas; ++i) {
    plan.push_back(
        {.kind = PlanOpKind::RCCX, .wires = {i + 1, k + i, k + i + 1}});
  }
  SmallVector<size_t> map{k + ancillas};
  for (size_t i = ancillas + 1; i < k; ++i) {
    map.push_back(i);
  }
  map.push_back(k);
  appendRemapped(plan, residual, map);
  appendAdjoint(plan, 0, ancillas);
  return plan;
}

/// Plan a controlled RZ without additional qubits.
///
/// Two or three controls use a cyclic Gray code. Alternating the signs of the
/// rotations selects the all-ones control state. For larger widths, each half
/// borrows controls from the other to implement its controlled Z. The extra
/// phases commute with target rotations and cancel when the halves are
/// uncomputed (Zindorf–Bose, arXiv:2404.02279, Lemmas 5–8).
static CircuitPlan planMultiControlledRz(OpBuilder& builder, Location loc,
                                         const mqt::FloatParameter& theta,
                                         size_t k) {
  assert(k >= 2);
  CircuitPlan plan;
  if (k <= 3) {
    constexpr std::array<size_t, 4> twoControls = {0, 1, 0, 1};
    constexpr std::array<size_t, 8> threeControls = {0, 1, 0, 2, 0, 1, 0, 2};
    const auto toggles = k == 2 ? ArrayRef<size_t>(twoControls)
                                : ArrayRef<size_t>(threeControls);
    const auto angle = mqt::scaleParameter(
        builder, loc, theta, 1. / static_cast<double>(toggles.size()));
    const auto negative = mqt::scaleParameter(builder, loc, angle, -1.0);
    for (const auto [i, control] : llvm::enumerate(toggles)) {
      plan.push_back({.kind = PlanOpKind::X, .wires = {control, k}});
      plan.push_back({
          .kind = PlanOpKind::RZ,
          .wires = {k},
          .angle = i % 2 == 0 ? negative : angle,
      });
    }
    return plan;
  }
  const auto appendHalfToggle = [&](size_t begin, size_t count, bool inverse) {
    plan.push_back({.kind = PlanOpKind::H, .wires = {k}});
    const size_t firstOpposite = begin == 0 ? count : 0;
    const auto borrowed = [&](size_t i) {
      return i == count - 2 ? k : firstOpposite + i;
    };
    const size_t computeStart = plan.size();
    for (size_t i = count - 2; i-- > 0;) {
      plan.push_back({
          .kind = PlanOpKind::RCCX,
          .wires = {begin + i + 2, borrowed(i + 1), borrowed(i)},
      });
    }
    // C²(iZ), or its inverse, costs four CX. Its scalar i phase is
    // control-dependent and is cancelled by the inverse half-gate.
    const double quarter = (inverse ? -1.0 : 1.0) * K_PI / 4;
    for (size_t repeat = 0; repeat < 2; ++repeat) {
      plan.push_back({.kind = PlanOpKind::X, .wires = {begin, borrowed(0)}});
      plan.push_back(
          {.kind = PlanOpKind::P, .wires = {borrowed(0)}, .angle = quarter});
      plan.push_back(
          {.kind = PlanOpKind::X, .wires = {begin + 1, borrowed(0)}});
      plan.push_back(
          {.kind = PlanOpKind::P, .wires = {borrowed(0)}, .angle = -quarter});
    }
    appendAdjoint(plan, computeStart, computeStart + count - 2);
    plan.push_back({.kind = PlanOpKind::H, .wires = {k}});
  };
  const auto quarter = mqt::scaleParameter(builder, loc, theta, 0.25);
  const auto negativeQuarter = mqt::scaleParameter(builder, loc, quarter, -1.0);
  const size_t first = (k + 1) / 2;
  const size_t second = k / 2;
  for (size_t repeat = 0; repeat < 2; ++repeat) {
    appendHalfToggle(0, first, repeat != 0);
    plan.push_back(
        {.kind = PlanOpKind::RZ, .wires = {k}, .angle = negativeQuarter});
    appendHalfToggle(first, second, repeat != 0);
    plan.push_back({.kind = PlanOpKind::RZ, .wires = {k}, .angle = quarter});
  }
  return plan;
}

/// Rotate with k−2 arbitrary ancillas, restoring their full joint state.
///
/// In the HP24 borrowed-MCX construction, U = T C T C toggles the target;
/// C is a basis permutation with phases, acting only on controls/ancillas.
/// Replacing T by RCCX changes only diagonal phases. Thus
/// U† RZ(-θ/2) U RZ(θ/2) is controlled RZ(θ), and the two C
/// factors next to RZ cancel. Basis changes give RX and RY without assuming
/// that the target-dependent relative phases commute with those rotations.
static CircuitPlan planWithDirtyRzAncillas(OpBuilder& builder, Location loc,
                                           const mqt::FloatParameter& theta,
                                           size_t k) {
  const CircuitPlan carry = planBorrowedMcxCarry(k);
  const PlanOp toggle{.kind = PlanOpKind::RCCX, .wires = {k - 1, 2 * k - 2, k}};
  const auto half = mqt::scaleParameter(builder, loc, theta, 0.5);
  CircuitPlan plan;
  plan.push_back({.kind = PlanOpKind::RZ, .wires = {k}, .angle = half});
  plan.push_back(toggle);
  plan.append(carry);
  plan.push_back(toggle);
  plan.push_back({
      .kind = PlanOpKind::RZ,
      .wires = {k},
      .angle = mqt::scaleParameter(builder, loc, half, -1.0),
  });
  plan.push_back(toggle);
  plan.append(carry);
  plan.push_back(toggle);
  return plan;
}

/// Preserve the conditional scalar phase in MCP = MCRZ · MCP(θ/2).
///
/// Recurse to the four-control phase core. Every
/// layer reuses the same external ancillas; the caller compares the entire
/// candidate with the fallback before emitting any parameter arithmetic.
static CircuitPlan planWithDirtyPhaseAncillas(OpBuilder& builder, Location loc,
                                              const mqt::FloatParameter& theta,
                                              size_t k) {
  const auto scaledAngle = [&](size_t width) {
    return mqt::scaleParameter(builder, loc, theta,
                               std::ldexp(1.0, -static_cast<int>(k - width)));
  };
  constexpr size_t base = 4;
  CircuitPlan plan = planMcpForWidth(builder, loc, scaledAngle(base), base);
  for (size_t width = base + 1; width <= k; ++width) {
    SmallVector<size_t> map;
    for (size_t i = 0; i <= width; ++i) {
      map.push_back(i);
    }
    for (size_t i = 0; i < width - 2; ++i) {
      map.push_back(k + 1 + i);
    }
    appendRemapped(
        plan, planWithDirtyRzAncillas(builder, loc, scaledAngle(width), width),
        map);
  }
  return plan;
}

/// Conjugate the entire phase or rotation plan, including its ancillas.
static CircuitPlan planControlledAngle(OpBuilder& builder, Location loc,
                                       const ControlledAngle& angle, size_t k,
                                       UnitaryOpInterface inner,
                                       bool dirty = false) {
  const auto rz = dirty ? planWithDirtyRzAncillas : planMultiControlledRz;
  const auto phase = dirty ? planWithDirtyPhaseAncillas : planMcpForWidth;
  auto core = (angle.rotation ? rz : phase)(builder, loc, angle.theta, k);
  const bool isY = isa<RYOp>(inner.getOperation());
  if (k <= 3 && isY) {
    // The CX toggles flip the RY angle directly.
    for (auto& operation : core) {
      if (operation.kind == PlanOpKind::RZ) {
        operation.kind = PlanOpKind::RY;
      }
    }
    return core;
  }

  const bool isX = isa<RXOp, SXOp, SXdgOp>(inner.getOperation());
  if (!isX && !isY) {
    return core;
  }
  CircuitPlan plan;
  if (isY) {
    plan.push_back({.kind = PlanOpKind::P, .wires = {k}, .angle = -K_PI / 2});
  }
  plan.push_back({.kind = PlanOpKind::H, .wires = {k}});
  plan.append(core);
  plan.push_back({.kind = PlanOpKind::H, .wires = {k}});
  if (isY) {
    plan.push_back({.kind = PlanOpKind::P, .wires = {k}, .angle = K_PI / 2});
  }
  return plan;
}

/// Follow earlier SSA definitions without recursing through tensor bookkeeping.
/// nullopt means unknown occupancy; false means occupied but not known zero.
static std::optional<bool> ancillaState(Value value,
                                        std::optional<int64_t> slot,
                                        const DenseSet<Value>& restoredZeros) {
  while (true) {
    auto* definition = value.getDefiningOp();
    if (!slot) {
      if (value.getDefiningOp<AllocOp>() || value.getDefiningOp<ResetOp>() ||
          restoredZeros.contains(value)) {
        return true;
      }
      if (auto extract = dyn_cast_or_null<qtensor::ExtractOp>(definition)) {
        slot = getConstantIntValue(extract.getIndex());
        if (slot) {
          value = extract.getTensor();
          continue;
        }
      }
      return false;
    }
    if (definition == nullptr) {
      return std::nullopt;
    }
    if (auto extract = dyn_cast<qtensor::ExtractOp>(definition)) {
      auto index = getConstantIntValue(extract.getIndex());
      if (!index || *index == *slot) {
        return std::nullopt;
      }
      value = extract.getTensor();
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(definition)) {
      auto index = getConstantIntValue(insert.getIndex());
      if (!index) {
        return std::nullopt;
      }
      if (*index == *slot) {
        value = insert.getScalar();
        slot.reset();
      } else {
        value = insert.getDest();
      }
    } else if (isa<qtensor::AllocOp>(definition)) {
      return true;
    } else if (auto elements = dyn_cast<qtensor::FromElementsOp>(definition)) {
      value = elements.getElements()[*slot];
      slot.reset();
    } else {
      return std::nullopt;
    }
  }
}

/// Find occupied candidates without scanning a potentially huge declared
/// extent.
static SmallVector<BorrowedAncilla>
ancillaSlots(Value tensor, size_t limit, const DenseSet<Value>& restoredZeros) {
  SmallVector<BorrowedAncilla> slots;
  auto original = tensor;
  const auto remember = [&](int64_t slot, std::optional<bool> clean) {
    if (clean) {
      slots.push_back({.value = original, .slot = slot, .clean = *clean});
    }
  };
  const auto extent = cast<RankedTensorType>(tensor.getType()).getDimSize(0);
  DenseSet<int64_t> touched;
  while (auto* definition = tensor.getDefiningOp()) {
    if (std::cmp_equal(touched.size(), extent)) {
      break;
    }
    if (auto extract = dyn_cast<qtensor::ExtractOp>(definition)) {
      auto index = getConstantIntValue(extract.getIndex());
      if (!index) {
        break;
      }
      touched.insert(*index);
      tensor = extract.getTensor();
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(definition)) {
      auto index = getConstantIntValue(insert.getIndex());
      if (!index) {
        break;
      }
      if (touched.insert(*index).second) {
        remember(*index,
                 ancillaState(insert.getScalar(), std::nullopt, restoredZeros));
      }
      tensor = insert.getDest();
    } else {
      if (isa<qtensor::AllocOp>(definition)) {
        const auto size =
            cast<RankedTensorType>(tensor.getType()).getDimSize(0);
        size_t clean = 0;
        for (int64_t index = 0; index < size && clean < limit; ++index) {
          if (!touched.contains(index)) {
            remember(index, true);
            ++clean;
          }
        }
      } else if (auto elements =
                     dyn_cast<qtensor::FromElementsOp>(definition)) {
        size_t clean = 0;
        size_t dirty = 0;
        for (int64_t index = 0;
             std::cmp_less(index, elements.getElements().size()) &&
             clean < limit;
             ++index) {
          if (touched.contains(index)) {
            continue;
          }
          const auto zero = ancillaState(elements.getElements()[index],
                                         std::nullopt, restoredZeros);
          auto& count = zero.value_or(false) ? clean : dirty;
          if (count < limit) {
            remember(index, zero);
            ++count;
          }
        }
      }
      break;
    }
  }
  llvm::sort(slots, [](const auto& lhs, const auto& rhs) {
    return *lhs.slot < *rhs.slot;
  });
  return slots;
}

static SmallVector<BorrowedAncilla>
findAncillas(CtrlOp op, size_t limit, const DenseSet<Value>& restoredZeros,
             AncillaSearch& search) {
  SmallVector<BorrowedAncilla> ancillas, dirty;
  const auto remember = [&](BorrowedAncilla ancilla) {
    auto& candidates = ancilla.clean ? ancillas : dirty;
    if (candidates.size() < limit) {
      candidates.push_back(ancilla);
    }
  };
  const auto inspect = [&](Value value) {
    auto tensorType = dyn_cast<RankedTensorType>(value.getType());
    if (!tensorType) {
      remember({
          .value = value,
          .slot = std::nullopt,
          .clean =
              ancillaState(value, std::nullopt, restoredZeros).value_or(false),
      });
      return;
    }
    for (const auto& ancilla : ancillaSlots(value, limit, restoredZeros)) {
      if (ancillas.size() == limit) {
        break;
      }
      remember(ancilla);
    }
  };
  for (auto value : search.availableBefore(op)) {
    if (ancillas.size() == limit) {
      break;
    }
    inspect(value);
  }
  // Keep clean-first, source-order selection without storing unused slots.
  ancillas.append(dirty.begin(),
                  dirty.begin() +
                      std::min(limit - ancillas.size(), dirty.size()));
  return ancillas;
}

/// Exact balanced MCX, with one external ancilla. Each half restores its
/// internally borrowed opposite controls. A B A suffices for a clean ancilla.
/// A B A B cancels its unknown initial value for an arbitrary dirty ancilla.
static CircuitPlan planOneAncillaMcx(size_t k, bool clean) {
  const size_t split = (k + 1) / 2;
  SmallVector<size_t> first, second;
  for (size_t i = 0; i < split; ++i) {
    first.push_back(i);
  }
  first.push_back(k + 1);
  for (size_t i = split; i < k; ++i) {
    first.push_back(i);
    second.push_back(i);
  }
  first.push_back(k);
  second.push_back(k + 1);
  second.push_back(k);
  for (size_t i = 0; i < split; ++i) {
    second.push_back(i);
  }
  CircuitPlan plan;
  appendRemapped(plan, planBorrowedMcx(split), first);
  const auto firstEnd = plan.size();
  appendRemapped(plan, planBorrowedMcx(k - split + 1), second);
  const auto repeat = clean ? firstEnd : plan.size();
  plan.reserve(plan.size() + repeat);
  for (size_t i = 0; i < repeat; ++i) {
    plan.push_back(plan[i]);
  }
  return plan;
}

/// CX-equivalent cost of the borrowed-MCX construction.
static size_t borrowedMcxCost(size_t k) {
  return k == 1 ? 1 : k == 2 ? 6 : k == 3 ? 14 : 8 * k - 6;
}

/// CX-equivalent cost of the ancilla-free parameterized construction.
static size_t parameterizedFallbackCost(size_t k, bool rotation) {
  assert(k >= 2);
  if (rotation) {
    return k <= 3 ? size_t{1} << k : 12 * k - 32;
  }
  if (k == 2) {
    return 6;
  }
  // Recursive RZ below nine controls; SP22 otherwise.
  return k < 9 ? 6 * k * k - 26 * k + 38 : 4 * k * k - 4 * k + 2;
}

static LogicalResult synthesizeWithAncillas(CtrlOp op, UnitaryOpInterface inner,
                                            PatternRewriter& rewriter,
                                            DenseSet<Value>& restoredZeros,
                                            AncillaSearch& search) {
  const bool swap = isa<SWAPOp>(inner.getOperation());
  const bool y = isa<YOp>(inner.getOperation());
  const auto angle = controlledAngle(inner);
  const bool rotation = angle && angle->rotation;
  const bool z = !angle && isa<ZOp, POp>(inner.getOperation());
  // SWAP's second target becomes one more control of the central MCX.
  const size_t k = op.getNumControls() + (swap ? 1 : 0);
  auto ancillas = findAncillas(op, k - 2, restoredZeros, search);
  if (ancillas.empty()) {
    return failure();
  }
  // Removing the third control saves four CX gates but costs six to restore.
  const size_t cleanCount =
      std::min<size_t>(k - (rotation ? 3 : 2),
                       llvm::count_if(ancillas, [](const BorrowedAncilla& a) {
                         return a.clean;
                       }));
  if (angle && cleanCount == 0 && k < 5) {
    return failure();
  }
  // Select before planning: symbolic angles emit arithmetic, and a failed
  // match must not mutate the IR.
  CircuitPlan best;
  bool fullAncillaPlan = false;
  // Count the fallback without constructing a plan that will not be emitted.
  const auto fallbackCost = [&]() -> size_t {
    if (angle) {
      return parameterizedFallbackCost(k, rotation);
    }
    if (k == 3) {
      return 14;
    }
    return k < 23 ? parameterizedFallbackCost(k, false)
                  : (k % 2 == 1 ? 88 * k - 54 : 96 * k - 154);
  }();
  const size_t split = (k + 1) / 2;
  auto bestCost =
      angle ? fallbackCost
            : 2 * borrowedMcxCost(split) + (ancillas.front().clean ? 1 : 2) *
                                               borrowedMcxCost(k - split + 1);
  size_t used = angle ? 0 : 1;
  bool dirtyParameterized = false;
  if (angle && cleanCount != 0) {
    bestCost =
        6 * cleanCount + parameterizedFallbackCost(k - cleanCount, rotation);
    used = cleanCount;
  }
  if (angle && k >= 5 && ancillas.size() == k - 2) {
    // Four RCCX toggles and two carries; phase sums widths five through k
    // above its four-control core.
    const auto cost = rotation ? 8 * k - 6 : 4 * k * k - 2 * k - 26;
    if (cost < bestCost) {
      bestCost = cost;
      used = k - 2;
      dirtyParameterized = true;
    }
  }
  if (!angle && ancillas.size() == k - 2) {
    const auto cost = ancillas.back().clean ? 6 * k - 6 : borrowedMcxCost(k);
    if (cost < bestCost) {
      bestCost = cost;
      fullAncillaPlan = true;
      used = ancillas.size();
    }
  }
  if (bestCost >= fallbackCost) {
    return failure();
  }
  if (angle) {
    mqt::hoistSupportingOpsBefore(*op.getBody(), inner.getOperation(), op,
                                  rewriter);
    rewriter.setInsertionPoint(op);
    best = planControlledAngle(rewriter, op.getLoc(), *angle,
                               dirtyParameterized ? k : k - used, inner,
                               dirtyParameterized);
    if (!dirtyParameterized) {
      best = planWithCleanAncillas(best, k, used);
    }
  } else if (fullAncillaPlan) {
    best = ancillas.back().clean
               ? planWithCleanAncillas(planBorrowedMcx(2), k, k - 2)
               : planBorrowedMcx(k);
  } else {
    best = planOneAncillaMcx(k, ancillas.front().clean);
  }
  ancillas.resize(used);
  SmallVector<Value> wires(op.getControlsIn());
  if (swap) {
    wires.push_back(op.getInputTarget(1));
  }
  wires.push_back(op.getInputTarget(0));
  struct BorrowedValue {
    Value current;
    OpOperand* continuation;
  };
  llvm::SmallMapVector<Value, BorrowedValue, 4> borrowed;
  for (const auto& ancilla : ancillas) {
    auto& owner =
        borrowed
            .try_emplace(
                ancilla.value,
                BorrowedValue{ancilla.value, &*ancilla.value.getUses().begin()})
            .first->second;
    if (ancilla.slot) {
      auto index =
          arith::ConstantIndexOp::create(rewriter, op.getLoc(), *ancilla.slot);
      auto extract = qtensor::ExtractOp::create(rewriter, op.getLoc(),
                                                owner.current, index);
      owner.current = extract.getOutTensor();
      wires.push_back(extract.getResult());
    } else {
      wires.push_back(ancilla.value);
    }
  }
  GateEmitter emitter(rewriter, op.getLoc(), wires);
  if (swap) {
    emitter.cx(k, k - 1);
  } else if (y) {
    wires[k] = SdgOp::create(rewriter, op.getLoc(), wires[k]).getOutputQubit(0);
  } else if (z) {
    emitter.h(k);
  }
  lowerPlan(emitter, best);
  if (swap) {
    emitter.cx(k, k - 1);
  } else if (y) {
    wires[k] = SOp::create(rewriter, op.getLoc(), wires[k]).getOutputQubit(0);
  } else if (z) {
    emitter.h(k);
  }
  for (size_t i = 0; i < ancillas.size(); ++i) {
    auto& owner = borrowed.find(ancillas[i].value)->second;
    if (ancillas[i].clean) {
      restoredZeros.insert(wires[k + 1 + i]);
    }
    if (ancillas[i].slot) {
      auto index = arith::ConstantIndexOp::create(rewriter, op.getLoc(),
                                                  *ancillas[i].slot);
      owner.current =
          qtensor::InsertOp::create(rewriter, op.getLoc(), wires[k + 1 + i],
                                    owner.current, index)
              .getResult();
    } else {
      owner.current = wires[k + 1 + i];
    }
  }
  for (auto& owner : borrowed.values()) {
    rewriter.modifyOpInPlace(owner.continuation->getOwner(),
                             [&] { owner.continuation->set(owner.current); });
  }
  if (swap) {
    // CtrlOp results retain the original target order, not the MCX wire order.
    std::swap(wires[k - 1], wires[k]);
  }
  rewriter.replaceOp(op, ArrayRef<Value>(wires).take_front(k + 1));
  return success();
}

//===----------------------------------------------------------------------===//
// Patterns and pass
//===----------------------------------------------------------------------===//

namespace {

// Cache backward paths so native gate chains do not retrace their prefixes.
class StaticSites final : public RewriterBase::Listener {
public:
  std::optional<CompilerTarget::SiteId> lookup(Value value) {
    SmallVector<Value> path;
    const auto site = [&]() -> std::optional<CompilerTarget::SiteId> {
      while (true) {
        if (const auto known = sites_.find(value); known != sites_.end()) {
          return known->second;
        }
        path.push_back(value);
        if (auto site = value.getDefiningOp<StaticOp>()) {
          return site.getIndex();
        }
        // Entry sites follow verified positional wires; final target
        // conformance still checks every branch join and loop backedge.
        if (auto argument = dyn_cast<BlockArgument>(value)) {
          auto* parent = argument.getOwner()->getParentOp();
          if (auto loop = dyn_cast<scf::ForOp>(parent)) {
            value = loop.getTiedLoopInit(argument)->get();
          } else if (auto loop = dyn_cast<scf::WhileOp>(parent)) {
            auto inputs = argument.getOwner() == loop.getBeforeBody()
                              ? loop.getInits()
                              : loop.getConditionOp().getArgs();
            value = inputs[argument.getArgNumber()];
          } else if (auto branch = dyn_cast<IfOp>(parent)) {
            value = branch.getQubits()[argument.getArgNumber()];
          } else if (auto branch = dyn_cast<IndexSwitchOp>(parent)) {
            value = branch.getTargets()[argument.getArgNumber()];
          } else {
            return std::nullopt;
          }
          continue;
        }
        if (auto loop = value.getDefiningOp<scf::WhileOp>()) {
          const auto result = cast<OpResult>(value).getResultNumber();
          auto argument = traceQubitArgument(
              *loop.getBeforeBody(), loop.getConditionOp().getArgs()[result]);
          if (failed(argument)) {
            return std::nullopt;
          }
          value = loop.getInits()[*argument];
          continue;
        }
        WireIterator iterator(value);
        --iterator;
        if (iterator == std::default_sentinel) {
          return std::nullopt;
        }
        value = iterator.value();
      }
    }();
    if (site) {
      for (Value visited : path) {
        sites_.try_emplace(visited, *site);
      }
    }
    return site;
  }

  void notifyOperationModified(Operation*) override { sites_.clear(); }
  void notifyOperationErased(Operation*) override { sites_.clear(); }
  void notifyBlockErased(Block*) override { sites_.clear(); }

private:
  DenseMap<Value, CompilerTarget::SiteId> sites_;
};

} // namespace

/// Return the index of a gate operand among all qubits of its control.
static size_t targetIndex(CtrlOp op, UnitaryOpInterface inner, size_t operand) {
  return op.getNumControls() +
         cast<BlockArgument>(inner.getInputQubit(operand)).getArgNumber();
}

static bool isWithinTargetNativeUnitary(UnitaryOpInterface op,
                                        const CompilerTarget* target,
                                        StaticSites* staticSites) {
  if (target == nullptr) {
    return false;
  }
  for (; op; op = op->getParentOfType<UnitaryOpInterface>()) {
    if (target->supports(op.getOperation())) {
      return true;
    }
    if (staticSites == nullptr) {
      continue;
    }
    SmallVector<CompilerTarget::SiteId, 3> sites;
    for (Value qubit : op.getInputQubits()) {
      const auto site = staticSites->lookup(qubit);
      if (!site) {
        break;
      }
      sites.push_back(*site);
    }
    if (sites.size() == op.getNumQubits() &&
        target->supports(op.getOperation(), sites)) {
      return true;
    }
  }
  return false;
}

namespace {

/// Group data wires connected by surrounding CX gates.
///
/// Number wires in program order so that ties do not depend on SSA addresses.
struct InteractionOrder {
  DenseMap<Value, unsigned> number;
  llvm::IntEqClasses groups;

  explicit InteractionOrder(Block& block) {
    unsigned next = 0;
    for (auto op : block.getOps<WireOpInterface>()) {
      for (auto [input, output] :
           llvm::zip_equal(op.getInputQubits(), op.getOutputQubits())) {
        const auto [it, added] = number.try_emplace(input, next);
        if (added) {
          groups.grow(++next);
        }
        const auto id = it->second;
        number.try_emplace(output, id);
      }
      if (auto ctrl = dyn_cast<CtrlOp>(op.getOperation()); isCX(ctrl)) {
        groups.join(number.lookup(ctrl.getInputControl(0)),
                    number.lookup(ctrl.getInputTarget(0)));
      }
    }
    groups.compress();
  }

  [[nodiscard]] auto key(Value wire) const {
    const auto id = number.lookup(wire);
    return std::pair{groups[id], id};
  }
};

/// Match a conjunction on clean ancillas, a Z and its uncomputation.
///
/// Only the sign of the all-ones input changes. This leaves us free to
/// reorder and regroup the controls.
struct PhaseLadder {
  struct Wire {
    Value input;
    Value output;
  };

  SmallVector<Wire> leaves, ancillas;
  SmallVector<std::pair<CtrlOp, CtrlOp>> steps;

  bool read(ZOp phase) {
    if (!phase->getDiscardableAttrs().empty()) {
      return false;
    }
    auto* before = phase->getPrevNode();
    auto* after = phase->getNextNode();
    Wire carry{phase.getQubitIn(), phase.getQubitOut()};
    const DenseSet<Value> restored;
    while (before != nullptr && after != nullptr) {
      auto compute = dyn_cast<CtrlOp>(before);
      auto undo = dyn_cast<CtrlOp>(after);
      if (!isPlainControlledX(compute, 2) || !isPlainControlledX(undo, 2) ||
          !carry.output.hasOneUse() ||
          !llvm::all_of(compute.getResults(),
                        [](Value v) { return v.hasOneUse(); }) ||
          compute.getOutputTarget(0) != carry.input ||
          undo.getInputTarget(0) != carry.output ||
          !llvm::equal(compute.getControlsOut(), undo.getControlsIn()) ||
          !ancillaState(compute.getInputTarget(0), std::nullopt, restored)
               .value_or(false)) {
        break;
      }
      steps.emplace_back(compute, undo);
      ancillas.push_back({compute.getInputTarget(0), undo.getOutputTarget(0)});
      before = before->getPrevNode();
      after = after->getNextNode();
      // Either control can be the preceding carry. Each other control
      // passes directly to the matching inverse, with no intervening use.
      const auto i =
          before != nullptr &&
                  compute.getInputControl(1).getDefiningOp() == before
              ? 1U
              : 0U;
      carry = {compute.getInputControl(i), undo.getOutputControl(i)};
      leaves.push_back(
          {compute.getInputControl(1 - i), undo.getOutputControl(1 - i)});
    }
    if (steps.size() < 3) {
      return false;
    }
    leaves.push_back(carry);
    return true;
  }

  void lower(ZOp phase, const std::optional<InteractionOrder>& order,
             bool sweep, PatternRewriter& rewriter) {
    if (order) {
      llvm::sort(leaves, [&](const Wire& a, const Wire& b) {
        return order->key(a.input) < order->key(b.input);
      });
    }
    std::ranges::reverse(ancillas);
    const auto n = leaves.size();
    if (sweep) {
      std::ranges::reverse(MutableArrayRef<Wire>(leaves).drop_front(n / 2));
    }
    SmallVector<Value> wires;
    for (auto w : leaves) {
      wires.push_back(w.input);
    }
    for (auto w : ancillas) {
      wires.push_back(w.input);
    }
    rewriter.setInsertionPoint(phase);
    const auto loc = phase.getLoc();
    GateEmitter emit(rewriter, loc, wires);
    SmallVector<std::array<size_t, 3>> gates;
    const auto combine = [&](size_t a, size_t b) {
      const size_t t = n + gates.size();
      gates.push_back({a, b, t});
      emit.emitRCCX(a, b, t);
      return t;
    };
    // Sweep towards the middle on paths. Elsewhere independent halves
    // of a balanced tree can execute at the same time.
    const auto reduce = [&](auto&& self, size_t begin, size_t end) -> size_t {
      if (sweep || end - begin == 1) {
        size_t result = begin;
        for (size_t j = begin + 1; j < end; ++j) {
          result = combine(result, j);
        }
        return result;
      }
      const auto mid = begin + (end - begin) / 2;
      const auto left = self(self, begin, mid);
      return combine(left, self(self, mid, end));
    };
    const auto a = reduce(reduce, 0, n / 2);
    const auto b = reduce(reduce, n / 2, n);
    auto cz = CtrlOp::create(rewriter, loc, wires[a], wires[b], [&](Value arg) {
      return ZOp::create(rewriter, loc, arg).getQubitOut();
    });
    wires[a] = cz.getOutputControl(0);
    wires[b] = cz.getOutputTarget(0);
    // Relative phases cancel because CZ does not change any basis bit.
    for (auto [x, y, t] : llvm::reverse(gates)) {
      emit.emitRCCX(x, y, t);
    }

    for (auto [index, wire] : llvm::enumerate(leaves)) {
      rewriter.replaceAllUsesWith(wire.output, wires[index]);
    }
    for (auto [index, wire] : llvm::enumerate(ancillas)) {
      rewriter.replaceAllUsesWith(wire.output, wires[n + index]);
    }
    for (auto step : llvm::reverse(steps)) {
      rewriter.eraseOp(step.second);
    }
    rewriter.eraseOp(phase);
    for (auto step : steps) {
      rewriter.eraseOp(step.first);
    }
  }
};

} // namespace

// Revisit a pair of controls as soon as both are available. Follow the
// shared wire through commuting gates, even when its operand index changes.
OwningOpRef<ModuleOp> reverseControls(ModuleOp moduleOp) {
  OwningOpRef<ModuleOp> candidate;
  auto& block = mqt::getEntryPoint(moduleOp).front();
  // Moving gates invalidates MLIR's order for the whole block. Once we
  // start reversing fans, update only the interval that changed.
  DenseMap<Operation*, size_t> order;
  const auto before = [&](Operation* lhs, Operation* rhs) {
    return order.empty() ? lhs->isBeforeInBlock(rhs)
                         : order.lookup(lhs) < order.lookup(rhs);
  };
  for (auto prior : block.getOps<CtrlOp>()) {
    if (!isPlainControlledX(prior, 2)) {
      continue;
    }
    auto a = prior.getOutputControl(0).use_begin();
    auto b = prior.getOutputControl(1).use_begin();
    auto* first = a->getOwner();
    auto* last = b->getOwner();
    if (first == last || first->getBlock() != &block ||
        last->getBlock() != &block || a->getOperandNumber() >= 2 ||
        b->getOperandNumber() >= 2 ||
        !isPlainControlledX(dyn_cast<CtrlOp>(first), 2) ||
        !isPlainControlledX(dyn_cast<CtrlOp>(last), 2)) {
      continue;
    }
    if (before(last, first)) {
      std::swap(a, b);
      std::swap(first, last);
    }
    // A return starts when both controls come from earlier Toffolis.
    auto other = first->getOperand(1 - a->getOperandNumber());
    if (!isPlainControlledX(other.getDefiningOp<CtrlOp>(), 2)) {
      continue;
    }
    const auto available = [&](Value input) {
      auto* op = input.getDefiningOp();
      return !op || op->getBlock() != &block || before(op, first);
    };
    auto start = first->getResult(a->getOperandNumber());
    auto end = last->getResult(1 - b->getOperandNumber());
    // Meet in the middle. Unrelated wires and late dependencies can
    // otherwise make us retrace a long chain from either end.
    auto left = start;
    Value right = end;
    for (bool backward = true; left != right; backward = !backward) {
      auto gate = backward ? right.getDefiningOp<CtrlOp>()
                           : dyn_cast<CtrlOp>(*left.user_begin());
      if (!isPlainControlledX(gate, 2) || gate->getBlock() != &block ||
          !before(left.getOwner(), gate)) {
        break;
      }
      const auto i = backward ? cast<OpResult>(right).getResultNumber()
                              : left.use_begin()->getOperandNumber();
      if (i >= 2 || !available(gate.getInputControl(1 - i)) ||
          !available(gate.getInputTarget(0))) {
        break;
      }
      if (backward) {
        right = gate.getInputControl(i);
      } else {
        left = gate->getResult(i);
      }
    }
    if (left != right) {
      continue;
    }
    if (!candidate) {
      candidate = forkCircuit(moduleOp);
      for (auto [index, op] : llvm::enumerate(block)) {
        order.try_emplace(&op, index);
      }
    }
    auto index = order.lookup(first);
    auto* after = last->getNextNode();
    end.replaceAllUsesWith(start);
    Value wire = a->get();
    while (end != start) {
      auto* op = end.getOwner();
      auto& input = op->getOpOperand(end.getResultNumber());
      auto previous = cast<OpResult>(input.get());
      op->moveBefore(first);
      input.set(wire);
      wire = end;
      end = previous;
    }
    a->set(wire);
    // The old last gate is now first. Include any intervening operations.
    for (auto* op = last; op != after; op = op->getNextNode()) {
      order[op] = index++;
    }
  }
  return candidate;
}

static void reshapePhaseLadders(Block& block, const CompilerTarget& target,
                                bool sweep, PatternRewriter& rewriter) {
  std::optional<InteractionOrder> order;
  // Process back to front so replacements never invalidate input labels.
  SmallVector<ZOp> phases(block.getOps<ZOp>());
  for (auto phase : llvm::reverse(phases)) {
    PhaseLadder ladder;
    if (!ladder.read(phase) || target.supports(ladder.steps.front().first)) {
      continue;
    }
    if (!order && target.connectivityKind() !=
                      CompilerTarget::Connectivity::Kind::AllToAll) {
      order.emplace(block);
    }
    ladder.lower(phase, order, sweep, rewriter);
  }
}

// A phase on a shared control commutes with the flip. Leave it on the
// wire and look through it only when matching the preceding flip.
static OpResult controlSource(Value wire) {
  while (auto* gate = wire.getDefiningOp()) {
    if (!isDiagonalSingleQubitGate(gate) ||
        !gate->getDiscardableAttrs().empty()) {
      break;
    }
    wire = cast<UnitaryOpInterface>(gate).getInputQubit(0);
  }
  return dyn_cast<OpResult>(wire);
}

// All but one wire must come from the same flip. Two of the first
// two controls and the target therefore identify its defining operation.
static OpResult precedingFlip(CtrlOp gate, CtrlOp last, size_t& varying) {
  const auto k = gate.getNumControls();
  auto first = controlSource(gate.getInputControl(0));
  auto second = controlSource(gate.getInputControl(1));
  auto* prior = first && second && first.getOwner() == second.getOwner()
                    ? first.getOwner()
                    : gate.getInputTarget(0).getDefiningOp();
  auto flip = dyn_cast_if_present<CtrlOp>(prior);
  if (!isPlainControlledX(flip, k) || prior->getBlock() != last->getBlock()) {
    return {};
  }

  // Controls may be permuted. A target must never become a control.
  const auto width = k + 1;
  size_t different = width;
  for (auto [i, wire] : llvm::enumerate(gate.getInputQubits())) {
    auto output = i == k ? dyn_cast<OpResult>(wire) : controlSource(wire);
    if (!output || output.getOwner() != prior) {
      if (different != width || (varying != width && varying != i)) {
        return {};
      }
      different = i;
    } else if ((i == k) != (output.getResultNumber() == k)) {
      return {};
    }
  }
  if (different == width) {
    return {};
  }
  // Linearity leaves one unmatched output. Only delay the flip if that
  // wire stays idle through the end of the run.
  for (auto output : prior->getResults()) {
    auto* user = *output.user_begin();
    if (user->getBlock() == last->getBlock() && last->isBeforeInBlock(user)) {
      varying = different;
      return output;
    }
  }
  return {};
}

// Factoring across intervening gates reschedules interactions. A longer
// run also introduces several new edges between the varying wires.
static bool changesFlipNetwork(ModuleOp moduleOp) {
  for (auto func : moduleOp.getOps<func::FuncOp>()) {
    for (auto& block : func.getBody()) {
      for (auto last : block.getOps<CtrlOp>()) {
        if (!isPlainControlledX(last, 2)) {
          continue;
        }
        size_t varying = 3;
        auto output = precedingFlip(last, last, varying);
        if (!output) {
          continue;
        }
        auto prior = cast<CtrlOp>(output.getOwner());
        varying = output.getResultNumber();
        if (last->getPrevNode() != prior.getOperation() ||
            precedingFlip(prior, last, varying)) {
          return true;
        }
      }
    }
  }
  return false;
}

// Equal controls toggle every target by the same product. With one
// varying control and a shared target, P*b XOR P*c = P*(b XOR c).
static bool factorFlips(CtrlOp last, PatternRewriter& rewriter) {
  const auto k = last.getNumControls();
  if (!isPlainControlledX(last, k) || !isa<func::FuncOp>(last->getParentOp())) {
    return false;
  }
  const auto width = k + 1;
  size_t pivot = width;
  size_t varying = width;
  SmallVector<OpResult, 4> others;
  auto gate = last;
  while (auto output = precedingFlip(gate, last, varying)) {
    if (others.empty()) {
      pivot = varying;
    }
    others.push_back(output);
    gate = cast<CtrlOp>(output.getOwner());
    varying = output.getResultNumber();
  }
  if (others.empty()) {
    return false;
  }

  SmallVector<Value> wires;
  wires.reserve(width + others.size());
  llvm::append_range(wires, last.getInputQubits());
  auto inputs = llvm::map_range(others, [](OpResult output) {
    return output.getOwner()->getOperand(output.getResultNumber());
  });
  llvm::append_range(wires, inputs);
  GateEmitter emit(rewriter, last.getLoc(), wires);
  // Number the varying wires as a binary tree rooted at the last flip.
  const auto link = [&](size_t i) {
    const auto parent = (i - 1) / 2;
    const auto from = parent == 0 ? pivot : parent + k;
    if (pivot == k) {
      emit.cx(from, i + k);
    } else {
      emit.cx(i + k, from);
    }
  };
  auto children = llvm::seq_inclusive<size_t>(1, others.size());
  llvm::for_each(llvm::reverse(children), link);
  if (k == 2) {
    emit.emitTwoControlledXSequence(0, 1, 2);
  } else {
    // Let the existing planner choose the decomposition and ancillas.
    emit.x(llvm::to_vector(llvm::seq(width)));
  }
  llvm::for_each(children, link);
  SmallVector<Value> results;
  for (auto [output, wire] :
       llvm::zip_equal(others, ArrayRef(wires).drop_front(width))) {
    auto* op = output.getOwner();
    results.assign(op->operand_begin(), op->operand_end());
    results[output.getResultNumber()] = wire;
    rewriter.replaceOp(op, results);
  }
  rewriter.replaceOp(last, ArrayRef(wires).take_front(width));
  return true;
}

namespace {

/// Track basis values through diagonal gates and nested reversible updates.
class ToffoliPairs {
  enum class Kind : uint8_t { Standard, Drop, Correction, Relative, Cancel };

  struct Pair {
    CtrlOp first;
    size_t reversed;
    Kind kind;
    // Leading RCCX control or retained CX control at the first gate.
    size_t control;

    [[nodiscard]] bool operator==(const Pair&) const = default;
    [[nodiscard]] bool exactControls() const {
      return kind == Kind::Standard || kind == Kind::Drop;
    }
  };

  struct Bit {
    Value root;
    bool flipped = false;
    [[nodiscard]] Bit operator!() const { return {root, !flipped}; }
    [[nodiscard]] bool operator==(const Bit&) const = default;
  };

  llvm::SmallMapVector<CtrlOp, Pair, 4> pairs_;
  DenseMap<Value, Bit> bits_;
  bool products_;

  // Cache a bit and its polarity while all original SSA values are live.
  Bit bit(Value v) {
    SmallVector<Value> path;
    Bit result{v};
    while (auto op = result.root.getDefiningOp<UnitaryOpInterface>()) {
      if (auto known = bits_.lookup(result.root); known.root) {
        result = known;
        break;
      }
      const auto i = cast<OpResult>(result.root).getResultNumber();
      if (i >= op.getNumControls() && !(isa<RCCXOp>(op) && i < 2) &&
          !isa<RZZOp>(op) && !(products_ && isa<XOp>(op)) &&
          (op.getNumTargets() != 1 || !isDiagonalGate(op))) {
        break;
      }
      path.push_back(result.root);
      result.root = op.getInputForOutput(result.root);
    }
    for (auto wire : llvm::reverse(path)) {
      result.flipped = result.flipped != isa<XOp>(wire.getDefiningOp());
      bits_.try_emplace(wire, result);
    }
    return result;
  }

  // On a = 1, a CX from a flips the bit and a gate controlled by !a is idle.
  Bit onOne(Bit b, Bit a, CtrlOp first = {}) {
    while (auto ctrl = b.root.getDefiningOp<CtrlOp>()) {
      if (!products_ || ctrl.getNumTargets() != 1 || pairs_.contains(ctrl) ||
          (first && (ctrl->getBlock() != first->getBlock() ||
                     ctrl->isBeforeInBlock(first)))) {
        break;
      }
      const bool flip = isCX(ctrl) && bit(ctrl.getInputControl(0)) == a;
      if (!flip && llvm::none_of(ctrl.getControlsIn(),
                                 [&](Value c) { return bit(c) == !a; })) {
        break;
      }
      b.flipped = b.flipped != flip;
      auto in = bit(ctrl.getInputTarget(0));
      b = {in.root, in.flipped != b.flipped};
    }
    return b;
  }

  // On a = 0 the controlled operations disappear and opposite phases
  // cancel. The two CXs on b then cancel too. On a = 1 they implement
  // the original CCXs. Reject any other use of the target.
  Pair exactPair(CtrlOp first, CtrlOp last, size_t reversed) {
    const Pair standard{first, reversed, Kind::Standard, 0};
    Bit common;
    std::optional<double> phase;
    for (WireIterator it(last.getInputTarget(0));
         it.value() != first.getOutputTarget(0); --it) {
      if (auto ctrl = dyn_cast<CtrlOp>(*it)) {
        if (ctrl.getNumControls() != 1 || ctrl.getNumTargets() != 1 ||
            ctrl.getOutputTarget(0) != it.value() ||
            (common.root && bit(ctrl.getInputControl(0)) != common)) {
          return standard;
        }
        common = bit(ctrl.getInputControl(0));
      } else if (isa<POp, RZOp>(*it)) {
        const auto angle = mqt::valueToDouble((*it)->getOperand(1));
        if (!angle || (phase && *phase != -*angle)) {
          return standard;
        }
        phase = phase ? std::nullopt : angle;
      } else {
        return standard;
      }
    }
    for (auto [i, control] : llvm::enumerate(first.getControlsIn())) {
      if (!phase && common == bit(control)) {
        return Pair{first, reversed, Kind::Drop, 1 - i};
      }
    }
    return standard;
  }

  // ab XOR d(a XOR b) = a XOR (a XOR d)(a XOR b). Keep d and the
  // parity available to the middle circuit. The unused a holds a XOR d.
  bool factorParity(CtrlOp first, CtrlOp last, PatternRewriter& rewriter) {
    auto undo = last.getInputControl(0).getDefiningOp<CtrlOp>();
    auto parity = dyn_cast<CtrlOp>(*first.getOutputControl(0).user_begin());
    if (!isPlainControlledX(parity, 1) || !isPlainControlledX(undo, 1) ||
        *first.getOutputControl(1).user_begin() != parity ||
        parity.getOutputControl(0) != undo.getInputControl(0) ||
        last.getInputControl(1).getDefiningOp() != undo) {
      return false;
    }
    auto innerLast = last.getInputTarget(0).getDefiningOp<CtrlOp>();
    auto* found = pairs_.find(innerLast);
    if (found == pairs_.end()) {
      return false;
    }
    auto& pair = found->second;
    auto inner = pair.first;
    if (!inner || !pair.exactControls() ||
        inner.getInputTarget(0) != first.getOutputTarget(0) ||
        innerLast.getOutputTarget(0) != last.getInputTarget(0)) {
      return false;
    }
    const size_t p =
        inner.getInputControl(0) == parity.getOutputTarget(0) ? 0 : 1;
    const auto q = p ^ pair.reversed;
    if (inner.getInputControl(p) != parity.getOutputTarget(0) ||
        innerLast.getOutputControl(q) != undo.getInputTarget(0)) {
      return false;
    }
    pair.first = {};
    rewriter.replaceOp(first, first.getInputQubits());
    rewriter.replaceOp(last, last.getInputQubits());
    auto a = parity.getInputControl(0);
    for (auto op : {inner, innerLast}) {
      const auto i = op == inner ? p : q;
      SmallVector<Value, 4> wires(op.getInputQubits());
      wires.push_back(a);
      rewriter.setInsertionPoint(op);
      GateEmitter emit(rewriter, op.getLoc(), wires);
      if (op == inner) {
        wires[i] = parity.getInputTarget(0);
        emit.cx(3, 2);
        emit.cx(3, i);
        emit.cx(1 - i, 3);
        emit.emitRCCX(3, i, 2);
        a = wires[3];
      } else {
        emit.emitRCCX(3, i, 2);
        emit.cx(1 - i, 3);
        emit.cx(3, i);
        emit.cx(3, 2);
        rewriter.replaceOp(undo, {wires[3], wires[i]});
        rewriter.eraseOp(parity);
      }
      wires.pop_back();
      rewriter.replaceOp(op, wires);
    }
    return true;
  }

  // For a fixed leading control a, the RCCX phase depends on ab and at.
  // Only compare b and t on a = 1. An idle target also permits a single
  // complemented factor, leaving the other as a CX control.
  std::optional<Pair> match(CtrlOp last, size_t j, bool flipA) {
    auto t = bit(last.getInputTarget(0));
    auto a = bit(last.getInputControl(j));
    a.flipped = a.flipped != flipA;
    auto target = !flipA && last.getNumControls() == 2 ? onOne(t, a) : t;
    auto first = target.root.getDefiningOp<CtrlOp>();
    if (target.flipped || !isControlledX(first) ||
        first.getNumControls() != last.getNumControls() ||
        first->getBlock() != last->getBlock() || pairs_.contains(first) ||
        first.getOutputTarget(0) != target.root) {
      return {};
    }
    auto controls = first.getControlsIn();
    auto common = llvm::find_if(controls, [&](Value c) { return bit(c) == a; });
    if (common == controls.end()) {
      return {};
    }
    // A CX pair only restores a bit for an enclosing Toffoli.
    if (last.getNumControls() == 1) {
      restore(first, last);
      return {};
    }
    const auto i = static_cast<size_t>(common - controls.begin());
    auto b = bit(first.getInputControl(1 - i));
    auto end = bit(last.getInputControl(1 - j));
    auto after = onOne(end, a, first);
    const bool idle =
        products_ && first.getOutputTarget(0) == last.getInputTarget(0);
    const auto flips = static_cast<unsigned>(flipA) +
                       static_cast<unsigned>(b.flipped != after.flipped);
    if (b.root != after.root || flips > (idle ? 1U : 0U)) {
      return {};
    }
    // Only unconditional restoration can justify an enclosing pair.
    if (flips == 0 && target == t) {
      restore(first, last);
    }
    if (idle) {
      const auto kind = flips == 0 ? Kind::Cancel : Kind::Correction;
      return Pair{first, i ^ j, kind, flipA ? 1 - i : i};
    }
    if (b != end || target != t) {
      return Pair{first, i ^ j, Kind::Relative, i};
    }
    return exactPair(first, last, i ^ j);
  }

  void restore(CtrlOp first, CtrlOp last) {
    bits_.try_emplace(last.getOutputTarget(0), bit(first.getInputTarget(0)));
  }

public:
  explicit ToffoliPairs(bool products) : products_(products) {}
  [[nodiscard]] bool samePairs(const ToffoliPairs& other) const {
    return llvm::equal(pairs_, other.pairs_);
  }

  void visit(CtrlOp last, const CompilerTarget* target, StaticSites* sites) {
    if (!isControlledX(last) || mayBeGraphRegion(*last->getParentRegion())) {
      return;
    }
    constexpr std::array orders{
        std::pair{0U, false},
        std::pair{1U, false},
        std::pair{0U, true},
        std::pair{1U, true},
    };
    const auto count =
        products_ && last.getNumControls() == 2 ? orders.size() : 1;
    std::optional<Pair> pair;
    for (size_t k = 0; k < count && !pair; ++k) {
      auto [j, flip] = orders[k];
      pair = match(last, j, flip);
    }
    if (pair && !isWithinTargetNativeUnitary(pair->first, target, sites) &&
        !isWithinTargetNativeUnitary(last, target, sites)) {
      pairs_.try_emplace(last, *pair);
    }
  }

  // Lower the pairings already proven on the input, before a competing
  // grouping can rewrite the controls that established them.
  ModuleOp lowerCopy(ModuleOp input, PatternRewriter& rewriter) {
    IRMapping copy;
    auto module = cast<ModuleOp>(input->clone(copy));
    for (auto [last, pair] : pairs_.takeVector()) {
      pair.first = cast<CtrlOp>(copy.lookup(pair.first.getOperation()));
      pairs_.try_emplace(cast<CtrlOp>(copy.lookup(last.getOperation())), pair);
    }
    lower(rewriter);
    return module;
  }

  void lower(PatternRewriter& rewriter) {
    // Match outside in before replacing the operations that prove a parity.
    while (!pairs_.empty()) {
      auto [last, pair] = pairs_.back();
      pairs_.pop_back();
      auto first = pair.first;
      if (!first ||
          (pair.exactControls() && factorParity(first, last, rewriter))) {
        continue;
      }
      // CCX · Z(target) · CCX = CZ(controls) · Z(target).
      auto z = last.getInputTarget(0).getDefiningOp<ZOp>();
      if (z && z.getQubitIn() == first.getOutputTarget(0)) {
        rewriter.replaceOp(first, first.getInputQubits());
        rewriter.setInsertionPoint(last);
        const auto loc = last.getLoc();
        auto cz = CtrlOp::create(
            rewriter, loc, last.getInputControl(0), last.getInputControl(1),
            [&](Value arg) {
              return ZOp::create(rewriter, loc, arg).getQubitOut();
            });
        rewriter.replaceOp(last, {
                                     cz.getOutputControl(0),
                                     cz.getOutputTarget(0),
                                     z.getQubitOut(),
                                 });
        continue;
      }
      // RCCX differs from CCX by a diagonal phase. Use the same control
      // order at both ends so the phases cancel on every basis input.
      for (auto op : {first, last}) {
        const auto i = pair.control ^ (op == last ? pair.reversed : 0);
        rewriter.setInsertionPoint(op);
        SmallVector<Value, 3> wires(op.getInputQubits());
        GateEmitter emit(rewriter, op.getLoc(), wires);
        if (pair.kind == Kind::Standard || pair.kind == Kind::Relative) {
          emit.emitRCCX(i, 1 - i, 2);
        } else if (pair.kind == Kind::Drop ||
                   (pair.kind == Kind::Correction && op == last)) {
          emit.cx(i, 2);
        }
        rewriter.replaceOp(op, wires);
      }
    }
  }
};

struct ControlSelection {
  uint64_t minQubits;
  uint64_t minControls;
  bool factor = false;

  [[nodiscard]] bool includes(CtrlOp op) const {
    return op.getNumQubits() >= minQubits && op.getNumControls() >= minControls;
  }
};

template <typename ModifierOp>
struct UnrollControlledModifier final : OpRewritePattern<ModifierOp> {
  UnrollControlledModifier(MLIRContext* context, ControlSelection selection,
                           const CompilerTarget* target,
                           StaticSites* staticSites)
      : OpRewritePattern<ModifierOp>(context), selection_(selection),
        target_(target), staticSites_(staticSites) {}

  LogicalResult matchAndRewrite(ModifierOp op,
                                PatternRewriter& rewriter) const override {
    auto control = dyn_cast<CtrlOp>(op.getOperation());
    if (!control) {
      control = op->template getParentOfType<CtrlOp>();
    }
    if (!control || !selection_.includes(control) ||
        isWithinTargetNativeUnitary(op, target_, staticSites_)) {
      return failure();
    }
    return mqt::unrollModifier(op, rewriter);
  }

private:
  ControlSelection selection_;
  const CompilerTarget* target_;
  StaticSites* staticSites_;
};

struct DecomposeControlledGatePattern final : OpRewritePattern<CtrlOp> {
  explicit DecomposeControlledGatePattern(MLIRContext* context,
                                          ControlSelection selection,
                                          const CompilerTarget* target,
                                          StaticSites* staticSites)
      : OpRewritePattern<CtrlOp>(context), selection_(selection),
        target_(target), staticSites_(staticSites) {}

  LogicalResult matchAndRewrite(CtrlOp op,
                                PatternRewriter& rewriter) const override {
    if (!selection_.includes(op)) {
      return failure();
    }
    if (isWithinTargetNativeUnitary(op, target_, staticSites_)) {
      return failure();
    }

    if (selection_.factor && op.getNumControls() == 2 &&
        factorFlips(op, rewriter)) {
      return success();
    }
    const auto numControls = op.getNumControls();
    auto inner = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
    if (!inner) {
      return mqt::unrollModifier(op, rewriter);
    }

    // CX(a,b) maps b to a control for X or RX on a, which exchanges |01> and
    // |10>. XX-YY acts on |00> and |11> instead. Only the middle gate needs the
    // controls.
    if (isa<SWAPOp, iSWAPOp, XXPlusYYOp, XXMinusYYOp>(inner.getOperation())) {
      const auto a = targetIndex(op, inner, 0);
      const auto b = targetIndex(op, inner, 1);
      const bool minus = isa<XXMinusYYOp>(inner.getOperation());
      mqt::hoistSupportingOpsBefore(*op.getBody(), inner.getOperation(), op,
                                    rewriter);
      rewriter.setInsertionPoint(op);
      mqt::FloatParameter theta(-K_PI);
      mqt::FloatParameter beta(0.);
      if (inner.getNumParams() == 2) {
        theta = mqt::foldParameter(inner.getParameter(0));
        beta = mqt::scaleParameter(rewriter, op.getLoc(), inner.getParameter(1),
                                   minus ? -1. : 1.);
      }
      const bool rotated = mqt::parameterToConstantDouble(beta) != 0.;
      SmallVector<Value> wires(op.getInputQubits());
      GateEmitter emitter(rewriter, op.getLoc(), wires);
      auto controlled = llvm::to_vector(llvm::seq(numControls));
      controlled.append({b, a});
      if (minus) {
        emitter.x(b);
      }
      if (rotated) {
        emitter.rz(a, beta);
      }
      emitter.cx(a, b);
      if (isa<SWAPOp>(inner.getOperation())) {
        emitter.x(controlled);
      } else {
        emitter.rx(controlled, theta);
      }
      emitter.cx(a, b);
      if (rotated) {
        emitter.rz(a, mqt::scaleParameter(rewriter, op.getLoc(), beta, -1.));
      }
      if (minus) {
        emitter.x(b);
      }
      rewriter.replaceOp(op, wires);
      return success();
    }

    if (op.getNumTargets() == 2 &&
        isa<RXXOp, RYYOp, RZXOp, RZZOp>(inner.getOperation())) {
      const auto axes = getPauliAxes(inner.getOperation());
      const std::array targets{
          targetIndex(op, inner, 0),
          targetIndex(op, inner, 1),
      };
      mqt::hoistSupportingOpsBefore(*op.getBody(), inner.getOperation(), op,
                                    rewriter);
      rewriter.setInsertionPoint(op);
      const auto theta = mqt::foldParameter(inner.getParameters()[0]);
      SmallVector<Value> wires(op.getInputQubits());
      GateEmitter emitter(rewriter, op.getLoc(), wires);
      // Map both Pauli axes to Z, then compute parity on the second target.
      for (const auto [target, axis] : llvm::zip_equal(targets, axes)) {
        if (axis == mqt::PauliAxis::Y) {
          wires[target] = SdgOp::create(rewriter, op.getLoc(), wires[target])
                              .getOutputQubit(0);
        }
        if (axis != mqt::PauliAxis::Z) {
          emitter.h(target);
        }
      }
      emitter.cx(targets[0], targets[1]);
      auto rotation = CtrlOp::create(
          rewriter, op.getLoc(), ValueRange(wires).take_front(numControls),
          wires[targets[1]], [&](Value target) {
            return RZOp::create(rewriter, op.getLoc(), target, theta)
                .getOutputQubit(0);
          });
      std::ranges::copy(rotation.getOutputControls(), wires.begin());
      wires[targets[1]] = rotation.getOutputTarget(0);
      emitter.cx(targets[0], targets[1]);
      for (const auto [target, axis] : llvm::zip_equal(targets, axes)) {
        if (axis != mqt::PauliAxis::Z) {
          emitter.h(target);
        }
        if (axis == mqt::PauliAxis::Y) {
          wires[target] = SOp::create(rewriter, op.getLoc(), wires[target])
                              .getOutputQubit(0);
        }
      }
      rewriter.replaceOp(op, wires);
      return success();
    }

    if (isa<DCXOp, ECROp>(inner.getOperation())) {
      const auto a = targetIndex(op, inner, 0);
      const auto b = targetIndex(op, inner, 1);
      rewriter.setInsertionPoint(op);
      SmallVector<Value> wires(op.getInputQubits());
      GateEmitter emitter(rewriter, op.getLoc(), wires);
      auto controlled = llvm::to_vector(llvm::seq(numControls));
      if (isa<DCXOp>(inner.getOperation())) {
        controlled.append({a, b});
        emitter.x(controlled);
        std::swap(controlled[numControls], controlled[numControls + 1]);
        emitter.x(controlled);
      } else {
        // ECR = V† · X(a) · V with V = T(a) · CX(b,a) · H(b).
        controlled.push_back(a);
        emitter.h(b);
        emitter.cx(b, a);
        emitter.t(a);
        emitter.x(controlled);
        emitter.tdg(a);
        emitter.cx(b, a);
        emitter.h(b);
      }
      rewriter.replaceOp(op, wires);
      return success();
    }

    if (op.getNumTargets() != 1) {
      return failure();
    }
    if (isa<ROp, UOp, U2Op>(inner.getOperation())) {
      mqt::hoistSupportingOpsBefore(*op.getBody(), inner.getOperation(), op,
                                    rewriter);
      rewriter.setInsertionPoint(op);
      auto loc = op.getLoc();
      const auto [theta, phi, lambda, phase] =
          *decomposition::zyzAnglesFromOperation(rewriter, loc, inner);
      // U = exp(i phase) A X B X C, with A B C = I. Only the two X
      // gates need controls. The scalar phase acts on the controls.
      const auto half = mqt::scaleParameter(rewriter, loc, theta, 0.5);
      const auto negativePhase = mqt::scaleParameter(rewriter, loc, phase, -1.);
      SmallVector<Value> wires(op.getInputQubits());
      GateEmitter emitter(rewriter, loc, wires);
      const auto indices = llvm::to_vector(llvm::seq(numControls + 1));
      emitter.rz(numControls, decomposition::addRotationParameters(
                                  rewriter, loc, lambda, negativePhase));
      emitter.x(indices);
      if (mqt::parameterToConstantDouble(phase) != 0.) {
        emitter.p(ArrayRef(indices).drop_back(), phase);
        emitter.rz(numControls, negativePhase);
      }
      emitter.ry(numControls, mqt::scaleParameter(rewriter, loc, half, -1.));
      emitter.x(indices);
      emitter.ry(numControls, half);
      emitter.rz(numControls, phi);
      rewriter.replaceOp(op, wires);
      return success();
    }
    if (isa<HOp>(inner.getOperation())) {
      // H = RY(-π/4) X RY(π/4). Only the X needs controls.
      SmallVector<Value> wires(op.getInputQubits());
      GateEmitter emitter(rewriter, op.getLoc(), wires);
      emitter.ry(numControls, K_PI / 4);
      emitter.x(llvm::to_vector(llvm::seq(numControls + 1)));
      emitter.ry(numControls, -K_PI / 4);
      rewriter.replaceOp(op, wires);
      return success();
    }
    if (isa<YOp>(inner.getOperation())) {
      // Y = S X S†; the new MCX reuses this pass's width selection.
      rewriter.setInsertionPoint(op);
      auto loc = op.getLoc();
      auto target =
          SdgOp::create(rewriter, loc, op.getInputTarget(0)).getOutputQubit(0);
      auto mcx = CtrlOp::create(
          rewriter, loc, op.getControlsIn(), target, [&](Value targetArg) {
            return XOp::create(rewriter, loc, targetArg).getOutputQubit(0);
          });
      SmallVector<Value> results(mcx.getOutputControls());
      results.push_back(
          SOp::create(rewriter, loc, mcx.getOutputTarget(0)).getOutputQubit(0));
      rewriter.replaceOp(op, results);
      return success();
    }
    if (auto angle = controlledAngle(inner)) {
      // Preserve region-local symbolic angles before replacing their owner.
      mqt::hoistSupportingOpsBefore(*op.getBody(), inner.getOperation(), op,
                                    rewriter);
      rewriter.setInsertionPoint(op);
      SmallVector<Value> wires(op.getControlsIn());
      wires.push_back(op.getInputTarget(0));
      GateEmitter emitter(rewriter, op.getLoc(), wires);
      lowerPlan(emitter, planControlledAngle(rewriter, op.getLoc(), *angle,
                                             numControls, inner));
      rewriter.replaceOp(op, wires);
      return success();
    }
    if (!isa<XOp, ZOp, POp>(inner.getOperation())) {
      return failure();
    }
    // P(±π) is Z, including the conditional scalar phase.
    const auto gate = isa<XOp>(inner.getOperation()) ? ControlledTarget::X
                                                     : ControlledTarget::Z;
    rewriter.setInsertionPoint(op);
    rewriter.replaceOp(
        op, synthesizeControlledPauli(rewriter, op.getLoc(), op.getControlsIn(),
                                      op.getInputTarget(0), gate));
    return success();
  }

private:
  ControlSelection selection_;
  const CompilerTarget* target_;
  StaticSites* staticSites_;
};

struct DecomposeRCCXPattern final : OpRewritePattern<RCCXOp> {
  explicit DecomposeRCCXPattern(MLIRContext* context,
                                const CompilerTarget* target,
                                StaticSites* staticSites)
      : OpRewritePattern<RCCXOp>(context), target_(target),
        staticSites_(staticSites) {}

  LogicalResult matchAndRewrite(RCCXOp op,
                                PatternRewriter& rewriter) const override {
    if (isWithinTargetNativeUnitary(op, target_, staticSites_)) {
      return failure();
    }
    rewriter.setInsertionPoint(op);
    rewriter.replaceOp(
        op, synthesizeRCCX(rewriter, op.getLoc(), op.getInputQubit(0),
                           op.getInputQubit(1), op.getInputQubit(2)));
    return success();
  }

private:
  const CompilerTarget* target_;
  StaticSites* staticSites_;
};

} // namespace

/// Reuse clean ancillas across gates and loop iterations.
static LogicalResult supplyAncillas(ModuleOp moduleOp, ArrayRef<CtrlOp> gates,
                                    size_t capacity, size_t available,
                                    PatternRewriter& rewriter,
                                    DenseSet<Value>& restoredZeros) {
  auto width = moduleOp->getAttrOfType<IntegerAttr>(mqt::kSourceQubitCountAttr);
  if (!width || width.getInt() < 0 ||
      std::cmp_greater_equal(width.getInt(), capacity)) {
    return success();
  }
  available =
      std::min(available, capacity - static_cast<size_t>(width.getInt()));
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !entry.getBody().hasOneBlock()) {
    return success();
  }
  DenseSet<Operation*> carriers;
  size_t count = 0;
  AncillaSearch search;
  for (auto gate : gates) {
    auto* parent = gate->getParentOp();
    while (isa<scf::ForOp, scf::WhileOp, IfOp, IndexSwitchOp>(parent)) {
      parent = parent->getParentOp();
    }
    if (parent != entry) {
      continue;
    }
    const auto angle = controlledAngle(
        mqt::getSoleBodyUnitary<UnitaryOpInterface>(*gate.getBody()));
    const size_t limit =
        gate.getNumQubits() - (angle && angle->rotation ? 4 : 3);
    if (limit == 0) {
      continue;
    }
    size_t clean = 0;
    if (std::cmp_less(gate.getNumQubits(), width.getInt())) {
      clean = llvm::count_if(findAncillas(gate, limit, restoredZeros, search),
                             [](const BorrowedAncilla& a) { return a.clean; });
    }
    // A partial ladder helps rotations. A balanced MCX needs only one zero.
    size_t needed = limit - clean;
    if (needed > available) {
      needed = angle ? available : static_cast<size_t>(clean == 0);
    }
    if (needed == 0) {
      continue;
    }
    count = std::max(count, needed);
    for (auto* op = gate->getParentOp(); op != entry; op = op->getParentOp()) {
      if (!carriers.insert(op).second) {
        break;
      }
    }
  }
  if (count == 0) {
    return success();
  }
  // Extend the circuit permutation without adding logical inputs.
  auto layout = mqt::getCircuitLayout(moduleOp, width.getInt());
  int64_t next = width.getInt();
  if (failed(layout) ||
      failed(layout->place(std::vector<int64_t>(next + count, -1)))) {
    return failure();
  }
  moduleOp->setAttr(mqt::kLayoutAttr, layout->toAttr(moduleOp.getContext()));
  SmallVector<Value> wires;
  rewriter.setInsertionPointToStart(&entry.front());
  for (size_t i = 0; i < count; ++i) {
    auto alloc = AllocOp::create(rewriter, entry.getLoc());
    alloc->setAttr(mqt::kSourceQubitIndicesAttr,
                   rewriter.getDenseI64ArrayAttr({next++}));
    wires.push_back(alloc);
  }
  moduleOp->setAttr(mqt::kSourceQubitCountAttr,
                    rewriter.getI64IntegerAttr(next));
  rewriter.setInsertionPoint(entry.front().getTerminator());
  for (auto wire : wires) {
    SinkOp::create(rewriter, entry.getLoc(), wire);
  }
  const auto thread = [&](auto&& self, Block& block,
                          ValueRange inputs) -> void {
    for (auto& op : llvm::make_early_inc_range(block)) {
      if (!carriers.contains(&op)) {
        continue;
      }
      auto* replacement = extendControlFlow(&op, inputs, rewriter);
      inputs = replacement->getResults().take_back(count);
      restoredZeros.insert_range(inputs);
      for (auto& region : replacement->getRegions()) {
        auto args = region.front().getArguments().take_back(count);
        restoredZeros.insert_range(args);
        self(self, region.front(), args);
      }
    }
  };
  thread(thread, entry.front(), wires);
  return success();
}

namespace {
struct DecomposeMultiControlled final
    : impl::DecomposeMultiControlledBase<DecomposeMultiControlled> {
  using DecomposeMultiControlledBase::DecomposeMultiControlledBase;

protected:
  void runOnOperation() override {
    if (minQubits < 3) {
      getOperation().emitError()
          << "decompose-multi-controlled requires min-qubits >= 3";
      signalPassFailure();
      return;
    }

    ControlSelection selection{
        .minQubits = minQubits,
        .minControls = minControls,
    };
    const auto* target =
        useTarget ? getAnalysis<TargetEnvironmentAnalysis>().requireTarget()
                  : nullptr;
    if (useTarget && target == nullptr) {
      return signalPassFailure();
    }

    SmallVector<Operation*> composites;
    bool planControls = false;
    bool seenControl = false;
    bool wideFlips = false;
    bool hasStatic = false;
    // Keep unused slots removable when allocations exceed device capacity.
    const bool constrained =
        target != nullptr && target->hasDeviceConstraints();
    size_t available = constrained ? target->numSites() : 0;
    bool fits = true;
    getOperation().walk([&](Operation* op) {
      hasStatic |= isa<StaticOp>(op);
      if (constrained && fits && isa<AllocOp, qtensor::AllocOp>(op)) {
        auto tensor = dyn_cast<qtensor::AllocOp>(op);
        const auto size = tensor ? getConstantIntValue(tensor.getSize()) : 1;
        fits = size && *size >= 0 && std::cmp_less_equal(*size, available);
        if (fits) {
          available -= static_cast<size_t>(*size);
        }
      }
      // Three-qubit gates can only benefit from planning in pairs.
      if (auto ctrl = dyn_cast<CtrlOp>(op); ctrl && selection.includes(ctrl)) {
        if (ctrl.getNumTargets() > 1 &&
            !mqt::getSoleBodyUnitary<UnitaryOpInterface>(*ctrl.getBody())) {
          composites.push_back(ctrl);
          planControls = true;
          wideFlips |= ctrl.getNumQubits() > 3;
        }
        planControls |= seenControl || ctrl.getNumQubits() > 3;
        seenControl = true;
        wideFlips |= ctrl.getNumControls() > 2 && isControlledX(ctrl);
      }
    });
    const bool routed =
        target != nullptr && target->connectivityKind() !=
                                 CompilerTarget::Connectivity::Kind::AllToAll;
    const auto* nativeTarget = routed && !hasStatic ? nullptr : target;

    StaticSites staticSites;
    const bool traceStaticSites =
        hasStatic && nativeTarget != nullptr &&
        llvm::any_of(nativeTarget->operations(), [&](const auto& capability) {
          return !capability.siteTuples().empty() &&
                 capability.arity().value() >= minQubits;
        });
    auto* sites = traceStaticSites ? &staticSites : nullptr;
    // Plan with the effective controls before decomposition introduces
    // auxiliary gates. Leave single-target runs intact for fusion.
    if (!composites.empty()) {
      RewritePatternSet patterns(&getContext());
      patterns.add<UnrollControlledModifier<CtrlOp>>(&getContext(), selection,
                                                     nativeTarget, sites);
      CtrlOp::getOptimizationPatterns(patterns, &getContext());
      auto config = mqt::localRewriteConfig();
      config.setListener(sites);
      config.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
      if (failed(applyOpPatternsGreedily(composites, std::move(patterns),
                                         config))) {
        return signalPassFailure();
      }
    }
    // A CX tree may require new edges between the varying wires.
    const bool factor =
        planControls && (target == nullptr ||
                         (!hasStatic && target->hasUniformOperationSupport() &&
                          !target->synthesisEntanglers().empty()));
    // Borrowing on fixed sites could add edges that cannot be routed.
    if (planControls && fits && !(routed && hasStatic)) {
      PatternRewriter rewriter(&getContext());
      if (target != nullptr && !hasStatic && minQubits == 3 &&
          minControls <= 2) {
        if (const auto basis = target->synthesisBasis();
            basis && basis->entangler) {
          const bool sweep = routed && target->maxDegree() <= 2;
          for (auto func : getOperation().getOps<func::FuncOp>()) {
            for (auto& block : func.getBody()) {
              reshapePhaseLadders(block, *target, sweep, rewriter);
            }
          }
        }
      }
      // Factor wide flips before collecting operations for ancilla planning.
      // Keep the iterator on the successor, which survives the rewrite.
      if (factor && wideFlips) {
        for (auto func : getOperation().getOps<func::FuncOp>()) {
          for (auto& block : func.getBody()) {
            for (auto& next : llvm::reverse(block)) {
              auto op = dyn_cast_if_present<CtrlOp>(next.getPrevNode());
              if (op && op.getNumControls() > 2 && selection.includes(op) &&
                  (target == nullptr || !target->supports(op.getOperation()))) {
                rewriter.setInsertionPoint(op);
                factorFlips(op, rewriter);
              }
            }
          }
        }
      }
      SmallVector<CtrlOp> candidates;
      const bool compare = alternative != nullptr && !*alternative;
      ToffoliPairs pairs(alternative == nullptr), products(true);
      getOperation().walk([&](CtrlOp op) {
        if (op.getNumQubits() <= 3) {
          if (minQubits == 3 && minControls <= 2) {
            pairs.visit(op, nativeTarget, sites);
            if (compare) {
              products.visit(op, nativeTarget, sites);
            }
          }
          return;
        }
        if (!selection.includes(op) ||
            (constrained && op.getNumQubits() >= target->numSites())) {
          return;
        }
        auto inner = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
        if (inner &&
            ((op.getNumTargets() == 1 &&
              isa<XOp, YOp, ZOp, SOp, SdgOp, TOp, TdgOp, SXOp, SXdgOp, POp,
                  RXOp, RYOp, RZOp>(inner.getOperation())) ||
             (op.getNumTargets() == 2 && isa<SWAPOp>(inner.getOperation()))) &&
            !isWithinTargetNativeUnitary(op, nativeTarget, sites)) {
          candidates.push_back(op);
        }
      });
      rewriter.setListener(sites);
      // Keep the ordinary routing search intact when products expose a
      // different pairing.
      if (compare && !products.samePairs(pairs)) {
        *alternative = products.lowerCopy(getOperation(), rewriter);
      }
      pairs.lower(rewriter);
      // These proofs remain valid only during this input-gate sweep. Discard
      // them before greedy rewriting can erase or recycle the SSA values.
      DenseSet<Value> restoredZeros;
      if (available != 0 && routed && !candidates.empty() &&
          failed(supplyAncillas(getOperation(), candidates, target->numSites(),
                                available, rewriter, restoredZeros))) {
        return signalPassFailure();
      }
      AncillaSearch search;
      for (auto op : candidates) {
        rewriter.setInsertionPoint(op);
        auto inner = mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody());
        std::ignore =
            synthesizeWithAncillas(op, inner, rewriter, restoredZeros, search);
      }
    }
    RewritePatternSet patterns(&getContext());
    selection.factor = factor && (target == nullptr ||
                                  (!target->supportsOperation("ccx", 3, 0) &&
                                   !target->supportsOperation("x", 3, 0)));
    if (selection.factor && flips != nullptr && !*flips && routed &&
        changesFlipNetwork(getOperation())) {
      // Preserve the original pairing through the full routing search.
      // Route the factored version separately and compare native costs.
      *flips = getOperation().clone();
      selection.factor = false;
    }
    patterns
        .add<DecomposeControlledGatePattern, UnrollControlledModifier<InvOp>,
             UnrollControlledModifier<PowOp>>(&getContext(), selection,
                                              nativeTarget, sites);
    if (minQubits <= RCCXOp::getNumQubits() && minControls <= 2) {
      patterns.add<DecomposeRCCXPattern>(&getContext(), nativeTarget, sites);
    }
    CtrlOp::getLoweringPatterns(patterns, &getContext());
    InvOp::getLoweringPatterns(patterns, &getContext());
    PowOp::getLoweringPatterns(patterns, &getContext());
    // A reset on the first access to a fresh tensor slot is redundant.
    // Leaving it in the stream can constrain the router's ready layer.
    qtensor::AllocOp::getCanonicalizationPatterns(patterns, &getContext());
    // Borrowing can introduce inserts before later extracts. Restore the
    // flat tensor access form required by placement and routing.
    qtensor::ExtractOp::getCanonicalizationPatterns(patterns, &getContext());
    qtensor::InsertOp::getCanonicalizationPatterns(patterns, &getContext());

    auto config = mqt::localRewriteConfig();
    config.setListener(sites);
    // A rewrite can clone entire modifier bodies. Revisit the live regions
    // until the new gates and any tensor accesses have been simplified.
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config))) {
      signalPassFailure();
    }
  }

public:
  OwningOpRef<ModuleOp>* alternative = nullptr;
  OwningOpRef<ModuleOp>* flips = nullptr;
};

} // namespace

std::unique_ptr<Pass>
createDecomposeMultiControlledForRouting(OwningOpRef<ModuleOp>& alternative) {
  return createDecomposeMultiControlledForRouting(&alternative, nullptr);
}

std::unique_ptr<Pass>
createDecomposeMultiControlledForRouting(OwningOpRef<ModuleOp>* pairing,
                                         OwningOpRef<ModuleOp>* flips) {
  auto pass = std::make_unique<DecomposeMultiControlled>(
      DecomposeMultiControlledOptions{.useTarget = true});
  pass->alternative = pairing;
  pass->flips = flips;
  return pass;
}

} // namespace mlir::qco
