/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Support/Pauli.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace mlir::qco {
namespace {

using Axis = mqt::PauliAxis;

enum class LocalGate : uint8_t { Id, H, SX, SXdg, Z, S, Sdg };
using Basis = std::array<LocalGate, 2>;

/// A nonidentity factor of one Pauli word. The next occurrence is linked
/// only when the two rotations are consecutive users of this wire.
struct Factor {
  size_t term;
  size_t slot;
  Axis axis;
  Factor* next = nullptr;
};

struct Frame {
  size_t control;
  size_t target;
  Basis controlBasis;
  Basis targetBasis;
};

struct Rotation {
  RZOp angle;
  SmallVector<OpOperand*> inputs;
  SmallVector<Value> outputs;
  SmallVector<Operation*> remove;
  SmallVector<Factor> factors;
  SmallVector<Frame> start;
  SmallVector<Frame> stop;
};

} // namespace

// Match CX ladders growing outward from the rotation. The matching
// control and target uses certify the entire inverse network. A boundary
// CX or Hadamard can belong to just one rotation.
static bool readRotation(Rotation& row, size_t index,
                         DenseSet<Operation*>& claimed) {
  auto* left = row.angle->getPrevNode();
  if (isa_and_nonnull<arith::ConstantOp>(left)) {
    left = left->getPrevNode();
  }
  auto* right = row.angle->getNextNode();
  Value before = row.angle.getQubitIn();
  Value after = row.angle.getQubitOut();
  SmallVector<Operation*> preBasis;
  SmallVector<Operation*> forward;
  SmallVector<Operation*> backward;
  while (left != nullptr && right != nullptr && before.hasOneUse() &&
         after.hasOneUse()) {
    auto cx = dyn_cast<CtrlOp>(left);
    auto undo = dyn_cast<CtrlOp>(right);
    if (claimed.contains(left) || !isCX(cx) || !isCX(undo) ||
        cx.getOutputTarget(0) != before || undo.getInputTarget(0) != after ||
        cx.getOutputControl(0) != undo.getInputControl(0) ||
        !cx.getOutputControl(0).hasOneUse()) {
      break;
    }
    forward.push_back(left);
    backward.push_back(right);
    row.inputs.push_back(&left->getOpOperand(1));
    row.outputs.push_back(undo.getOutputTarget(0));
    before = cx.getInputControl(0);
    after = undo.getOutputControl(0);
    left = left->getPrevNode();
    right = right->getNextNode();
  }
  if (forward.empty()) {
    return false;
  }
  row.inputs.push_back(&forward.back()->getOpOperand(0));
  row.outputs.push_back(after);
  std::ranges::reverse(row.inputs);
  std::ranges::reverse(row.outputs);
  for (auto [slot, input, output] : llvm::enumerate(row.inputs, row.outputs)) {
    if (!input->get().hasOneUse() || !output.hasOneUse()) {
      return false;
    }
    auto* a = input->get().getDefiningOp();
    auto* b = *output.getUsers().begin();
    Axis axis = Axis::Z;
    if (a != nullptr && a->getBlock() == row.angle->getBlock() &&
        b->getBlock() == row.angle->getBlock() && !claimed.contains(a)) {
      if (isa<HOp>(a) && isa<HOp>(b)) {
        axis = Axis::X;
      } else if (isa<SXOp>(a) && isa<SXdgOp>(b)) {
        axis = Axis::Y;
      }
      if (axis != Axis::Z) {
        preBasis.push_back(a);
        row.remove.push_back(b);
        input = &a->getOpOperand(0);
        output = b->getResult(0);
      }
    }
    row.factors.push_back({index, slot, axis});
  }
  claimed.insert(row.remove.begin(), row.remove.end());
  claimed.insert(backward.begin(), backward.end());
  // Erase users before definitions after the RZ and outputs are rewired.
  row.remove.append(backward.rbegin(), backward.rend());
  row.remove.append(forward);
  row.remove.append(preBasis);
  return true;
}

// Conjugate the first axis to +Z. Send a distinct second axis to +X
// when both qubits vary, or to +Y when only the CNOT target varies.
// The signs matter because the RZ angle is left untouched.
static Basis basis(Axis a, Axis b = Axis::I, bool both = false) {
  using enum LocalGate;
  if (b == Axis::I || b == a) {
    if (a == Axis::X) {
      return {H};
    }
    if (a == Axis::Y) {
      return {SX};
    }
    return {};
  }
  if (a == Axis::X) {
    if (b == Axis::Y) {
      return {H, both ? S : Z};
    }
    return {H, both ? Id : S};
  }
  if (a == Axis::Y) {
    if (b == Axis::X) {
      return both ? Basis{SX} : Basis{H, SXdg};
    }
    return both ? Basis{H, SXdg} : Basis{SX, Z};
  }
  if (b == Axis::X) {
    return {both ? Id : S};
  }
  return {both ? Sdg : Id};
}

static Value changeBasis(OpBuilder& builder, Location loc, Value q, Basis gates,
                         bool inverse) {
  using enum LocalGate;
  if (inverse) {
    std::ranges::reverse(gates);
  }
  for (const auto gate : gates) {
    switch (gate) {
    case Id:
      break;
    case H:
      q = HOp::create(builder, loc, q).getQubitOut();
      break;
    case Z:
      q = ZOp::create(builder, loc, q).getQubitOut();
      break;
    case SX:
    case SXdg:
      q = (gate == SX) != inverse
              ? SXOp::create(builder, loc, q).getQubitOut()
              : SXdgOp::create(builder, loc, q).getQubitOut();
      break;
    case S:
    case Sdg:
      q = (gate == S) != inverse ? SOp::create(builder, loc, q).getQubitOut()
                                 : SdgOp::create(builder, loc, q).getQubitOut();
      break;
    }
  }
  return q;
}

namespace {

/// A pair of factors with at most two distinct combinations of axes.
/// Each occurrence uses both factors without an intervening operation
/// on either wire. Rotations on other wires can stay between them.
struct Run {
  Factor* a;
  Factor* b;
  size_t length = 1;
  Axis otherA = Axis::I;
  Axis otherB = Axis::I;

  void extend() {
    auto* x = a->next;
    auto* y = b->next;
    while (x != nullptr && y != nullptr && x->term == y->term && length < 64) {
      if (x->axis != a->axis || y->axis != b->axis) {
        if (otherA != Axis::I && (otherA != x->axis || otherB != y->axis)) {
          break;
        }
        otherA = x->axis;
        otherB = y->axis;
      }
      ++length;
      x = x->next;
      y = y->next;
    }
  }

  void apply(MutableArrayRef<Rotation> rows) const {
    // Conjugating ZZ or ZY by CX leaves Z or Y on the target alone.
    // Conjugating XX leaves X on the control alone.
    const bool otherTarget = otherB != Axis::I && otherB != b->axis;
    const bool both = otherTarget && otherA != a->axis;
    const bool swap = otherTarget && !both;
    const auto f = basis(a->axis, otherA, both);
    const auto g = basis(b->axis, otherB, both);
    const auto firstA = a->axis;
    const auto firstB = b->axis;
    auto* x = a;
    auto* y = b;
    std::array<Factor*, 2> previous{};
    for (size_t i = 0; i < length; ++i) {
      const auto target = swap ? y->slot : x->slot;
      const auto control = swap ? x->slot : y->slot;
      const Frame frame{
          .control = control,
          .target = target,
          .controlBasis = swap ? f : g,
          .targetBasis = swap ? g : f,
      };
      if (i == 0) {
        rows[x->term].start.push_back(frame);
      }
      if (i + 1 == length) {
        rows[x->term].stop.push_back(frame);
      }
      const bool changed = x->axis != firstA || y->axis != firstB;
      const bool useControl = changed && both;
      x->axis = useControl ? Axis::X : changed ? Axis::Y : Axis::Z;
      x->slot = useControl ? control : target;
      y->axis = Axis::I;
      // A fresh factor cannot extend across its inverse frame.
      auto*& last = previous[static_cast<size_t>(useControl)];
      if (last != nullptr) {
        last->next = x;
      }
      last = x;
      x = x->next;
      last->next = nullptr;
      y = y->next;
    }
  }
};

} // namespace

static void planPauliSharing(MutableArrayRef<Rotation> rows) {
  llvm::EquivalenceClasses<size_t> groups;
  DenseMap<Value, Factor*> previous;
  for (auto [index, row] : llvm::enumerate(rows)) {
    groups.insert(index);
    for (auto& x : row.factors) {
      if (auto* p = previous.lookup(row.inputs[x.slot]->get())) {
        p->next = &x;
        groups.unionSets(index, p->term);
      }
      previous[row.outputs[x.slot]] = &x;
    }
  }
  // Leave diagonal networks to phase synthesis and short ladders to
  // local fusion. Four continuing wires allow two disjoint pairs. Include
  // smaller rotations when they continue a run on the same wires.
  DenseSet<size_t> eligible;
  for (auto [index, row] : llvm::enumerate(rows)) {
    if (llvm::count_if(row.factors,
                       [](const Factor& f) { return f.next != nullptr; }) >=
            4 &&
        llvm::any_of(row.factors,
                     [](const Factor& f) { return f.axis != Axis::Z; })) {
      eligible.insert(groups.getLeaderValue(index));
    }
  }
  for (auto [index, row] : llvm::enumerate(rows)) {
    if (!eligible.contains(groups.getLeaderValue(index))) {
      continue;
    }
    // Keep the next factors at the back. A bounded window limits both
    // pair searches and erasures to constant work per removed factor.
    SmallVector<Factor*> active;
    for (auto& x : llvm::reverse(row.factors)) {
      if (x.axis != Axis::I) {
        active.push_back(&x);
      }
    }
    while (active.size() > 1) {
      Run best{nullptr, nullptr};
      size_t drop = 0;
      auto begin = active.rbegin();
      for (size_t i = 0; i < std::min(active.size(), size_t{12}); ++i) {
        for (size_t j = i + 1; j < active.size() && j <= i + 3; ++j) {
          Run run{
              begin[static_cast<std::ptrdiff_t>(i)],
              begin[static_cast<std::ptrdiff_t>(j)],
          };
          run.extend();
          if (run.length > best.length) {
            best = run;
            drop = j;
          }
        }
      }
      if (drop == 0) {
        active.pop_back();
        continue;
      }
      best.apply(rows);
      active.erase(active.end() - 1 - static_cast<std::ptrdiff_t>(drop));
    }
  }
}

// Keep the original RZ, including its SSA angle. Shared frames open at
// the first rotation and close inside out at their last occurrence.
static void emitRotation(Rotation& row) {
  auto wires =
      llvm::map_to_vector(row.inputs, [](OpOperand* v) { return v->get(); });
  auto loc = row.angle.getLoc();
  OpBuilder builder(row.angle);
  const auto local = [&](size_t i, Basis gates, bool inverse) {
    wires[i] = changeBasis(builder, loc, wires[i], gates, inverse);
  };
  const auto cx = [&](size_t control, size_t target) {
    auto op =
        CtrlOp::create(builder, loc, ValueRange{wires[control]}, wires[target],
                       [&](Value inner) {
                         return XOp::create(builder, loc, inner).getQubitOut();
                       });
    wires[control] = op.getOutputControl(0);
    wires[target] = op.getOutputTarget(0);
  };
  for (const auto& f : row.start) {
    local(f.control, f.controlBasis, false);
    local(f.target, f.targetBasis, false);
    cx(f.control, f.target);
  }
  SmallVector<size_t> live;
  for (auto& f : row.factors) {
    if (f.axis != Axis::I) {
      local(f.slot, basis(f.axis), false);
      live.push_back(f.slot);
    }
  }
  for (size_t i = live.size() - 1; i > 0; --i) {
    cx(live[i], live[i - 1]);
  }
  row.angle.getQubitInMutable().set(wires[live.front()]);
  wires[live.front()] = row.angle.getQubitOut();
  builder.setInsertionPointAfter(row.angle);
  for (size_t i = 1; i < live.size(); ++i) {
    cx(live[i], live[i - 1]);
  }
  for (auto& f : row.factors) {
    if (f.axis != Axis::I) {
      local(f.slot, basis(f.axis), true);
    }
  }
  for (const auto& f : llvm::reverse(row.stop)) {
    cx(f.control, f.target);
    local(f.target, f.targetBasis, true);
    local(f.control, f.controlBasis, true);
  }
  for (auto [oldWire, newWire] : llvm::zip_equal(row.outputs, wires)) {
    oldWire.replaceAllUsesWith(newWire);
  }
  for (auto* op : row.remove) {
    op->erase();
  }
}

void sharePauliRotations(ModuleOp moduleOp) {
  for (auto func : moduleOp.getOps<func::FuncOp>()) {
    if (!func.getBody().hasOneBlock()) {
      continue;
    }
    SmallVector<Rotation, 0> rows;
    DenseSet<Operation*> claimed;
    for (auto angle : func.front().getOps<RZOp>()) {
      Rotation row;
      row.angle = angle;
      if (readRotation(row, rows.size(), claimed)) {
        rows.push_back(std::move(row));
      }
    }
    if (rows.size() < 2) {
      continue;
    }
    planPauliSharing(rows);
    for (auto& row : rows) {
      if (llvm::any_of(row.factors,
                       [](const Factor& f) { return f.axis == Axis::I; })) {
        emitRotation(row);
      }
    }
  }
}
} // namespace mlir::qco
