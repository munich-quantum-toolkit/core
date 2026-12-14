/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Support/Pauli.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace mlir::qco {
namespace {

using Axis = mqt::PauliAxis;
struct Rotation;

enum class Sharing : uint8_t { Probe, AllToAll, Routed };

// A nonidentity Pauli and the boundaries of its wire in one rotation.
// The next factor follows the sole user until a shared frame closes.
struct Factor {
  OpOperand* input;
  Value output;
  Axis axis = Axis::Z;
  Factor* next = nullptr;
  Rotation* row = nullptr;
  Value wire = {};
};

struct Frame {
  Factor* control;
  Factor* target;
  Axis z;
  Axis x;
};

struct Rotation {
  RZOp angle;
  bool sameSupport = false;
  bool reachesBasisChange = false;
  SmallVector<Factor> factors;
  SmallVector<std::pair<Operation*, Operation*>> pairs;
  SmallVector<Frame> start, stop;

  // Peel the inverse CNOTs from the root of a parity tree. Each pair
  // exposes two independent subtrees, in any instruction order. A gate
  // claimed by an inverse cannot also start the next rotation.
  bool read(DenseSet<Operation*>& claimed) {
    factors.push_back({&angle.getQubitInMutable(), angle.getQubitOut()});
    size_t i = 0;
    while (i < factors.size()) {
      auto& f = factors[i];
      auto* a = f.input->get().getDefiningOp();
      if (!f.output.hasOneUse()) {
        return false;
      }
      auto* b = *f.output.user_begin();
      if (a == nullptr || a->getBlock() != angle->getBlock() ||
          b->getBlock() != a->getBlock() || claimed.contains(a)) {
        ++i;
        continue;
      }
      if (auto cx = dyn_cast<CtrlOp>(a); isCX(cx)) {
        auto undo = dyn_cast<CtrlOp>(b);
        if (!isCX(undo) || cx.getOutputTarget(0) != f.input->get() ||
            undo.getInputTarget(0) != f.output ||
            cx.getOutputControl(0) != undo.getInputControl(0)) {
          ++i;
          continue;
        }
        f.input = &a->getOpOperand(1);
        f.output = undo.getOutputTarget(0);
        factors.push_back({&a->getOpOperand(0), undo.getOutputControl(0)});
      } else {
        ++i;
        if (isa<HOp>(a) && isa<HOp>(b)) {
          f.axis = Axis::X;
        } else if (isa<SXOp>(a) && isa<SXdgOp>(b)) {
          f.axis = Axis::Y;
        } else {
          continue;
        }
        f.input = &a->getOpOperand(0);
        f.output = b->getResult(0);
      }
      pairs.emplace_back(a, b);
      claimed.insert(b);
    }
    std::ranges::reverse(factors);
    return factors.size() > 1;
  }

  void replace(bool cancel = false) {
    for (auto& f : factors) {
      f.output.replaceAllUsesWith(cancel ? f.input->get() : f.wire);
    }
    // Remove users before their definitions on both sides of the RZ.
    for (const auto& pair : llvm::reverse(pairs)) {
      pair.second->erase();
    }
    if (cancel) {
      angle.erase();
    }
    for (const auto& pair : pairs) {
      pair.first->erase();
    }
  }

  // Sharing part of a rotation followed by its inverse can hide cancellation.
  bool cancels(Rotation& prev) {
    if (prev.factors.size() != factors.size()) {
      return false;
    }
    for (auto [a, b] : llvm::zip_equal(prev.factors, factors)) {
      if (a.axis != b.axis || a.output != b.input->get()) {
        return false;
      }
    }
    const auto theta = mqt::valueToDouble(angle.getTheta());
    return theta && std::isfinite(*theta) &&
           mqt::valueToDouble(prev.angle.getTheta()) == -*theta;
  }
};

// Cyclic permutations of X,Y,Z preserve signs. Choose which control
// axis maps to Z and which target axis maps to X. A CX reduces exactly
// ZZ, ZY, XX and YX, so exactly one of the chosen axes must match.
struct Run {
  Frame frame{};
  size_t length = 1;

  // Prefer ending at a change of support so the next set of rotations
  // can share its entire parity. Bound the work on long products.
  void consider(Factor* a, Factor* b) {
    if (a->next->row != b->next->row) {
      return;
    }
    for (const auto z : {Axis::Z, Axis::X, Axis::Y}) {
      for (const auto x : {Axis::X, Axis::Y, Axis::Z}) {
        auto* p = a;
        auto* q = b;
        size_t n = 0;
        size_t complete = 0;
        while (p != nullptr && q != nullptr && p->row == q->row && n < 64 &&
               (p->axis == z) != (q->axis == x)) {
          ++n;
          if (!p->row->sameSupport) {
            complete = n;
          }
          p = p->next;
          q = q->next;
        }
        if (complete > 1) {
          n = complete;
        }
        if (n > length) {
          length = n;
          frame = {.control = a, .target = b, .z = z, .x = x};
        }
      }
    }
  }

  void apply() const {
    auto [a, b, z, x] = frame;
    a->row->start.push_back(frame);
    Factor* prevA = nullptr;
    Factor* prevB = nullptr;
    const auto next = [](Axis t) {
      return t == Axis::Z ? Axis::X : t == Axis::X ? Axis::Y : Axis::Z;
    };
    for (size_t i = 0; i < length; ++i) {
      if (i + 1 == length) {
        a->row->stop.push_back({.control = a, .target = b, .z = z, .x = x});
      }
      const bool keepTarget = a->axis == z;
      auto*& previous = keepTarget ? prevB : prevA;
      auto* live = keepTarget ? b : a;
      if (keepTarget) {
        a->axis = Axis::I;
        b->axis = b->axis == next(x) ? Axis::Y : Axis::Z;
      } else {
        b->axis = Axis::I;
        a->axis = a->axis == next(z) ? Axis::X : Axis::Y;
      }
      // Each surviving factor can share again, but only inside the frame.
      if (previous != nullptr) {
        previous->next = live;
      }
      previous = live;
      a = a->next;
      b = b->next;
      live->next = nullptr;
    }
  }
};
} // namespace

// Cyclic basis changes use H then S (X to Z to Y to X) or its inverse.
// Keep the original RZ, including its SSA angle, and close frames inside out.
static void emitRotation(Rotation& row, bool routed) {
  auto loc = row.angle.getLoc();
  OpBuilder builder(row.angle);
  const auto cx = [&](Value& a, Value& b) {
    auto op = CtrlOp::create(builder, loc, a, b, [&](Value inner) {
      return XOp::create(builder, loc, inner).getQubitOut();
    });
    a = op.getOutputControl(0);
    b = op.getOutputTarget(0);
  };
  const auto change = [&](Frame frame, bool inverse) {
    auto [a, b, z, x] = frame;
    if (inverse) {
      cx(a->wire, b->wire);
    }
    const auto cycle = [&](Value& q, bool forward) {
      if (forward != inverse) {
        q = HOp::create(builder, loc, q).getQubitOut();
        q = SOp::create(builder, loc, q).getQubitOut();
      } else {
        q = SdgOp::create(builder, loc, q).getQubitOut();
        q = HOp::create(builder, loc, q).getQubitOut();
      }
    };
    if (z != Axis::Z) {
      cycle(a->wire, z == Axis::X);
    }
    if (x != Axis::X) {
      cycle(b->wire, x == Axis::Y);
    }
    if (!inverse) {
      cx(a->wire, b->wire);
    }
  };
  for (auto& f : row.factors) {
    f.wire = f.input->get();
  }
  for (const auto& frame : row.start) {
    change(frame, false);
  }
  auto live = llvm::make_filter_range(
      row.factors, [](const Factor& f) { return f.axis != Axis::I; });
  const auto basis = [&](bool inverse) {
    for (auto& f : live) {
      auto& q = f.wire;
      if (f.axis == Axis::X) {
        q = HOp::create(builder, loc, q).getQubitOut();
      } else if (f.axis == Axis::Y) {
        q = inverse ? SXdgOp::create(builder, loc, q).getQubitOut()
                    : SXOp::create(builder, loc, q).getQubitOut();
      }
    }
  };
  basis(false);
  // A common target allows basis changes to cancel. A ladder limits
  // the degree of the residual parity network when it needs routing.
  const auto wires =
      llvm::map_to_vector(live, [](Factor& f) { return &f.wire; });
  const auto step = [&](size_t i) {
    cx(*wires[i], *wires[routed ? i - 1 : 0]);
  };
  for (size_t i = wires.size() - 1; i > 0; --i) {
    step(i);
  }
  auto& pivot = *wires.front();
  row.angle.getQubitInMutable().set(pivot);
  pivot = row.angle.getQubitOut();
  builder.setInsertionPointAfter(row.angle);
  for (size_t i = 1; i < wires.size(); ++i) {
    step(i);
  }
  basis(true);
  for (const auto& frame : llvm::reverse(row.stop)) {
    change(frame, true);
  }
  row.replace();
}

// Consider a bounded set of continuing factors. Each step retires at
// least one, or replaces two by a factor with a shorter chain of uses.
static void plan(Rotation& row) {
  constexpr size_t window = 16;
  SmallVector<Factor*, window> active;
  auto* it = row.factors.begin();
  while (true) {
    while (it != row.factors.end() && active.size() < window) {
      if (it->axis != Axis::I && it->next != nullptr) {
        active.push_back(it);
      }
      ++it;
    }
    if (active.size() < 2) {
      return;
    }
    Run best;
    for (auto [i, a] : llvm::enumerate(active)) {
      for (auto* b : ArrayRef(active).take_front(i)) {
        best.consider(a, b);
      }
    }
    if (best.length == 1) {
      active.erase(active.begin());
    } else {
      best.apply();
      llvm::erase_if(active, [](Factor* f) {
        return f->axis == Axis::I || f->next == nullptr;
      });
    }
  }
}

// A probe stops at the first opportunity without changing the block.
static bool share(Block& block, Sharing mode) {
  bool changed = false;
  SmallVector<Rotation, 0> rows;
  DenseSet<Operation*> claimed;
  for (auto angle : llvm::make_early_inc_range(block.getOps<RZOp>())) {
    if (!angle.getQubitIn().getDefiningOp<CtrlOp>()) {
      continue;
    }
    auto& row = rows.emplace_back();
    row.angle = angle;
    if (!row.read(claimed)) {
      rows.pop_back();
    } else if (rows.size() > 1 && row.cancels(rows[rows.size() - 2])) {
      if (mode == Sharing::Probe) {
        return true;
      }
      changed = true;
      row.replace(/*cancel=*/true);
      rows[rows.size() - 2].replace(/*cancel=*/true);
      rows.pop_back_n(2);
    }
  }
  if (rows.size() < 2) {
    return changed;
  }
  // Link consecutive uses only after the rows have stable addresses.
  DenseMap<Value, Factor*> following;
  for (auto& row : llvm::reverse(rows)) {
    auto* next = following.lookup(row.factors.front().output);
    row.sameSupport =
        next != nullptr && row.factors.size() == next->row->factors.size();
    for (auto& f : row.factors) {
      f.row = &row;
      f.next = following.lookup(f.output);
      following[f.input->get()] = &f;
      row.reachesBasisChange |=
          f.axis != Axis::Z ||
          (f.next != nullptr && f.next->row->reachesBasisChange);
      row.sameSupport =
          row.sameSupport && f.next != nullptr && f.next->row == next->row;
    }
  }
  // Leave diagonal networks to phase synthesis and isolated pairs to fusion.
  for (auto& row : rows) {
    if (row.reachesBasisChange && row.factors.size() > 2) {
      plan(row);
    }
    if (llvm::any_of(row.factors,
                     [](const Factor& f) { return f.axis == Axis::I; })) {
      if (mode == Sharing::Probe) {
        return true;
      }
      changed = true;
      emitRotation(row, mode == Sharing::Routed);
    }
  }
  return changed;
}

static bool share(ModuleOp moduleOp, Sharing mode) {
  bool changed = false;
  for (auto func : moduleOp.getOps<func::FuncOp>()) {
    if (func.getBody().hasOneBlock() && share(func.front(), mode)) {
      if (mode == Sharing::Probe) {
        return true;
      }
      changed = true;
    }
  }
  return changed;
}

void sharePauliRotations(ModuleOp moduleOp) {
  share(moduleOp, Sharing::AllToAll);
}

OwningOpRef<ModuleOp> createPauliRotationCandidate(ModuleOp moduleOp) {
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !entry.getBody().hasOneBlock() ||
      !share(moduleOp, Sharing::Probe) || failed(verifyLinearity(moduleOp))) {
    return {};
  }
  // An immutable site cannot be rerouted for a new interaction.
  if (moduleOp.walk([](StaticOp) { return WalkResult::interrupt(); })
          .wasInterrupted()) {
    return {};
  }
  OwningOpRef<ModuleOp> candidate = moduleOp.clone();
  share(*candidate, Sharing::Routed);
  return candidate;
}
} // namespace mlir::qco
