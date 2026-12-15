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
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/Graph.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/Pauli.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <utility>

namespace mlir::qco {
namespace {

using Axis = mqt::PauliAxis;
struct Rotation;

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

// In a diagonal block, a control can be shared by all of its neighbors.
// A path of controls carries consecutive XORs, so sweeping that path over
// each target visits all required pair parities with one CNOT per step.
struct Diagonal {
  using Pair = std::pair<size_t, size_t>;
  using Adjacency = SmallVector<SmallVector<size_t, 4>>;
  struct Group {
    SmallVector<size_t> controls, targets;
  };

  DenseMap<Value, size_t> labels;
  SmallVector<Value> wires, outputs;
  SmallVector<Operation*> gates;
  SmallVector<std::pair<size_t, RZOp>> phases;
  DenseMap<Pair, RZZOp> pairs;
  SmallVector<Pair> order;
  SmallVector<SmallVector<size_t>, 0> sweeps;

  void append(UnitaryOpInterface gate) {
    gates.push_back(gate.getOperation());
    const auto wire = [&](unsigned i) {
      auto input = gate.getInputQubit(i);
      const auto [it, fresh] = labels.try_emplace(input, wires.size());
      const size_t index = it->second;
      if (fresh) {
        wires.push_back(input);
        outputs.push_back(input);
      }
      outputs[index] = gate.getOutputQubit(i);
      labels[outputs[index]] = index;
      return index;
    };
    const auto u = wire(0);
    if (auto rz = dyn_cast<RZOp>(gate.getOperation())) {
      phases.emplace_back(u, rz);
      return;
    }
    const auto v = wire(1);
    order.emplace_back(u, v);
    pairs.try_emplace(Pair{std::minmax(u, v)},
                      cast<RZZOp>(gate.getOperation()));
  }

  // Grow groups only when each new control saves CNOTs. If a pair has
  // no rotation, visiting its parity costs one CNOT but emits no phase.
  SmallVector<Group, 0> group(Adjacency& graph) const {
    SmallVector<Group, 0> result;
    SmallVector<size_t> depth(wires.size(), 0);
    const auto vertices = llvm::seq<size_t>(0, wires.size());
    // Bound repeated scans by the number of input rotations. Charge
    // one unit per visited vertex or adjacency entry.
    size_t budget = 64 * order.size();
    while (budget > graph.size()) {
      budget -= graph.size();
      size_t root = 0;
      for (auto v : vertices) {
        if (graph[v].size() > graph[root].size() ||
            (graph[v].size() == graph[root].size() && depth[v] < depth[root])) {
          root = v;
        }
      }
      if (graph[root].size() < 3) {
        break;
      }
      Group g{{root}, {}};
      DenseSet<size_t> targets;
      for (;;) {
        for (auto v : graph[g.controls.back()]) {
          targets.insert(v);
        }
        SmallVector<size_t> common(graph.size(), 0);
        for (auto v : targets) {
          if (budget <= graph[v].size()) {
            return result;
          }
          budget -= graph[v].size();
          for (auto w : graph[v]) {
            ++common[w];
          }
        }
        if (budget <= graph.size()) {
          return result;
        }
        budget -= graph.size();
        for (auto u : g.controls) {
          common[u] = 0;
        }
        size_t best = root;
        for (auto u : vertices) {
          if (common[u] <= common[best] || targets.contains(u)) {
            continue;
          }
          // Cost for a controls and b targets is (a+1)b + 2(a-1).
          const auto extra =
              targets.size() + 2 +
              (g.controls.size() + 2) * (graph[u].size() - common[u]);
          if (2 * graph[u].size() > extra) {
            best = u;
          }
        }
        if (best == root) {
          break;
        }
        g.controls.push_back(best);
      }
      if (g.controls.size() == 1) {
        break;
      }
      g.targets.assign(targets.begin(), targets.end());
      const auto earlier = [&](size_t i, size_t j) {
        return std::pair{depth[i], i} < std::pair{depth[j], j};
      };
      llvm::sort(g.targets, earlier);
      llvm::sort(g.controls, [&](size_t i, size_t j) { return earlier(j, i); });
      for (auto u : g.controls) {
        for (auto v : g.targets) {
          depth[u] = depth[v] = 1 + std::max(depth[u], depth[v]);
        }
        graph[u].clear();
      }
      for (auto v : g.targets) {
        llvm::erase_if(graph[v], [&](size_t w) { return graph[w].empty(); });
      }
      result.push_back(std::move(g));
    }
    return result;
  }

  // Schedule nearby interactions together if the graph admits a narrow order.
  bool localize(const Adjacency& graph) {
    size_t degree = 0;
    for (const auto& neighbors : graph) {
      degree = std::max(degree, neighbors.size());
    }
    if (llvm::none_of(order, [&](Pair edge) {
          return std::max(edge.first, edge.second) -
                     std::min(edge.first, edge.second) >
                 degree;
        })) {
      return false;
    }
    const auto vertices = cuthillMcKeeOrder(
        graph.size(), [&](size_t v) -> ArrayRef<size_t> { return graph[v]; });
    SmallVector<size_t> rank(graph.size());
    for (auto [i, v] : llvm::enumerate(vertices)) {
      rank[v] = i;
    }
    const auto key = [&](Pair edge) -> Pair {
      return std::minmax(rank[edge.first], rank[edge.second]);
    };
    // Only try a route if each interaction fits within one maximum
    // neighborhood in the new order.
    for (auto edge : order) {
      const auto [i, j] = key(edge);
      if (j - i > degree) {
        return false;
      }
    }
    const auto compare = [&](Pair a, Pair b) { return key(a) < key(b); };
    if (llvm::is_sorted(order, compare)) {
      return false;
    }
    llvm::sort(order, compare);
    return true;
  }

  // A sweep needs one CNOT per possible pair and one per wire except the
  // last to restore the inputs. The degree sum counts two per actual RZZ.
  void planSweeps(const Adjacency& graph) {
    SmallVector<bool> seen(graph.size(), false);
    for (size_t u = 0; u < graph.size(); ++u) {
      if (seen[u] || graph[u].empty()) {
        continue;
      }
      SmallVector<size_t> vertices{u};
      seen[u] = true;
      size_t separate = 0;
      for (size_t i = 0; i < vertices.size(); ++i) {
        const auto& neighbors = graph[vertices[i]];
        separate += neighbors.size();
        for (auto v : neighbors) {
          if (!seen[v]) {
            vertices.push_back(v);
            seen[v] = true;
          }
        }
      }
      const auto n = vertices.size();
      if ((n - 1) * (n + 2) / 2 < separate) {
        sweeps.push_back(std::move(vertices));
      }
    }
  }

  void optimize(Operation* boundary, bool routed, bool allowSweep,
                llvm::function_ref<void()> preserveOriginal) {
    // Repeated pairs may already combine or cancel in ordinary synthesis.
    if (order.size() < 2 || order.size() != pairs.size()) {
      return;
    }
    Adjacency graph(wires.size());
    for (auto [u, v] : order) {
      graph[u].push_back(v);
      graph[v].push_back(u);
    }
    auto groups = group(graph);
    if (groups.empty() && (!routed || !localize(graph))) {
      if (allowSweep && order.size() >= 3) {
        planSweeps(graph);
      }
      return;
    }
    preserveOriginal();
    emit(boundary, groups);
  }

  void emit(Operation* boundary, ArrayRef<Group> groups = {}) {
    OpBuilder builder(boundary);
    const auto cx = [&](size_t i, size_t j) {
      const auto loc = gates.front()->getLoc();
      auto op = CtrlOp::create(builder, loc, wires[i], wires[j], [&](Value q) {
        return XOp::create(builder, loc, q).getQubitOut();
      });
      wires[i] = op.getOutputControl(0);
      wires[j] = op.getOutputTarget(0);
    };
    for (auto [v, rz] : phases) {
      wires[v] = RZOp::create(builder, rz.getLoc(), wires[v], rz.getTheta())
                     .getQubitOut();
    }
    const auto emitPhase = [&](size_t u, size_t v) {
      const Pair key = std::minmax(u, v);
      if (auto zz = pairs.lookup(key)) {
        wires[v] = RZOp::create(builder, zz.getLoc(), wires[v], zz.getTheta())
                       .getQubitOut();
        pairs.erase(key);
      }
    };
    for (const auto& vertices : sweeps) {
      // Toggle x[j] XOR x[i-1] with x[i-1] XOR x[i] on the preceding
      // wire. Each earlier wire j then holds the parity of j and i.
      for (size_t i = 1; i < vertices.size(); ++i) {
        const auto previous = vertices[i - 1];
        cx(vertices[i], previous);
        emitPhase(vertices[i], previous);
        for (auto v : ArrayRef(vertices).take_front(i - 1)) {
          cx(previous, v);
          emitPhase(vertices[i], v);
        }
      }
      // The final wire still carries its input. Restore all others.
      for (auto v : ArrayRef(vertices).drop_back()) {
        cx(vertices.back(), v);
      }
    }
    for (const auto& [controls, targets] : groups) {
      for (size_t i = controls.size() - 1; i > 0; --i) {
        cx(controls[i - 1], controls[i]);
      }
      // On each target the running XOR telescopes to t ^ c[i].
      for (auto u : controls) {
        for (auto v : targets) {
          cx(u, v);
          emitPhase(u, v);
        }
      }
      for (size_t i = 1; i < controls.size(); ++i) {
        cx(controls[i - 1], controls[i]);
      }
      for (auto v : targets) {
        cx(controls.back(), v);
      }
    }
    for (auto [u, v] : order) {
      if (auto zz = pairs.lookup(Pair{std::minmax(u, v)})) {
        auto op = RZZOp::create(builder, zz.getLoc(), wires[u], wires[v],
                                zz.getTheta());
        wires[u] = op.getOutputQubit(0);
        wires[v] = op.getOutputQubit(1);
      }
    }
    for (auto [old, value] : llvm::zip_equal(outputs, wires)) {
      old.replaceAllUsesWith(value);
    }
    for (auto* gate : llvm::reverse(gates)) {
      gate->erase();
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
  // A common target allows basis changes to cancel. A chain limits
  // the number of partners per wire when routing is necessary.
  auto& pivot = live.begin()->wire;
  const auto step = [&](auto it) {
    cx(it->wire, routed ? std::prev(it)->wire : pivot);
  };
  for (auto it = live.end(); --it != live.begin();) {
    step(it);
  }
  row.angle.getQubitInMutable().set(pivot);
  pivot = row.angle.getQubitOut();
  builder.setInsertionPointAfter(row.angle);
  for (auto it = std::next(live.begin()); it != live.end(); ++it) {
    step(it);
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

static void share(Block& block, bool routed,
                  llvm::function_ref<void()> preserveOriginal) {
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
      preserveOriginal();
      row.replace(/*cancel=*/true);
      rows[rows.size() - 2].replace(/*cancel=*/true);
      rows.pop_back_n(2);
    }
  }
  if (rows.size() < 2) {
    return;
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
      preserveOriginal();
      emitRotation(row, routed);
    }
  }
}

void sharePauliRotations(ModuleOp moduleOp) {
  for (auto func : moduleOp.getOps<func::FuncOp>()) {
    if (func.getBody().hasOneBlock()) {
      share(func.front(), /*routed=*/false, [] {});
    }
  }
}

PauliRotationCandidate createPauliRotationCandidate(ModuleOp moduleOp,
                                                    bool routed) {
  bool hasZZ = false;
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !entry.getBody().hasOneBlock() ||
      llvm::any_of(entry.front(), [&](Operation& op) {
        hasZZ |= isa<RZZOp>(op);
        // Native cost covers one block. Static sites cannot be rerouted.
        return isa<StaticOp>(op) ||
               (op.getNumRegions() != 0 && !isa<UnitaryOpInterface>(op));
      })) {
    return {};
  }
  OwningOpRef<ModuleOp> candidate;
  const auto preserveOriginal = [&] {
    if (!candidate) {
      // The plan points into the original body. Move it to the alternative
      // and leave a copy for ordinary compilation.
      candidate = moduleOp.cloneWithoutRegions();
      candidate->getBodyRegion().takeBody(moduleOp.getBodyRegion());
      IRMapping mapping;
      candidate->getBodyRegion().cloneInto(&moduleOp.getBodyRegion(), mapping);
    }
  };
  auto& block = entry.front();
  if (routed) {
    share(block, routed, preserveOriginal);
    if (candidate) {
      return {.circuit = std::move(candidate)};
    }
  }
  if (!hasZZ) {
    return {};
  }
  // A sweep is a fallback for the whole circuit. Keep the existing
  // shared or reordered candidate intact even across block boundaries.
  SmallVector<std::pair<Operation*, Diagonal>, 0> deferred;
  std::optional<Diagonal> diagonal;
  for (auto& op : block) {
    if (!diagonal && !isa<RZZOp>(op)) {
      continue;
    }
    if (op.hasTrait<OpTrait::ConstantLike>() ||
        isa<AllocOp, qtensor::ExtractOp>(op)) {
      continue;
    }
    if (isa<RZZOp, RZOp>(op) && op.getAttrs().empty() &&
        llvm::all_of(op.getResults(), [](Value v) { return v.hasOneUse(); })) {
      if (!diagonal) {
        diagonal.emplace();
      }
      diagonal->append(cast<UnitaryOpInterface>(&op));
    } else if (diagonal) {
      diagonal->optimize(&op, routed, !candidate, preserveOriginal);
      if (!diagonal->sweeps.empty()) {
        deferred.emplace_back(&op, std::move(*diagonal));
      }
      diagonal.reset();
    }
  }
  if (!candidate) {
    if (deferred.empty()) {
      return {};
    }
    preserveOriginal();
    // A later block can read outputs of an earlier one. Rewrite users first
    // so replacing those outputs updates the newly emitted gates.
    for (auto& [boundary, plan] : llvm::reverse(deferred)) {
      plan.emit(boundary);
    }
  }
  return {.circuit = std::move(candidate), .diagonal = true};
}
} // namespace mlir::qco
