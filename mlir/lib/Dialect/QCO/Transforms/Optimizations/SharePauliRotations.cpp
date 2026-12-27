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
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Pauli.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/Graph.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/Pauli.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <numbers>
#include <optional>
#include <tuple>
#include <utility>

namespace mlir::qco {

static void emitCX(OpBuilder& builder, Location loc, Value& a, Value& b) {
  auto op = CtrlOp::create(builder, loc, a, b, [&](Value q) {
    return XOp::create(builder, loc, q).getQubitOut();
  });
  a = op.getOutputControl(0);
  b = op.getOutputTarget(0);
}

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

} // namespace

// Recognize equivalent basis changes before adjacent gates are fused.
static bool isHadamard(Operation* op) {
  auto u = dyn_cast<U2Op>(op);
  return isa<HOp>(op) ||
         (u && mqt::valueToDouble(u.getPhi()) == 0. &&
          mqt::valueToDouble(u.getLambda()) == std::numbers::pi);
}

static std::optional<double> basisAngle(Operation* op) {
  if (auto u = dyn_cast<UOp>(op);
      u && mqt::valueToDouble(u.getPhi()) == -std::numbers::pi / 2 &&
      mqt::valueToDouble(u.getLambda()) == std::numbers::pi / 2) {
    return mqt::valueToDouble(u.getTheta());
  }
  if (isa<RXOp, RYOp>(op)) {
    return getLiteralRotationAngle(op);
  }
  return std::nullopt;
}

namespace {

struct Rotation {
  Operation* angle = nullptr;
  bool negative = false;
  bool sameSupport = false;
  bool isolated = false;
  bool reachesBasisChange = false;
  SmallVector<Factor> factors;
  SmallVector<std::pair<Operation*, Operation*>> pairs;
  SmallVector<Frame> start, stop;

  // Peel the inverse CNOTs from the root of a parity tree. Each pair
  // exposes two independent subtrees, in any instruction order. A gate
  // claimed by an inverse cannot also start the next rotation.
  bool read(DenseSet<Operation*>& claimed) {
    factors.push_back({&angle->getOpOperand(0), angle->getResult(0)});
    size_t i = 0;
    while (i < factors.size()) {
      auto& f = factors[i];
      auto* a = f.input->get().getDefiningOp();
      auto* b = *f.output.user_begin();
      if (a == nullptr || a->getBlock() != angle->getBlock() ||
          b->getBlock() != a->getBlock() || claimed.contains(a) ||
          claimed.contains(b) || !a->getDiscardableAttrs().empty() ||
          !b->getDiscardableAttrs().empty()) {
        ++i;
        continue;
      }
      if (auto cx = dyn_cast<CtrlOp>(a);
          f.axis == Axis::Z && isPlainControlledX(cx, 1)) {
        auto undo = dyn_cast<CtrlOp>(b);
        if (!isPlainControlledX(undo, 1) ||
            cx.getOutputTarget(0) != f.input->get() ||
            undo.getInputTarget(0) != f.output ||
            cx.getOutputControl(0) != undo.getInputControl(0)) {
          ++i;
          continue;
        }
        f.input = &a->getOpOperand(1);
        f.output = undo.getOutputTarget(0);
        factors.push_back({&a->getOpOperand(0), undo.getOutputControl(0)});
      } else {
        if (isa<XOp, YOp, ZOp>(a) && a->getName() == b->getName()) {
          const bool anticommutes = f.axis != getCommutingAxis(a);
          negative = negative != anticommutes;
        } else if (isHadamard(a) && isHadamard(b)) {
          // A Y basis change ends this factor. Otherwise H exchanges X and Z.
          f.axis = f.axis == Axis::Z ? Axis::X : Axis::Z;
        } else if (const auto theta = basisAngle(a);
                   f.axis == Axis::Z && a->getName() == b->getName() && theta &&
                   std::abs(*theta) == std::numbers::pi / 2 &&
                   basisAngle(b) == -*theta) {
          const bool aroundX = isa<RXOp, UOp>(a);
          // RX(+pi/2) maps Z to Y. RY(+pi/2) maps Z to -X.
          negative = negative != (aroundX ? *theta < 0 : *theta > 0);
          f.axis = aroundX ? Axis::Y : Axis::X;
          ++i;
        } else if ((f.axis == Axis::Z && isa<SXOp>(a) && isa<SXdgOp>(b)) ||
                   (f.axis == Axis::X && isa<SdgOp>(a) && isa<SOp>(b))) {
          f.axis = Axis::Y;
          ++i;
        } else {
          ++i;
          continue;
        }
        f.input = &a->getOpOperand(0);
        f.output = b->getResult(0);
      }
      pairs.emplace_back(a, b);
      claimed.insert(b);
    }
    return factors.size() > 1;
  }

  void replace(bool cancel = false) {
    for (auto& f : factors) {
      f.output.replaceAllUsesWith(cancel ? f.input->get() : f.wire);
    }
    // Remove users before their definitions on both sides of the phase.
    for (const auto& pair : llvm::reverse(pairs)) {
      pair.second->erase();
    }
    if (cancel) {
      angle->erase();
      angle = nullptr;
    }
    for (const auto& pair : pairs) {
      pair.first->erase();
    }
  }

  // Sharing part of a rotation followed by its inverse can hide cancellation.
  bool cancels(Rotation& prev) {
    if (!isa<RZOp>(angle) || !isa<RZOp>(prev.angle) ||
        !llvm::equal(prev.factors, factors,
                     [](const Factor& a, const Factor& b) {
                       return a.axis == b.axis && a.output == b.input->get();
                     })) {
      return false;
    }
    const auto theta = mqt::valueToDouble(cast<RZOp>(angle).getTheta());
    return theta && std::isfinite(*theta) &&
           mqt::valueToDouble(cast<RZOp>(prev.angle).getTheta()) ==
               (negative == prev.negative ? -*theta : *theta);
  }
};

} // namespace

// Equal parity of the number of Ys ensures commutation when the Z
// support is fixed and all other axes are X or Y. Share the actual
// terms in Gray code order to limit changes in the parity.
static size_t shareGroup(MutableArrayRef<Rotation> rows, bool allToAll,
                         llvm::function_ref<void()> preserveOriginal) {
  auto& first = rows.front();
  SmallVector<size_t> active, path;
  for (size_t j = first.factors.size(); j-- > 0;) {
    (first.factors[j].axis == Axis::Z ? path : active).push_back(j);
  }
  if (active.size() < 2 ||
      active.size() > std::numeric_limits<uint64_t>::digits) {
    return 0;
  }

  struct Term {
    uint64_t rank;
    uint64_t mask;
    Operation* gate;
    bool negative;
  };
  SmallVector<Term, 8> terms;
  bool odd = false;
  // Bound the lookahead as in the ordered rotation planner.
  for (auto [i, row] :
       llvm::enumerate(rows.take_front(std::min<size_t>(64, rows.size())))) {
    if (i != 0 && !llvm::equal(rows[i - 1].factors, row.factors,
                               [](const Factor& a, const Factor& b) {
                                 return a.output == b.input->get() &&
                                        (a.axis == Axis::Z) ==
                                            (b.axis == Axis::Z);
                               })) {
      break;
    }
    uint64_t ys = 0;
    for (auto [k, j] : llvm::enumerate(active)) {
      if (row.factors[j].axis == Axis::Y) {
        ys |= uint64_t{1} << k;
      }
    }
    const auto weight = static_cast<unsigned>(std::popcount(ys));
    if (i != 0 && odd != ((weight & 1U) != 0)) {
      break;
    }
    odd = (weight & 1U) != 0;
    const auto mask = ys >> 1U;
    // Invert the reflected Gray code to order only the masks present.
    uint64_t rank = 0;
    for (auto bits = mask; bits != 0; bits >>= 1U) {
      rank ^= bits;
    }
    // Y = iXZ. The pivot supplies one factor of i for odd families.
    terms.push_back({
        .rank = rank,
        .mask = mask,
        .gate = row.angle,
        .negative = row.negative != ((weight & 2U) != 0),
    });
  }
  if (terms.size() < (allToAll ? 2U : 3U)) {
    return 0;
  }
  llvm::stable_sort(
      terms, [](const Term& a, const Term& b) { return a.rank < b.rank; });
  const size_t baseCost = 2 * (first.factors.size() - 1);
  size_t cost = baseCost;
  size_t distinct = 0;
  uint64_t mask = 0;
  for (const auto& term : terms) {
    if (distinct == 0 || mask != term.mask) {
      ++distinct;
    }
    cost += std::popcount(mask ^ term.mask);
    mask = term.mask;
  }
  cost += std::popcount(mask);
  const auto original = terms.size() * baseCost;
  auto group = rows.take_front(terms.size());
  // Keep the original chain where neighboring parities can cancel or
  // a named phase gate can simplify the product.
  const bool balance =
      allToAll && !first.sameSupport &&
      (rows.size() == terms.size() || !rows[terms.size()].sameSupport) &&
      llvm::none_of(terms, [](const Term& term) {
        const auto angle = mqt::valueToDouble(term.gate->getOperand(1));
        return angle && mqt::classifyPhaseGate(*angle);
      });
  // A pair pays for a single parity change and its inverse. Leave pure
  // RZ pairs to the ordered planner.
  const bool pair =
      balance && terms.size() == 2 && distinct == 2 && cost == baseCost + 2 &&
      cost + 4 <= original &&
      llvm::any_of(terms, [](const Term& term) { return isa<POp>(term.gate); });
  if ((!pair && (distinct < 3 || cost + baseCost > original)) ||
      (!isa<func::FuncOp>(first.angle->getParentOp()) && 2 * cost > original)) {
    return 0;
  }
  preserveOriginal();
  // All angle operands dominate this point, even when computed at runtime.
  OpBuilder builder(group.back().angle);
  auto loc = first.angle->getLoc();
  auto wires = llvm::map_to_vector(
      first.factors, [](const Factor& f) { return f.input->get(); });
  const auto cx = [&](size_t a, size_t b) {
    emitCX(builder, loc, wires[a], wires[b]);
  };
  const auto root = active.front();
  auto& pivot = wires[root];
  if (odd) {
    pivot = SdgOp::create(builder, loc, pivot).getQubitOut();
  }
  for (const auto j : llvm::drop_begin(active)) {
    cx(root, j);
  }
  pivot = HOp::create(builder, loc, pivot).getQubitOut();
  // Clear the highest bit of the distance to the last Z factor.
  // Each round halves the remaining width without touching the pivot.
  const auto parity = [&](size_t i) {
    const auto distance = path.size() - 1 - i;
    const auto step = balance ? std::bit_floor(distance) : 1;
    cx(path[i], distance == 0 ? root : path[i + step]);
  };
  for (auto i : llvm::seq(path.size())) {
    parity(i);
  }

  const auto changeParity = [&](uint64_t next) {
    for (auto changed = mask ^ next; changed != 0; changed &= changed - 1) {
      cx(active[1 + static_cast<size_t>(std::countr_zero(changed))], root);
    }
    mask = next;
  };
  mask = 0;
  // Conjugate P as well as RZ to preserve global phase.
  for (const auto& term : terms) {
    changeParity(term.mask);
    auto* gate = term.gate;
    auto theta = gate->getOperand(1);
    if (term.negative) {
      pivot = XOp::create(builder, loc, pivot).getQubitOut();
    }
    pivot =
        isa<POp>(gate)
            ? POp::create(builder, gate->getLoc(), pivot, theta).getQubitOut()
            : RZOp::create(builder, gate->getLoc(), pivot, theta).getQubitOut();
    if (term.negative) {
      pivot = XOp::create(builder, loc, pivot).getQubitOut();
    }
  }
  changeParity(0);
  for (auto i : llvm::reverse(llvm::seq(path.size()))) {
    parity(i);
  }
  pivot = HOp::create(builder, loc, pivot).getQubitOut();
  for (const auto j : llvm::reverse(llvm::drop_begin(active))) {
    cx(root, j);
  }
  if (odd) {
    pivot = SOp::create(builder, loc, pivot).getQubitOut();
  }
  for (auto [f, wire] : llvm::zip_equal(group.back().factors, wires)) {
    f.output.replaceAllUsesWith(wire);
  }
  for (auto& row : llvm::reverse(group)) {
    row.replace(/*cancel=*/true);
  }
  return terms.size();
}

namespace {

// Cyclic permutations of X,Y,Z preserve signs. Choose which control
// axis maps to Z and which target axis maps to X. A CX reduces exactly
// ZZ, ZY, XX and YX, so exactly one of the chosen axes must match.
struct Run {
  Frame frame{};
  size_t length = 1;
  bool keepsControl = false;

  // Prefer ending at a change of support so the next set of rotations
  // can share its entire parity. Bound the work on long products.
  void consider(Factor* a, Factor* b, bool rootFirst) {
    if (a->next->row != b->next->row) {
      return;
    }
    for (const auto z : {Axis::Z, Axis::X, Axis::Y}) {
      for (const auto x : {Axis::X, Axis::Y, Axis::Z}) {
        size_t n = 0, complete = 0, prefix = 0;
        for (auto *p = a, *q = b;
             p != nullptr && q != nullptr && p->row == q->row && n < 64 &&
             (p->axis == z) != (q->axis == x);
             p = p->next, q = q->next) {
          prefix += static_cast<size_t>(n == prefix && q->axis == x);
          ++n;
          if (n > 1 && !p->row->sameSupport) {
            complete = n;
          }
        }
        n = complete != 0 ? complete : n;
        const bool keep = rootFirst && prefix >= n &&
                          (!a->row->sameSupport || a->axis != a->next->axis);
        if (std::tie(n, keep) > std::tie(length, keepsControl)) {
          frame = {.control = a, .target = b, .z = z, .x = x};
          std::tie(length, keepsControl) = std::tie(n, keep);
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

// Track pair phases independently of whether the frontend used RZZ or
// computed and uncomputed the parity around an RZ.
struct Diagonal {
  using Pair = std::pair<size_t, size_t>;
  struct Group {
    SmallVector<size_t> controls, targets;
  };

  struct Wire {
    OpOperand* input;
    Value output;
    size_t rank = 0;
  };

  DenseMap<Value, size_t> live;
  SmallVector<Wire> endpoints;
  SmallVector<Operation*> gates;
  SmallVector<std::pair<size_t, Operation*>> phases;
  DenseMap<Pair, SmallVector<Operation*, 1>> pairs;
  SmallVector<Pair> order;
  SmallVector<Group, 0> groups;
  size_t interactions = 0;
  bool separated = true;

  bool append(Operation*& op) {
    if (!op->getDiscardableAttrs().empty()) {
      return false;
    }
    auto* const first = op;
    const auto wire = [&](size_t i) {
      auto qubits = cast<UnitaryOpInterface>(first).getInputQubits();
      auto input = qubits[i];
      const auto v = live.lookup_or(input, endpoints.size());
      if (!live.erase(input)) {
        endpoints.push_back(
            {&first->getOpOperand(qubits.getBeginOperandIndex() + i), {}});
      }
      endpoints[v].output = op->getResult(i);
      live.try_emplace(endpoints[v].output, v);
      return v;
    };
    if (isDiagonalSingleQubitGate(op)) {
      phases.emplace_back(wire(0), op);
      gates.push_back(op);
      return true;
    }
    auto* phase = op;
    if (auto cx = dyn_cast<CtrlOp>(op); isPlainControlledX(cx, 1)) {
      // Runtime angle arithmetic can sit between either CX and the phase.
      const auto next = [](Operation* gate) {
        do {
          gate = gate->getNextNode();
        } while (gate && gate->getNumRegions() == 0 &&
                 llvm::none_of(gate->getOperandTypes(), isLinearQubitType) &&
                 isMemoryEffectFree(gate));
        return gate;
      };
      phase = next(op);
      if (!isDiagonalSingleQubitGate(phase) ||
          cast<UnitaryOpInterface>(phase).getInputQubit(0) !=
              cx.getOutputTarget(0) ||
          !phase->getDiscardableAttrs().empty()) {
        return false;
      }
      auto undo = dyn_cast_or_null<CtrlOp>(next(phase));
      if (!isPlainControlledX(undo, 1) ||
          undo.getInputControl(0) != cx.getOutputControl(0) ||
          undo.getInputTarget(0) != phase->getResult(0)) {
        return false;
      }
      gates.append({op, phase});
      op = undo;
    } else if (!isa<RZZOp>(op)) {
      return false;
    }
    gates.push_back(op);
    interactions += phase == op ? 1U : 2U;
    const Pair edge{wire(0), wire(1)};
    auto& angles = pairs[std::minmax(edge.first, edge.second)];
    if (angles.empty()) {
      order.push_back(edge);
    }
    angles.push_back(phase);
    return true;
  }

  // Reuse the path through local gates. If each wire changed basis, the
  // next complete layer can also use the path directly.
  void orderPath(SmallVectorImpl<size_t>& vertices,
                 DenseMap<Value, size_t>& path) {
    if (!path.empty()) {
      separated = vertices.size() == path.size();
      for (auto v : vertices) {
        auto& wire = endpoints[v];
        auto input = wire.input->get();
        size_t changes = 0;
        while (auto gate = input.getDefiningOp<UnitaryOpInterface>()) {
          // The previous region may itself end in a local phase.
          if (!gate.isSingleQubit() || path.contains(input)) {
            break;
          }
          if (!isDiagonalSingleQubitGate(gate.getOperation())) {
            separated &= isa<HOp, SXOp, SXdgOp>(gate.getOperation());
            ++changes;
          }
          input = gate.getInputQubit(0);
        }
        wire.rank = path.lookup_or(input, path.size());
        separated &= changes == 1 && wire.rank < path.size();
      }
      std::ranges::stable_sort(vertices, {},
                               [&](size_t i) { return endpoints[i].rank; });
      path.clear();
    }
    const auto last = vertices.size() - 1;
    for (auto [i, v] : llvm::enumerate(vertices)) {
      path[endpoints[v].output] = i == last ? i : last - 1 - i;
    }
  }

  // With two entanglers per pair a path needs n(n-1) gates in 4n-6 layers.
  [[nodiscard]] bool preferPath(const CompilerTarget& target) const {
    const auto n = endpoints.size();
    using enum CompilerTarget::GateKind;
    auto basis = target.synthesisEntanglers();
    if (!separated || target.maxDegree() != 2 || n <= 2 * target.maxDegree() ||
        order.size() != n * (n - 1) / 2 || n > target.numSites() ||
        !target.hasUniformOperationSupport() || basis.size() != 1 ||
        (basis.front().gate != CX && basis.front().gate != CZ) ||
        target.supportsOperation("rzz", 2, 1)) {
      return false;
    }
    SmallVector<size_t> depth(n);
    for (auto [u, v] : order) {
      mqt::ConstantPhase angle;
      for (auto* phase : pairs.at(std::minmax(u, v))) {
        if (!isa<RZZOp, RZOp, POp>(phase)) {
          return false;
        }
        const auto theta = mqt::valueToConstantDouble(
            cast<UnitaryOpInterface>(phase).getParameter(0));
        if (!theta) {
          return false;
        }
        angle.add({*theta});
      }
      if (decomposition::isNearClifford(angle.reduced())) {
        return false;
      }
      depth[u] = depth[v] = 1 + std::max(depth[u], depth[v]);
    }
    return *llvm::max_element(depth) >= 2 * n - 3;
  }

  struct Alternatives {
    bool sweep = false;
    bool partition = false;
  };

  bool plan(std::optional<size_t> degreeLimit, DenseMap<Value, size_t>& path,
            bool expand, Alternatives& alternatives) {
    if (order.size() < 3) {
      return false;
    }
    SmallVector<SmallVector<size_t>> graph(endpoints.size());
    for (auto [u, v] : order) {
      graph[u].push_back(v);
      graph[v].push_back(u);
    }
    llvm::SmallBitVector seen(graph.size()), target(graph.size());
    llvm::SmallBitVector side(graph.size());
    const auto degree = [&](size_t v) { return graph[v].size(); };
    for (auto start : llvm::seq(graph.size())) {
      if (seen[start] || graph[start].empty()) {
        continue;
      }
      // Visit each component in first-use order. The degree sum counts two
      // entanglers per pair, compared with one per possible pair plus n-1.
      SmallVector<size_t> vertices{start};
      seen.set(start);
      size_t separate = 0;
      bool bipartite = true;
      for (size_t i = 0; i < vertices.size(); ++i) {
        const auto v = vertices[i];
        separate += degree(v);
        const bool opposite = !side[v];
        for (auto u : graph[v]) {
          if (!seen[u]) {
            vertices.push_back(u);
            seen.set(u);
            side[u] = opposite;
          } else if (side[u] != opposite) {
            bipartite = false;
          }
        }
      }
      const auto n = vertices.size();
      if ((n - 1) * (n + 2) / 2 < separate) {
        if (degreeLimit && n - 1 > *degreeLimit) {
          // Two adjacent sites may also accommodate a shorter sweep.
          alternatives.sweep |= n <= 2 * *degreeLimit;
          orderPath(vertices, path);
        }
        groups.push_back({std::move(vertices), {}});
        continue;
      }
      const auto seed = std::ranges::max(vertices, {}, degree);
      auto targets = graph[seed];
      if (bipartite) {
        // A missing edge costs one CX but no phase. Also try sweeping
        // the entire partition if this beats separate rotations.
        const bool control = side[seed];
        const auto opposite = [&](size_t v) { return side[v] != control; };
        const auto width =
            static_cast<size_t>(llvm::count_if(vertices, opposite));
        const auto count = n - width;
        if (width > targets.size() &&
            (count + 1) * width + 2 * (count - 1) < separate) {
          alternatives.partition = true;
          if (expand) {
            targets.clear();
            llvm::copy_if(vertices, std::back_inserter(targets), opposite);
          }
        }
      }
      // Each control must pay for its two extra CXs and one per target.
      for (auto v : targets) {
        target.set(v);
      }
      llvm::erase_if(vertices, [&](size_t u) {
        return 2 * degree(u) <= targets.size() + 2 ||
               llvm::any_of(graph[u], [&](size_t v) { return !target[v]; });
      });
      if (vertices.size() > 1) {
        llvm::sort(vertices, std::greater<>());
        llvm::sort(targets);
        groups.push_back({std::move(vertices), std::move(targets)});
      }
    }
    if (!groups.empty() || !degreeLimit) {
      return !groups.empty();
    }
    // Try reordering only if the graph admits a narrower interaction band.
    const auto vertices = cuthillMcKeeOrder(
        graph.size(), [&](size_t v) -> ArrayRef<size_t> { return graph[v]; });
    SmallVector<size_t> rank(graph.size());
    for (auto [i, v] : llvm::enumerate(vertices)) {
      rank[v] = i;
    }
    const auto key = [&](Pair edge) -> Pair {
      return std::minmax(rank[edge.first], rank[edge.second]);
    };
    const auto maxDegree = degree(std::ranges::max(vertices, {}, degree));
    size_t before = 0, after = 0;
    for (auto edge : order) {
      const auto [a, b] = std::minmax(edge.first, edge.second);
      const auto [i, j] = key(edge);
      before = std::max(before, b - a);
      after = std::max(after, j - i);
    }
    if (after >= before || after > maxDegree ||
        std::ranges::is_sorted(order, {}, key)) {
      return false;
    }
    std::ranges::sort(order, {}, key);
    return true;
  }

  void emit(std::optional<size_t> maxDegree) {
    auto* boundary = gates.back()->getNextNode();
    auto wires = llvm::map_to_vector(
        endpoints, [](const Wire& w) { return w.input->get(); });
    OpBuilder builder(boundary);
    const auto loc = gates.front()->getLoc();
    const auto cx = [&](size_t i, size_t j) {
      emitCX(builder, loc, wires[i], wires[j]);
    };
    // Retain the original phase convention, including the global phase of P.
    const auto apply = [&](size_t v, Operation* phase) {
      if (auto zz = dyn_cast<RZZOp>(phase)) {
        wires[v] = RZOp::create(builder, zz.getLoc(), wires[v], zz.getTheta())
                       .getQubitOut();
      } else {
        auto* copy = builder.clone(*phase);
        copy->replaceUsesOfWith(
            cast<UnitaryOpInterface>(phase).getInputQubit(0), wires[v]);
        wires[v] = copy->getResult(0);
      }
    };
    for (auto [v, phase] : phases) {
      apply(v, phase);
    }
    const auto emitPhase = [&](size_t u, size_t v, size_t wire) {
      auto it = pairs.find(std::minmax(u, v));
      if (it != pairs.end()) {
        for (auto* phase : it->second) {
          apply(wire, phase);
        }
        pairs.erase(it);
      }
    };
    for (auto& [controls, targets] : groups) {
      const auto n = controls.size();
      if (!targets.empty()) {
        // Consecutive control parities telescope to t XOR c[i] on each target.
        for (auto i : llvm::reverse(llvm::seq<size_t>(1, n))) {
          cx(controls[i - 1], controls[i]);
        }
        for (auto u : controls) {
          for (auto v : targets) {
            cx(u, v);
            emitPhase(u, v, v);
          }
        }
        for (size_t i = 1; i < n; ++i) {
          cx(controls[i - 1], controls[i]);
        }
        for (auto v : targets) {
          cx(controls.back(), v);
        }
        continue;
      }
      if (!maxDegree || n - 1 <= *maxDegree) {
        // Toggle each earlier x[j] XOR x[i-1] with x[i-1] XOR x[i].
        for (size_t i = 1; i < n; ++i) {
          const auto prev = controls[i - 1];
          cx(controls[i], prev);
          emitPhase(controls[i], prev, prev);
          for (auto v : ArrayRef(controls).take_front(i - 1)) {
            cx(prev, v);
            emitPhase(controls[i], v, v);
          }
        }
        for (auto v : ArrayRef(controls).drop_back()) {
          cx(controls.back(), v);
        }
        continue;
      }

      // Each row leaves adjacent differences on the previous sites.
      const auto head = controls.back();
      auto row = ArrayRef(controls).drop_back();
      for (auto [i, u] : llvm::enumerate(row)) {
        cx(row.front(), head);
        emitPhase(u, head, head);
        for (size_t j = 1; i + j < row.size(); ++j) {
          cx(row[j], row[j - 1]);
          emitPhase(u, row[i + j], row[j - 1]);
          cx(row[j - 1], row[j]);
        }
      }
      // Decode along the path. Only the head keeps its site.
      for (size_t i = row.size() - 1; i > 0; --i) {
        cx(row[i], row[i - 1]);
      }
      cx(row.front(), head);
      for (auto [i, j] :
           llvm::zip(row.take_front(row.size() / 2), llvm::reverse(row))) {
        auto swap = SWAPOp::create(builder, loc, wires[i], wires[j]);
        wires[i] = swap.getQubit0Out();
        wires[j] = swap.getQubit1Out();
      }
    }
    for (auto [u, v] : order) {
      if (pairs.empty()) {
        break;
      }
      auto it = pairs.find(std::minmax(u, v));
      if (it == pairs.end()) {
        continue;
      }
      if (auto zz = dyn_cast<RZZOp>(it->second.front());
          zz && it->second.size() == 1) {
        auto op = RZZOp::create(builder, zz.getLoc(), wires[u], wires[v],
                                zz.getTheta());
        wires[u] = op.getOutputQubit(0);
        wires[v] = op.getOutputQubit(1);
      } else {
        cx(u, v);
        for (auto* phase : it->second) {
          apply(v, phase);
        }
        cx(u, v);
      }
    }
    for (auto [wire, value] : llvm::zip_equal(endpoints, wires)) {
      wire.output.replaceAllUsesWith(value);
    }
    for (auto* gate : llvm::reverse(gates)) {
      gate->erase();
    }
  }
};

} // namespace

// Cyclic basis changes use H then S (X to Z to Y to X) or its inverse.
// Reuse the RZ and close frames inside out.
static void emitRotation(Rotation& row, bool routed) {
  auto angle = cast<RZOp>(row.angle);
  auto loc = angle.getLoc();
  OpBuilder builder(angle);
  if (row.negative) {
    angle.getThetaMutable().assign(
        builder.createOrFold<arith::NegFOp>(loc, angle.getTheta()));
  }
  const auto cx = [&](Value& a, Value& b) { emitCX(builder, loc, a, b); };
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
  angle.getQubitInMutable().set(pivot);
  pivot = angle.getQubitOut();
  builder.setInsertionPointAfter(angle);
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
static std::ptrdiff_t plan(Rotation& row, bool rootFirst) {
  size_t savings = 0;
  // One changing axis can absorb every unchanged axis of an isolated
  // pair, even when they lie outside the search window.
  if (row.isolated) {
    const auto unchanged = [](const Factor& f) {
      return f.axis == f.next->axis;
    };
    auto* pivot = llvm::find_if_not(row.factors, unchanged);
    if (pivot != row.factors.end()) {
      for (auto& f : llvm::make_filter_range(row.factors, unchanged)) {
        Run run;
        run.consider(&f, pivot, rootFirst);
        run.apply();
        savings += 2;
      }
    }
  }
  constexpr size_t window = 16;
  SmallVector<Factor*, window> active;
  for (auto* it = row.factors.begin();;) {
    while (it != row.factors.end() && active.size() < window) {
      if (it->axis != Axis::I && it->next != nullptr) {
        active.push_back(it);
      }
      ++it;
    }
    Run best;
    for (auto [i, a] : llvm::enumerate(active)) {
      for (auto* b : ArrayRef(active).take_front(i)) {
        best.consider(a, b, rootFirst);
      }
    }
    if (best.length > 1) {
      savings += 2 * (best.length - 1);
      best.apply();
      llvm::erase_if(active, [](Factor* f) {
        return f->axis == Axis::I || f->next == nullptr;
      });
    } else if (it == row.factors.end()) {
      return static_cast<std::ptrdiff_t>(savings);
    } else {
      active.erase(active.begin());
    }
  }
}

size_t countInteractions(ModuleOp moduleOp) {
  return static_cast<size_t>(llvm::count_if(
      mqt::getEntryPoint(moduleOp).front().getOps<UnitaryOpInterface>(),
      [](auto op) { return op.isTwoQubit(); }));
}

OwningOpRef<ModuleOp> forkCircuit(ModuleOp moduleOp) {
  OwningOpRef<ModuleOp> candidate = moduleOp.cloneWithoutRegions();
  candidate->getBodyRegion().takeBody(moduleOp.getBodyRegion());
  IRMapping mapping;
  candidate->getBodyRegion().cloneInto(&moduleOp.getBodyRegion(), mapping);
  return candidate;
}

static void share(Block& block, RoutingCandidates* routed = nullptr) {
  const auto preserveOriginal = [&] {
    if (routed != nullptr && !routed->pauli) {
      routed->pauli =
          forkCircuit(block.getParentOp()->getParentOfType<ModuleOp>());
    }
  };
  SmallVector<Rotation, 0> rows;
  {
    DenseSet<Operation*> claimed;
    auto angles = llvm::make_filter_range(
        block, [](Operation& op) { return isa<POp, RZOp>(op); });
    for (auto& angle : llvm::make_early_inc_range(angles)) {
      if (!angle.getOperand(0).getDefiningOp<CtrlOp>() ||
          !angle.getDiscardableAttrs().empty()) {
        continue;
      }
      auto& row = rows.emplace_back();
      row.angle = &angle;
      if (!row.read(claimed)) {
        rows.pop_back();
      } else if (rows.size() > 1 && row.cancels(rows[rows.size() - 2])) {
        preserveOriginal();
        for (auto& canceled :
             llvm::reverse(MutableArrayRef<Rotation>(rows).take_back(2))) {
          for (auto& pair : canceled.pairs) {
            claimed.erase(pair.second);
          }
          canceled.replace(/*cancel=*/true);
        }
        rows.pop_back_n(2);
      }
    }
  }
  if (routed == nullptr) {
    for (size_t i = 1; i < rows.size(); ++i) {
      rows[i].sameSupport = llvm::equal(rows[i - 1].factors, rows[i].factors,
                                        [](const Factor& a, const Factor& b) {
                                          return a.output == b.input->get();
                                        });
    }
  }
  // Consumed rows have no angle. Skip their entire span before linking
  // the remaining RZ rotations, whose input operands were updated in place.
  for (size_t i = 0; i + 1 < rows.size();) {
    const auto count =
        shareGroup(MutableArrayRef<Rotation>(rows).drop_front(i),
                   /*allToAll=*/routed == nullptr, preserveOriginal);
    i += std::max<size_t>(1, count);
  }
  llvm::erase_if(rows, [](const Rotation& row) {
    return !row.angle || !isa<RZOp>(row.angle);
  });
  if (rows.size() < 2) {
    return;
  }
  // Link both orders in one pass once all factor addresses are stable.
  auto leaves = rows;
  DenseMap<Value, std::pair<Factor*, Factor*>> following;
  const auto orders = llvm::zip_equal(rows, leaves);
  for (auto [row, back] : llvm::reverse(orders)) {
    std::ranges::reverse(back.factors);
    for (auto [f, g] :
         llvm::zip_equal(row.factors, llvm::reverse(back.factors))) {
      f.row = &row;
      g.row = &back;
      std::tie(f.next, g.next) = following.lookup(f.output);
      following[f.input->get()] = {&f, &g};
      if (g.next != nullptr) {
        g.next->row->isolated = false;
      }
      row.reachesBasisChange |=
          f.axis != Axis::Z ||
          (f.next != nullptr && f.next->row->reachesBasisChange);
    }
    const auto* next = row.factors.front().next;
    row.sameSupport = next != nullptr &&
                      row.factors.size() == next->row->factors.size() &&
                      llvm::all_of(row.factors, [&](const Factor& f) {
                        return f.next != nullptr && f.next->row == next->row;
                      });
    back.sameSupport = row.sameSupport;
    back.isolated =
        row.sameSupport && llvm::all_of(row.factors, [](const Factor& f) {
          return f.next->next == nullptr;
        });
  }
  // Each shared frame saves a CNOT pair on all but one rotation.
  std::ptrdiff_t saved = 0, extra = 0;
  for (auto [row, back] : orders) {
    if (row.reachesBasisChange && row.factors.size() > 2) {
      saved += plan(row, /*rootFirst=*/true);
      saved -= plan(back, /*rootFirst=*/false);
    }
    const auto endsInBasisChange = [](const Factor& f) {
      return f.next == nullptr && (f.axis == Axis::X || f.axis == Axis::Y);
    };
    extra += llvm::count_if(row.factors, endsInBasisChange) -
             llvm::count_if(back.factors, endsInBasisChange);
  }
  // One CNOT and one pair of basis changes each cost two wire uses.
  auto& best = saved > 0 && saved >= extra ? rows : leaves;
  const auto folded = [](const Factor& f) { return f.axis == Axis::I; };
  // A nested rewrite pays for routing the entire program. Require at
  // least as many shared links as individual parity links.
  if (!isa<func::FuncOp>(block.getParentOp())) {
    size_t links = 0, shared = 0;
    for (const auto& row : best) {
      links += row.factors.size() - 1;
      shared += static_cast<size_t>(llvm::count_if(row.factors, folded));
    }
    if (shared < links - shared) {
      return;
    }
  }
  for (auto& row : best) {
    if (llvm::any_of(row.factors, folded)) {
      preserveOriginal();
      emitRotation(row, routed != nullptr);
    }
  }
}

void sharePauliRotations(ModuleOp moduleOp) {
  for (auto func : moduleOp.getOps<func::FuncOp>()) {
    if (func.getBody().hasOneBlock()) {
      share(func.front());
    }
  }
}

RoutingCandidates prepareRotations(ModuleOp moduleOp,
                                   const CompilerTarget* target) {
  RoutingCandidates result;
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !entry.getBody().hasOneBlock() ||
      !entry.getOps<StaticOp>().empty()) {
    return result;
  }
  if (llvm::any_of(entry.front(), [](Operation& op) {
        return op.getNumRegions() != 0 && !isa<UnitaryOpInterface>(op);
      })) {
    if (target != nullptr) {
      entry.walk<WalkOrder::PreOrder>([&](Block* block) {
        auto* owner = block->getParentOp();
        if (owner != entry &&
            !isa<IfOp, IndexSwitchOp, scf::ForOp, scf::WhileOp>(owner)) {
          return WalkResult::skip();
        }
        share(*block, &result);
        return WalkResult::advance();
      });
    }
    return result;
  }
  // Keep the original plans first. A wider sweep can save logical
  // gates but require more routing on the device.
  enum class Plan : uint8_t { Default, Sweep, Partition };
  Diagonal::Alternatives alternatives;
  for (const auto plan : {Plan::Default, Plan::Sweep, Plan::Partition}) {
    if ((plan == Plan::Sweep && !alternatives.sweep) ||
        (plan == Plan::Partition && !alternatives.partition)) {
      continue;
    }
    const auto degree = target != nullptr && plan != Plan::Sweep
                            ? std::optional(target->maxDegree())
                            : std::nullopt;
    // Record operands so earlier rewrites can feed later regions. Do not
    // clone or build any gates until the whole circuit qualifies.
    auto& block = mqt::getEntryPoint(moduleOp).front();
    DenseMap<Value, size_t> path;
    SmallVector<Diagonal, 0> regions;
    Diagonal region;
    size_t eligible = 0;
    for (auto* op = &block.front(); op != nullptr; op = op->getNextNode()) {
      if (region.gates.empty() && !isa<RZZOp, CtrlOp>(op)) {
        continue;
      }
      if (region.append(op) || region.gates.empty() ||
          isa<qtensor::ExtractOp, AllocOp>(op) ||
          (op->getNumRegions() == 0 && !op->hasTrait<OpTrait::IsTerminator>() &&
           isMemoryEffectFree(op) &&
           llvm::none_of(op->getOperands(),
                         [&](Value v) { return region.live.contains(v); }))) {
        continue;
      }
      if (region.plan(degree, path, plan == Plan::Partition, alternatives)) {
        eligible += region.interactions;
        regions.push_back(std::move(region));
      }
      region = Diagonal();
    }
    if (regions.empty() ||
        (degree && 2 * eligible < countInteractions(moduleOp))) {
      // The sweep is an alternative to an eligible path plan.
      alternatives.sweep = false;
      continue;
    }
    result.direct = degree &&
                    llvm::all_of(regions,
                                 [&](const Diagonal& r) {
                                   return r.preferPath(*target);
                                 }) &&
                    eligible == placementSize(block) &&
                    llvm::is_contained(regions.back().gates,
                                       getTerminalInteraction(block, *target));
    if (!result.direct) {
      result.diagonal.push_back(forkCircuit(moduleOp));
    }
    for (auto& r : regions) {
      r.emit(degree);
    }
    if (result.direct) {
      return result;
    }
  }
  if (target != nullptr) {
    share(mqt::getEntryPoint(moduleOp).front(), &result);
  }
  return result;
}
} // namespace mlir::qco
