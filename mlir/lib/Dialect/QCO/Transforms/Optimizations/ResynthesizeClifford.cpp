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
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Mapping/Placement.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_RESYNTHESIZECLIFFORD
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {
enum class Kind : uint8_t { H, S, Sdg, X, Z, CX, RZ };
using enum Kind;

struct Gate {
  Kind kind;
  size_t first, second = 0;
  double angle = 0;

  [[nodiscard]] Gate inverse() const {
    return {kind == S ? Sdg : kind == Sdg ? S : kind, first, second, -angle};
  }
};

/// A signed Pauli in the order i^phase X^x Z^z.
struct PauliRow {
  BitVector x, z;
  unsigned phase = 0;

  PauliRow(size_t width, size_t wire, bool isX = false) : x(width), z(width) {
    (isX ? x : z).set(wire);
  }

  void conjugate(Gate gate) {
    auto [kind, a, b, angle] = gate;
    if (kind == CX) {
      x[b] = x[b] != x[a];
      z[a] = z[a] != z[b];
    } else if (kind == H) {
      const bool oldX = x[a];
      phase += oldX && z[a] ? 2U : 0U;
      x[a] = z[a];
      z[a] = oldX;
    } else if (kind == X || kind == Z) {
      phase += (kind == X ? z[a] : x[a]) ? 2U : 0U;
    } else if (x[a]) {
      phase += kind == S ? 1U : 3U;
      z.flip(a);
    }
    phase &= 3U;
  }

  // Acting on |bits> gives i^action |bits xor x>.
  [[nodiscard]] unsigned action(const BitVector& bits) const {
    unsigned result = phase;
    for (auto [l, r] : llvm::zip_equal(z.getData(), bits.getData())) {
      result += 2U * std::popcount(l & r);
    }
    return result & 3U;
  }
};
} // namespace

// Only H mixes amplitudes. A stabilizer flipping just its wire gives the
// ratio of the two inputs. If no such row exists the partner is absent.
static unsigned partner(MutableArrayRef<PauliRow> rows, const BitVector& bits,
                        size_t wire) {
  SmallVector<PauliRow*> pivots(rows.size());
  for (auto& row : rows) {
    for (int first = row.x.find_first(); first >= 0;
         first = row.x.find_first()) {
      const auto pivot =
          std::cmp_equal(first, wire) ? row.x.find_next(wire) : first;
      if (pivot < 0) {
        return row.action(bits);
      }
      auto*& basis = pivots[static_cast<size_t>(pivot)];
      if (basis == nullptr) {
        basis = &row;
        break;
      }
      row.phase = (row.action(basis->x) + basis->phase) & 3U;
      row.x ^= basis->x;
      row.z ^= basis->z;
    }
  }
  return 0; // As for ratio +1, choose output zero without changing phase.
}

// Follow one nonzero amplitude through the source and inverse replacement.
// Their Clifford parts differ only by a scalar in units of pi/4.
static unsigned relativePhase(size_t width, ArrayRef<Gate> source,
                              ArrayRef<Gate> replacement) {
  BitVector bits(width);
  auto rows = llvm::map_to_vector(llvm::seq(width),
                                  [&](size_t i) { return PauliRow(width, i); });
  unsigned phase = 0;
  const auto apply = [&](Gate gate) {
    auto [kind, a, b, angle] = gate;
    if (kind == H) {
      const auto ratio = partner(rows, bits, a);
      // For ratio -1 only output one survives. Ratios +/-i add +/-pi/4.
      const std::array shifts{0U, 1U, bits[a] ? 4U : 0U, 7U};
      phase += shifts[ratio];
      bits[a] = ratio == 2;
    } else if (kind == CX) {
      bits[b] = bits[b] != bits[a];
    } else if (kind == X) {
      bits.flip(a);
    } else if (bits[a]) {
      phase += kind == Z ? 4U : kind == S ? 2U : 6U;
    }
    llvm::for_each(rows, [&](auto& row) { row.conjugate(gate); });
  };
  llvm::for_each(source, apply);
  llvm::for_each(llvm::reverse(replacement),
                 [&](Gate g) { apply(g.inverse()); });
  return phase & 7U;
}

// Only choose sites for a block spanning every interaction before readout.
static size_t placementSize(Block& block) {
  size_t count = 0;
  bool measured = false;
  for (auto& op : block) {
    measured |= isa<MeasureOp>(op);
    auto gate = dyn_cast<UnitaryOpInterface>(op);
    if (isa<ResetOp, DelayOp, BarrierOp>(op) ||
        (op.getNumRegions() != 0 && !isa<CtrlOp>(op)) ||
        (gate &&
         ((measured && !isa<GPhaseOp>(op)) || gate.getNumQubits() > 2))) {
      return 0;
    }
    count += static_cast<size_t>(gate && gate.isTwoQubit());
  }
  return count;
}

namespace {
struct CliffordBlock {
  SmallVector<Gate> source, gates;
  SmallVector<Operation*> ops;
  SmallVector<Value> inputs, outputs;
  DenseMap<Value, size_t> live;
  SmallVector<size_t> levels, sites;
  DenseSet<std::pair<size_t, size_t>> distinct;
  SmallVector<std::pair<size_t, Gate>> rotations;
  unsigned phase = 0;
  size_t entanglers = 0;
  bool marginal = false;
  const CompilerTarget* terminalTarget = nullptr;
  SmallVector<std::pair<size_t, size_t>> exchanges;

  // Each pair of inverse X and Z images anticommutes on an odd number of
  // inputs. Each input occurs an odd number of times, too, since symplectic
  // inversion transposes the 2x2 blocks and exchanges X and Z. A unique
  // anticommuting input per output therefore defines a permutation.
  void extractPermutation(MutableArrayRef<PauliRow> rows, bool allToAll,
                          size_t budget) {
    const auto n = inputs.size();
    SmallVector<size_t> wires;
    size_t coupled = 0;
    for (size_t i = 0; i < n; ++i) {
      const auto& x = rows[2 * i];
      const auto& z = rows[2 * i + 1];
      auto pivots = x.x;
      pivots &= z.z;
      auto cross = x.z;
      cross &= z.x;
      pivots ^= cross;
      if (pivots.count() != 1) {
        return;
      }
      wires.push_back(static_cast<size_t>(pivots.find_first()));
      auto support = x.x;
      support |= x.z;
      support |= z.x;
      support |= z.z;
      coupled += static_cast<size_t>(support.count() > 1);
    }
    // A single interacting pair fits on an edge. For larger blocks require
    // direct placement with no idle wires. At least half the budget must
    // come from source gates after discounting local fusion.
    if (!allToAll && coupled > 2 &&
        (coupled != n || budget > 2 * (entanglers / 3))) {
      return;
    }
    for (size_t i = 0; i < n; ++i) {
      while (wires[i] != i) {
        const auto j = wires[i];
        exchanges.emplace_back(i, j);
        std::swap(wires[i], wires[j]);
        std::swap(rows[2 * i], rows[2 * j]);
        std::swap(rows[2 * i + 1], rows[2 * j + 1]);
        // Keep the scalar phase and trailing rotation axes in the same order.
        source.append({{CX, i, j}, {CX, j, i}, {CX, i, j}});
      }
    }
    if (coupled <= 2 && !exchanges.empty()) {
      sites.clear();
    }
  }

  // A complete CZ layer equals S on each wire and Sdg on their parity.
  // Compute and uncompute the parity in logarithmic depth. Charge each CX
  // for two possible basis changes before replacing the pairwise gates.
  void extractParityPhase(MutableArrayRef<PauliRow> rows, size_t& budget) {
    const auto n = inputs.size();
    const auto cost = 2 * (n - 1);
    if (distinct.size() <= 3 * cost + n + 1) {
      return;
    }
    for (size_t i = 0; i < n; ++i) {
      const auto& x = rows[2 * i];
      // Z stays local. X gains Z on every other wire. Allow local phases.
      if (rows[2 * i + 1].x.any() || !x.x[i] || x.x.count() != 1 ||
          x.z.count() != n - static_cast<size_t>(!x.z[i])) {
        return;
      }
    }
    for (size_t d = 1; d < n; d *= 2) {
      for (size_t i = d; i < n; i += 2 * d) {
        gates.push_back({CX, i, i - d});
      }
    }
    gates.push_back({Sdg, 0});
    for (auto i = gates.size() - 1; i > 0; --i) {
      gates.push_back(gates[i - 1]);
    }
    budget -= cost;
    for (auto gate : gates) {
      llvm::for_each(rows, [&](auto& row) { row.conjugate(gate); });
    }
  }

  bool collect(UnitaryOpInterface op) {
    auto args = op.getInputQubits();
    if (args.empty() || args.size() > 2) {
      return isa<GPhaseOp>(op);
    }
    const auto a = live.lookup_or(args[0], inputs.size());
    if (args.size() == 1 && a == inputs.size()) {
      return true; // Leave leading gates and disjoint spectators in place.
    }
    const auto next = inputs.size() + static_cast<size_t>(a == inputs.size());
    const auto b = args.size() == 2 ? live.lookup_or(args[1], next) : 0;
    if (!append(op, a, b)) {
      return false;
    }
    for (auto [i, input] : llvm::enumerate(args)) {
      const auto w = i == 0 ? a : b;
      if (w == inputs.size()) {
        inputs.push_back(input);
        outputs.emplace_back();
        levels.push_back(0);
      }
      live.erase(input);
      outputs[w] = op.getOutputQubit(i);
      live.try_emplace(outputs[w], w);
    }
    if (args.size() == 2) {
      ++entanglers;
      distinct.insert(std::minmax(a, b));
      levels[a] = levels[b] = 1 + std::max(levels[a], levels[b]);
    }
    ops.push_back(op.getOperation());
    return true;
  }

  bool append(UnitaryOpInterface op, size_t a, size_t b) {
    if (auto ctrl = dyn_cast<CtrlOp>(op.getOperation())) {
      auto& body = *ctrl.getBody();
      if (ctrl.getNumControls() != 1 || ctrl.getNumTargets() != 1 ||
          !llvm::hasSingleElement(body.without_terminator())) {
        return false;
      }
      auto& inner = body.front();
      if (isa<XOp>(inner)) {
        source.push_back({CX, a, b});
      } else if (isa<YOp, ZOp>(inner)) {
        const Gate basis{isa<YOp>(inner) ? Sdg : H, b};
        source.append({basis, {CX, a, b}, basis.inverse()});
      } else {
        return false;
      }
    } else if (isa<SWAPOp>(op)) {
      source.append({{CX, a, b}, {CX, b, a}, {CX, a, b}});
    } else if (isa<HOp, XOp, ZOp>(op)) {
      source.push_back({isa<HOp>(op) ? H : isa<XOp>(op) ? X : Z, a});
    } else if (isa<YOp>(op)) {
      source.append({{Z, a}, {X, a}});
      phase += 2;
    } else if (isa<SOp, SdgOp, SXOp, SXdgOp, RXOp, RYOp, RZOp, POp>(op)) {
      int turns = isa<SOp, SXOp>(op) ? 1 : -1;
      double angle = 0;
      if (op.getNumParams() != 0) {
        const auto value = mqt::valueToConstantDouble(op.getParameter(0));
        if (!value) {
          return false;
        }
        angle = *value;
        turns = -4;
        while (turns <= 4 && angle != turns * (std::numbers::pi / 2)) {
          ++turns;
        }
        if (isa<POp>(op) && turns > 4) {
          return false;
        }
        if (!isa<POp>(op) && turns <= 4) {
          phase -= static_cast<unsigned>(turns);
        }
      }
      const auto begin = source.size();
      if (isa<RYOp>(op)) {
        source.append({{Sdg, a}, {H, a}});
      } else if (isa<RXOp, SXOp, SXdgOp>(op)) {
        source.push_back({H, a});
      }
      const auto end = source.size();
      if (turns > 4) {
        rotations.emplace_back(end, Gate{RZ, a, 0, angle});
      } else if (turns % 4 != 0) {
        constexpr std::array phases{S, Z, Sdg};
        source.push_back({phases[(turns + 4) % 4 - 1], a});
      }
      for (auto i = end; i > begin; --i) {
        source.push_back(source[i - 1].inverse());
      }
    } else {
      return false;
    }
    return true;
  }

  /// Collect parity along a path when no site can host a fan-in.
  ///
  /// Uncompute both arms after toggling the hub. Reversing every CNOT
  /// implements the dual fan-out by conjugation with local Hadamards.
  bool planFan(const CompilerTarget& target) {
    const auto degree = target.maxDegree();
    // Leave dense blocks to tableau synthesis. Distinct interactions
    // ensure that no leaf occurs twice along either arm.
    if (entanglers > inputs.size() || entanglers <= degree ||
        distinct.size() != entanglers || !rotations.empty() || degree < 2) {
      return false;
    }
    for (size_t i = 0; i + degree < source.size(); ++i) {
      const auto hub = source[i];
      if (hub.kind != CX || source[i + 1].kind != CX) {
        continue;
      }
      const bool fanIn = source[i + 1].second == hub.second;
      const auto fan = ArrayRef(source).drop_front(i).take_while([&](Gate g) {
        return g.kind == CX &&
               (fanIn ? g.second == hub.second : g.first == hub.first);
      });
      if (fan.size() <= degree) {
        // Only the last edge can start a fan in the other direction.
        i += fan.size() > 1 ? fan.size() - 2 : 0;
        continue;
      }
      gates.append(source.begin(), source.begin() + i);
      // Center the hub to allow both arms to execute in parallel.
      const auto arm = [&](ArrayRef<Gate> part) {
        const auto begin = gates.size();
        for (size_t i = 1; i < part.size(); ++i) {
          gates.push_back(fanIn ? Gate{CX, part[i - 1].first, part[i].first}
                                : Gate{CX, part[i].second, part[i - 1].second});
        }
        const auto end = gates.size();
        gates.push_back(part.back());
        for (auto i = end; i > begin; --i) {
          gates.push_back(gates[i - 1]);
        }
      };
      const auto half = fan.size() / 2;
      arm(fan.take_front(half));
      arm(fan.drop_front(half));
      gates.append(source.begin() + i + fan.size(), source.end());
      phase &= 7U;
      return true;
    }
    return false;
  }

  bool plan(const CompilerTarget* target, bool preserve) {
    const auto n = inputs.size();
    // Bound cubic tableau work and commuting rotations by input size.
    if ((terminalTarget == nullptr && n < 3) || entanglers <= n ||
        rotations.size() > n || rotations.size() * n > entanglers ||
        n * n * n > 4096ULL * entanglers) {
      return false;
    }
    SmallVector<SmallVector<size_t>> graph;
    auto budget = entanglers;
    auto maxDepth = *llvm::max_element(levels);
    if (target != nullptr && entanglers > 3 * n && n <= target->numSites()) {
      // Leave independent pairs to two-qubit fusion.
      if (distinct.size() + 1 < n) {
        return false;
      }
      // Breadth-first numbering keeps every prefix connected.
      graph.resize(n);
      sites.push_back(0);
      SmallVector<size_t> local(target->numSites(), n);
      local[0] = 0;
      size_t edges = 0;
      for (size_t i = 0; i < n; ++i) {
        for (auto v : target->explicitNeighbours(sites[i])) {
          auto& id = local[v];
          if (id == n && sites.size() < n) {
            id = sites.size();
            sites.push_back(v);
          }
          if (id < n) {
            graph[i].push_back(id);
            edges += static_cast<size_t>(i < id);
          }
        }
      }
      // Discount local fusion and allow one routing SWAP per excess pair.
      if (distinct.size() <= edges && maxDepth < n) {
        return false;
      }
      budget = entanglers / 3 +
               3 * (distinct.size() - std::min<size_t>(edges, distinct.size()));
      maxDepth *= 2;
    }
    return reduce(graph, budget, maxDepth, preserve);
  }

  // Eliminate the inverse tableau on the connected prefix.
  bool reduce(ArrayRef<SmallVector<size_t>> graph, size_t budget,
              size_t maxDepth, bool preserve) {
    const auto width = inputs.size();
    auto rows = llvm::map_to_vector(llvm::seq(2 * width), [&](size_t i) {
      return PauliRow(width, i / 2, i % 2 == 0);
    });
    for (auto gate : llvm::reverse(source)) {
      const auto inverse = gate.inverse();
      llvm::for_each(rows, [&](auto& row) { row.conjugate(inverse); });
    }
    if (terminalTarget != nullptr) {
      const bool allToAll = terminalTarget->connectivityKind() ==
                            CompilerTarget::Connectivity::Kind::AllToAll;
      extractPermutation(rows, allToAll, budget);
      if (allToAll) {
        extractParityPhase(rows, budget);
      } else if (sites.empty()) {
        graph = {};
      }
    }
    if (width < 3 && exchanges.empty()) {
      return false;
    }
    SmallVector<size_t> order, waiting, parent;
    const auto eliminate = [&](size_t pivot, PauliRow& row, bool zRow) {
      const bool rotation = rows.empty();
      auto active =
          rotation ? MutableArrayRef<PauliRow>(row) : MutableArrayRef(rows);
      const auto emit = [&](Gate gate) {
        gates.push_back(gate);
        llvm::for_each(active, [&](auto& r) { r.conjugate(gate); });
      };
      auto support = row.x;
      support |= row.z;
      for (auto wire : support.set_bits()) {
        if (row.x[wire] && row.z[wire]) {
          emit({Sdg, wire});
        }
        if (zRow ? row.x[wire] : row.z[wire]) {
          emit({H, wire});
        }
      }
      const auto& bits = zRow ? row.z : row.x;
      order.assign(1, pivot);
      if (graph.empty()) {
        // Use a binary tree instead of serializing every CX on the pivot.
        llvm::append_range(order, support.reset(pivot).set_bits());
      } else if (!bits[pivot] || bits.count() != 1) {
        // Visit occupied neighbors first. Cross idle sites only as needed.
        const auto n = rotation ? width : pivot + 1;
        parent.assign(n, n);
        parent[pivot] = pivot;
        waiting.clear();
        for (size_t i = 0, k = 0; i < order.size(); ++i) {
          const auto u = order[i];
          for (auto v : graph[u]) {
            if (v < n && parent[v] == n) {
              parent[v] = u;
              (bits[v] ? order : waiting).push_back(v);
            }
          }
          if (i + 1 == order.size() && k < waiting.size()) {
            order.push_back(waiting[k++]);
          }
        }
      }
      while (order.size() > 1) {
        const auto child = order.pop_back_val();
        if (!bits[child]) {
          continue;
        }
        const auto p =
            graph.empty() ? order[(order.size() - 1) / 2] : parent[child];
        const auto cost = (bits[p] ? 1U : 2U) * (rotation ? 2U : 1U);
        if (cost >= budget) {
          return false;
        }
        budget -= cost;
        if (!bits[p]) {
          emit({CX, zRow ? p : child, zRow ? child : p});
        }
        emit({CX, zRow ? child : p, zRow ? p : child});
      }
      return bits[pivot] && bits.count() == 1;
    };
    for (size_t i = width; i-- > 0;) {
      auto& x = rows[2 * i];
      auto& z = rows.back();
      if (!eliminate(i, z, true) || !eliminate(i, x, false)) {
        return false;
      }
      if (z.phase != 0) {
        gates.push_back({X, i});
      }
      if (x.phase != 0) {
        gates.push_back({Z, i});
      }
      rows.truncate(2 * i);
    }
    const auto end = gates.size();
    // Factor each rotation through the remaining Clifford gates in order.
    for (auto [index, gate] : rotations) {
      PauliRow axis(width, gate.first);
      llvm::for_each(llvm::drop_begin(source, index),
                     [&](Gate next) { axis.conjugate(next); });
      const auto begin = gates.size();
      const auto pivot =
          static_cast<size_t>((axis.x.any() ? axis.x : axis.z).find_first());
      if (!eliminate(pivot, axis, true)) {
        return false;
      }
      const auto last = gates.size();
      gates.push_back(
          {RZ, pivot, 0, axis.phase == 2 ? -gate.angle : gate.angle});
      for (size_t i = last; i > begin; --i) {
        gates.push_back(gates[i - 1].inverse());
      }
    }
    const auto pairs = distinct.size();
    llvm::fill(levels, 0);
    for (auto [kind, a, b, angle] : gates) {
      if (kind == CX) {
        distinct.insert(std::minmax(a, b));
        levels[a] = levels[b] = 1 + std::max(levels[a], levels[b]);
      }
    }
    if (*llvm::max_element(levels) > maxDepth) {
      return false;
    }
    // A move for each new pair could consume the remaining saving.
    marginal = distinct.size() - pairs >= budget;
    auto prefix = ArrayRef(gates).take_front(end);
    phase = preserve ? (phase + relativePhase(width, source, prefix)) & 7U : 0;
    return true;
  }

  // Use the device graph to choose the interactions in the new circuit,
  // but leave placement to the mapper. Clone only on a successful plan.
  [[nodiscard]] OwningOpRef<ModuleOp>
  connectedCopy(ModuleOp moduleOp, const CompilerTarget& target,
                bool preserve) const {
    auto network = *this;
    // Keep the output order. The ordinary pass handles wire permutations.
    network.terminalTarget = nullptr;
    if (!network.plan(&target, preserve) || network.sites.empty()) {
      return {};
    }
    OwningOpRef<ModuleOp> copy = moduleOp.cloneWithoutRegions();
    IRMapping mapping;
    moduleOp.getBodyRegion().cloneInto(&copy->getBodyRegion(), mapping);
    for (auto& op : network.ops) {
      op = mapping.lookup(op);
    }
    for (auto& input : network.inputs) {
      input = mapping.lookup(input);
    }
    for (auto& output : network.outputs) {
      output = mapping.lookup(output);
    }
    network.replace();
    return copy;
  }

  void replace() {
    // All interleaved extracts dominate the last interaction.
    IRRewriter rewriter(ops.back());
    const auto loc = ops.front()->getLoc();
    if (phase != 0) {
      GPhaseOp::create(rewriter, loc, phase * (std::numbers::pi / 4));
    }
    auto wires = inputs;
    for (auto [kind, a, b, angle] : gates) {
      auto& q = wires[a];
      if (kind == CX) {
        auto cx = CtrlOp::create(rewriter, loc, q, wires[b], [&](Value v) {
          return XOp::create(rewriter, loc, v).getQubitOut();
        });
        q = cx.getOutputControl(0);
        wires[b] = cx.getOutputTarget(0);
      } else if (kind == RZ) {
        q = RZOp::create(rewriter, loc, q, angle).getQubitOut();
      } else if (kind == H) {
        q = HOp::create(rewriter, loc, q).getQubitOut();
      } else if (kind == S) {
        q = SOp::create(rewriter, loc, q).getQubitOut();
      } else if (kind == Sdg) {
        q = SdgOp::create(rewriter, loc, q).getQubitOut();
      } else if (kind == X) {
        q = XOp::create(rewriter, loc, q).getQubitOut();
      } else {
        q = ZOp::create(rewriter, loc, q).getQubitOut();
      }
    }
    for (auto [i, j] : llvm::reverse(exchanges)) {
      auto swap = SWAPOp::create(rewriter, loc, wires[i], wires[j]);
      wires[i] = swap.getQubit0Out();
      wires[j] = swap.getQubit1Out();
    }
    rewriter.replaceAllUsesWith(outputs, wires);
    llvm::for_each(llvm::reverse(ops), [&](auto* op) { rewriter.eraseOp(op); });
  }
};

struct ResynthesizeCliffordPass final
    : impl::ResynthesizeCliffordBase<ResynthesizeCliffordPass> {
  using Base::Base;

  SmallVectorImpl<OwningOpRef<ModuleOp>>* alternatives = nullptr;
  CliffordCandidates* routing = nullptr;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    auto entry = mqt::getEntryPoint(moduleOp);
    const CompilerTarget* topology = nullptr;
    const CompilerTarget* calibrated = nullptr;
    bool preservePhase = true;
    const CompilerTarget* permutationTarget = nullptr;
    if (useTarget) {
      const auto& analysis = getAnalysis<TargetEnvironmentAnalysis>();
      if (!analysis) {
        moduleOp.emitError() << analysis.error();
        return signalPassFailure();
      }
      const auto& env = analysis.environment();
      const auto& target = env.target();
      auto bases = target.synthesisEntanglers();
      using enum CompilerTarget::NativeOperations::Kind;
      if ((entry && !entry.getOps<StaticOp>().empty()) ||
          (target.hasDeviceConstraints() && target.placeableSiteSubset()) ||
          (bases.empty() && target.nativeOperationsKind() != Unrestricted)) {
        return markAllAnalysesPreserved();
      }
      preservePhase = !env.dropsGlobalPhases();
      if (target.hasDeviceConstraints()) {
        permutationTarget = &target;
      }
      // The unprojected device owns MOVE and calibration data.
      auto device =
          moduleOp->getAttrOfType<mqt::TargetEnvAttr>(mqt::TargetEnvAttr::name)
              .getCompilationTarget();
      using enum CompilerTarget::GateKind;
      using Connectivity = CompilerTarget::Connectivity::Kind;
      if (target.connectivityKind() == Connectivity::Explicit &&
          bases.size() == 1 &&
          (bases.front().gate == CX || bases.front().gate == CZ) &&
          llvm::none_of(device.getOperations(), [](auto op) {
            auto name =
                op.getCanonicalName() ? op.getCanonicalName() : op.getName();
            return name.getValue().trim().equals_insensitive("move");
          })) {
        if (llvm::any_of(
                device.getSites(),
                [](auto site) { return site.getT1() || site.getT2(); }) ||
            llvm::any_of(device.getOperations(), [](auto op) {
              return llvm::any_of(op.getSiteTuples(),
                                  [](auto t) { return t.getFidelity(); });
            })) {
          calibrated = &target;
        } else {
          topology = &target;
        }
      }
    }
    OwningOpRef<ModuleOp> original;
    size_t oversizedFans = 0;
    bool changed = false;
    const bool prepared = entry && entry.getBody().hasOneBlock() &&
                          moduleOp->hasAttr(mqt::kSourceQubitCountAttr) &&
                          llvm::hasSingleElement(*moduleOp.getBody());
    auto result = moduleOp.walk([&](Block* block) {
      if (!llvm::hasNItemsOrMore(*block, 4) ||
          mayBeGraphRegion(*block->getParent())) {
        return WalkResult::advance();
      }
      const bool top = entry && block->getParentOp() == entry;
      const auto count =
          prepared && top && topology ? placementSize(*block) : 0;
      // Barriers and mid-circuit readout prevent direct placement, but a
      // straight-line entry block can still be compared after routing.
      const bool compare =
          alternatives != nullptr && prepared && top &&
          (count != 0 || llvm::none_of(*block, [](Operation& op) {
             return op.getNumRegions() != 0 && !isa<UnitaryOpInterface>(op);
           }));
      auto* last = top && prepared && permutationTarget != nullptr
                       ? getTerminalInteraction(*block, *permutationTarget)
                       : nullptr;
      SmallVector<CliffordBlock, 0> deferred;
      DenseMap<Value, Value> origins;
      CliffordBlock region;
      for (Operation& op : llvm::make_early_inc_range(*block)) {
        if (auto gate = dyn_cast<UnitaryOpInterface>(op)) {
          // Leave trailing local gates to single-qubit synthesis.
          if ((count != 0 && region.entanglers == count) ||
              region.collect(gate)) {
            // Later rotations are local. Their axes follow the permutation
            // through the same conjugation as in ordinary resynthesis.
            if (&op == last && region.rotations.empty()) {
              region.terminalTarget = permutationTarget;
            }
            continue;
          }
        } else if (isa<qtensor::ExtractOp, qtensor::AllocOp, AllocOp>(op) ||
                   (op.getNumRegions() == 0 &&
                    !op.hasTrait<OpTrait::IsTerminator>() &&
                    isMemoryEffectFree(&op) &&
                    llvm::none_of(op.getOperands(), [&](Value v) {
                      return region.live.contains(v);
                    }))) {
          continue;
        }
        if (region.ops.empty()) {
          continue;
        }
        // Only a dense Clifford spanning all two-qubit interactions can use
        // the connected plan. Check coverage at most once, even if the
        // program has many small Clifford blocks.
        if (routing && calibrated && top && prepared && !changed &&
            region.rotations.empty() &&
            region.entanglers > 3 * region.inputs.size()) {
          if (placementSize(*block) == region.entanglers) {
            routing->connected =
                region.connectedCopy(moduleOp, *calibrated, preservePhase);
          }
          calibrated = nullptr;
        }
        const auto* graph = count == region.entanglers ? topology : nullptr;
        // The path uses more logical gates. Only consider it when the
        // original will be compared with the routed result.
        const bool fan =
            compare && permutationTarget && region.planFan(*permutationTarget);
        if (fan || region.plan(graph, !top || preservePhase)) {
          oversizedFans += static_cast<size_t>(fan);
          if (((!changed && !original) || !region.sites.empty()) &&
              failed(verifyLinearity(moduleOp, origins))) {
            return WalkResult::interrupt();
          }
          // A shorter logical circuit may need more SWAPs. Save the input
          // only once, and only if the mapper still has to choose sites.
          if (compare && !original && !changed && region.sites.empty()) {
            original = moduleOp.clone();
          }
          if (compare && count > region.entanglers &&
              region.exchanges.empty() && region.marginal) {
            deferred.push_back(std::move(region));
            region = CliffordBlock();
            continue;
          }
          region.replace();
          changed = true;
          if (!region.exchanges.empty() || !region.sites.empty()) {
            break;
          }
        }
        region = CliffordBlock();
      }
      const bool terminal = !region.exchanges.empty();
      // Save at most one intermediate circuit, regardless of block count.
      // Replace consumers before producers so their saved inputs stay live.
      if (!deferred.empty()) {
        if (changed && alternatives != nullptr) {
          auto& partial = alternatives->emplace_back(moduleOp.clone());
          if (terminal &&
              failed(elidePermutations(*partial, /*terminalOnly=*/true))) {
            return WalkResult::interrupt();
          }
        }
        for (auto& pending : llvm::reverse(deferred)) {
          pending.replace();
        }
        changed = true;
      }
      if (terminal &&
          failed(elidePermutations(moduleOp, /*terminalOnly=*/true))) {
        return WalkResult::interrupt();
      }
      if (!region.sites.empty()) {
        DenseMap<Value, size_t> layout;
        for (auto [input, site] :
             llvm::zip_equal(region.inputs, region.sites)) {
          layout.try_emplace(origins.lookup_or(input, input), site);
        }
        if (failed(placeOnSites(entry, *topology, std::move(layout)))) {
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return signalPassFailure();
    }
    if (original) {
      if (routing != nullptr) {
        routing->oversizedFans = oversizedFans;
      }
      // Terminal SWAPs can change the output layout. Keep each circuit's
      // attributes with its body and the original program as the incumbent.
      auto& full = alternatives->emplace_back(moduleOp.cloneWithoutRegions());
      full->getBodyRegion().takeBody(moduleOp.getBodyRegion());
      moduleOp->setAttrs((*original)->getAttrDictionary());
      moduleOp.getBodyRegion().takeBody(original->getBodyRegion());
    }
    if (!changed) {
      markAllAnalysesPreserved();
    }
  }
};
} // namespace

static std::unique_ptr<Pass>
createForRouting(SmallVectorImpl<OwningOpRef<ModuleOp>>& alternatives,
                 CliffordCandidates* routing) {
  auto pass = std::make_unique<ResynthesizeCliffordPass>(
      ResynthesizeCliffordOptions{.useTarget = true});
  pass->alternatives = &alternatives;
  pass->routing = routing;
  return pass;
}

std::unique_ptr<Pass> createResynthesizeCliffordForRouting(
    SmallVectorImpl<OwningOpRef<ModuleOp>>& alternatives) {
  return createForRouting(alternatives, nullptr);
}

std::unique_ptr<Pass>
createResynthesizeCliffordForRouting(CliffordCandidates& candidates) {
  return createForRouting(candidates.logical, &candidates);
}
} // namespace mlir::qco
