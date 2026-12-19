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
#include "mqt/Dialect/QCO/Transforms/Mapping/Placement.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <optional>
#include <tuple>
#include <utility>

namespace mlir::qco {
using EmbeddingGraph = SmallVector<SmallVector<size_t, 4>, 0>;

// Turn one cycle into a cycle one edge shorter with a leaf at the junction.
// Return the other end of the edge removed from wire zero.
static std::optional<size_t> shortenCycle(EmbeddingGraph& graph) {
  if (graph.size() < 4 || llvm::any_of(graph, [](const auto& edges) {
        return edges.size() != 2;
      })) {
    return std::nullopt;
  }
  size_t previous = 0;
  size_t current = graph[0].front();
  size_t length = 1;
  while (current != 0) {
    ++length;
    const auto& edges = graph[current];
    const auto next = edges.front() == previous ? edges.back() : edges.front();
    previous = current;
    current = next;
  }
  if (length != graph.size()) {
    return std::nullopt;
  }
  const auto junction = graph[0].front();
  graph[junction].push_back(previous);
  graph[0].pop_back();
  std::ranges::replace(graph[previous], size_t{0}, junction);
  return previous;
}

namespace {
struct Embedding {
  const EmbeddingGraph& graph;
  EmbeddingGraph adjacent;
  SmallVector<BitVector, 0> sites;
  SmallVector<size_t> reach;
  BitVector used;
  BitVector unbound;
  SmallVector<std::pair<size_t, BitVector>, 0> undo;
  size_t maxDegree;
  MutableArrayRef<TreeVertex> tree;
  bool truncated = false;
  size_t bestDepth = 0;
  SmallVector<size_t> bestLayout;

  Embedding(const EmbeddingGraph& edges, const CompilerTarget& target)
      : graph(edges), adjacent(target.numSites()), used(adjacent.size()),
        unbound(graph.size()), maxDegree(target.maxDegree()) {
    for (const auto& [a, b] : target.interactionCouplings()) {
      const auto x = *target.vertexForSite(a);
      const auto y = *target.vertexForSite(b);
      adjacent[x].push_back(y);
      adjacent[y].push_back(x);
    }
  }

  bool initialize() {
    // At every degree threshold, each wire needs a distinct site with at
    // least that many neighbors. Reuse the initial masks across wires.
    SmallVector<size_t> need(maxDegree + 1, 0);
    for (const auto& neighbors : graph) {
      ++need[neighbors.size()];
    }
    SmallVector<BitVector, 0> masks(maxDegree + 1);
    size_t count = 0;
    for (size_t degree = maxDegree; degree > 0; --degree) {
      if (need[degree] == 0) {
        continue;
      }
      auto& mask = masks[degree];
      mask.resize(adjacent.size());
      for (const auto [site, links] : llvm::enumerate(adjacent)) {
        if (links.size() >= degree) {
          mask.set(site);
        }
      }
      count += need[degree];
      if (mask.count() < count) {
        return false;
      }
    }
    for (const auto [wire, neighbors] : llvm::enumerate(graph)) {
      sites.push_back(masks[neighbors.size()]);
      size_t score = 0;
      for (const auto other : neighbors) {
        score += graph[other].size();
      }
      reach.push_back(score);
      if (!neighbors.empty()) {
        unbound.set(wire);
      }
    }
    return true;
  }

  // Propagate the adjacency constraint through small candidate sets.
  // The immediate neighbors are always checked, even if the separate
  // budget for longer-range propagation runs out.
  bool assign(size_t wire, size_t site, size_t& probes) {
    BitVector possible(adjacent.size());
    for (const auto next : adjacent[site]) {
      possible.set(next);
    }
    possible.reset(used);
    const auto needed =
        llvm::count_if(graph[wire], [&](size_t v) { return unbound[v]; });
    if (std::cmp_less(possible.count(), needed)) {
      return false;
    }
    BitVector changed(graph.size());
    for (;;) {
      for (const auto other : graph[wire]) {
        if (!unbound[other] || sites[other].subsetOf(possible)) {
          continue;
        }
        if (!sites[other].anyCommon(possible)) {
          return false;
        }
        undo.emplace_back(other, sites[other]);
        sites[other] &= possible;
        if (sites[other].count() <= maxDegree) {
          changed.set(other);
        }
      }
      if (changed.none() || probes == 0) {
        return true;
      }
      --probes;
      wire = static_cast<size_t>(changed.find_first());
      changed.reset(wire);
      possible.reset();
      for (const auto candidate : sites[wire].set_bits()) {
        for (const auto next : adjacent[candidate]) {
          possible.set(next);
        }
      }
      possible.reset(used);
    }
  }

  // Forced placements first, then the wire with the most constraints
  // per free site. Weight a wire by the size of its neighborhood and
  // increase the weight whenever we have to backtrack past it.
  [[nodiscard]] size_t select(ArrayRef<size_t> weight) const {
    size_t best = 0;
    size_t bestCount = 0;
    const auto rank = [&](size_t wire, size_t otherCount) {
      return std::tuple{weight[wire] * otherCount, weight[wire], reach[wire]};
    };
    for (const auto wire : unbound.set_bits()) {
      size_t count = 0;
      for (auto [all, taken] :
           llvm::zip_equal(sites[wire].getData(), used.getData())) {
        count += std::popcount(all & ~taken);
      }
      if (count <= 1) {
        return wire;
      }
      if (bestCount == 0 || rank(wire, bestCount) > rank(best, count)) {
        best = wire;
        bestCount = count;
      }
    }
    return best;
  }

  // Leave well-connected sites free for later assignments.
  [[nodiscard]] size_t selectSite(const BitVector& choices) const {
    const auto degree = [&](size_t site) {
      return llvm::count_if(adjacent[site],
                            [&](size_t next) { return !used[next]; });
    };
    auto best = static_cast<size_t>(choices.find_first());
    auto fewest = degree(best);
    for (const auto other : llvm::drop_begin(choices.set_bits())) {
      if (fewest == 0) {
        break;
      }
      if (const auto count = degree(other); count < fewest) {
        fewest = count;
        best = other;
      }
    }
    return best;
  }

  // Grow breadth first from the root, using the tree as its own queue.
  // Any connected extension works because the other wires are isolated.
  bool grow(MutableArrayRef<size_t> layout) {
    auto first = tree.size() - 1;
    for (size_t next = tree.size(); next > first;) {
      const auto parent = --next;
      for (const auto site : adjacent[layout[tree[parent].wire]]) {
        if (used.test(site)) {
          continue;
        }
        auto& child = tree[--first];
        child.parent = parent;
        layout[child.wire] = site;
        used.set(site);
        if (first == 0) {
          return true;
        }
      }
    }
    for (const auto& v : tree.drop_back().drop_front(first)) {
      used.reset(std::exchange(layout[v.wire], layout.size()));
    }
    return false;
  }

  bool search(SmallVectorImpl<size_t>& layout, size_t& budget,
              std::optional<size_t> omitted, bool reverse) {
    struct Frame {
      size_t wire;
      size_t mark;
      BitVector choices;
    };
    SmallVector<Frame, 0> stack;
    auto weight = llvm::map_to_vector(reach, [](size_t n) { return n + 1; });
    const size_t active = unbound.count();
    const size_t idle = graph.size() - active;
    size_t limit = idle;
    size_t probes = llvm::SaturatingMultiply(budget, maxDegree);
    while (unbound.any()) {
      const auto wire = select(weight);
      stack.emplace_back(wire, undo.size(), sites[wire]).choices.reset(used);
      unbound.reset(wire);
      for (;;) {
        auto& step = stack.back();
        while (undo.size() > step.mark) {
          auto [v, old] = undo.pop_back_val();
          sites[v] = std::move(old);
        }
        auto& site = layout[step.wire];
        if (site != layout.size()) {
          used.reset(site);
          site = layout.size();
        }
        const bool exhausted =
            stack.size() == 1 ? budget < graph.size() : budget <= limit;
        if (step.choices.none() || exhausted) {
          truncated |= step.choices.any();
          ++weight[step.wire];
          if (stack.size() > bestDepth + 1) {
            bestDepth = stack.size() - 1;
            bestLayout.assign(layout);
          }
          unbound.set(step.wire);
          stack.pop_back();
          if (stack.empty()) {
            return false;
          }
          continue;
        }
        // Split the first search among starting sites. On a restart,
        // visit sites in reverse order and allow deeper backtracking.
        if (stack.size() == 1 && !reverse) {
          limit =
              budget - std::max(active, (budget - idle) / step.choices.count());
        }
        --budget;
        site = reverse ? static_cast<size_t>(step.choices.find_last())
                       : selectSite(step.choices);
        step.choices.reset(site);
        used.set(site);
        if (assign(step.wire, site, probes) &&
            (!omitted || unbound.any() ||
             !llvm::is_contained(adjacent[layout[0]], layout[*omitted])) &&
            (tree.size() < 2 || unbound.any() || grow(layout))) {
          break;
        }
      }
    }
    budget -= idle;
    return true;
  }
};
} // namespace

std::optional<SmallVector<size_t>>
findTopologyLayout(ArrayRef<SmallVector<Interaction>> graph,
                   const CompilerTarget& target, size_t& budget, size_t cutoff,
                   bool attachLeaf, SmallVectorImpl<size_t>* partial,
                   MutableArrayRef<TreeVertex> tree) {
  if (partial != nullptr) {
    partial->clear();
  }
  if (graph.size() > target.numSites() || graph.size() > budget) {
    return std::nullopt;
  }
  if (target.connectivityKind() ==
      CompilerTarget::Connectivity::Kind::AllToAll) {
    if (attachLeaf) {
      return std::nullopt;
    }
    for (auto& vertex : tree) {
      vertex.parent = tree.size() - 1;
    }
    budget -= graph.size();
    return llvm::to_vector(llvm::seq(target.numSites()));
  }
  EmbeddingGraph edges(graph.size());
  for (const auto [wire, neighbors] : llvm::enumerate(graph)) {
    for (const auto& [neighbor, weight] : neighbors) {
      if (weight > cutoff) {
        if (edges[wire].size() == target.maxDegree()) {
          return std::nullopt;
        }
        edges[wire].push_back(neighbor);
      }
    }
  }
  const auto omitted = attachLeaf ? shortenCycle(edges) : std::nullopt;
  if (attachLeaf && (!omitted || target.maxDegree() < 3)) {
    return std::nullopt;
  }
  Embedding search(edges, target);
  search.tree = tree;
  if (!search.initialize()) {
    return std::nullopt;
  }
  SmallVector<size_t> layout(target.numSites(), target.numSites());
  size_t first = std::max(graph.size(), budget / 2);
  budget -= first;
  const bool found = search.search(layout, first, omitted, false);
  budget += first;
  if (!found && (!search.truncated || budget < graph.size() ||
                 !search.search(layout, budget, omitted, true))) {
    if (partial != nullptr && search.truncated) {
      *partial = std::move(search.bestLayout);
    }
    return std::nullopt;
  }
  auto freeSite = search.used.find_first_unset();
  for (auto& site : layout) {
    if (site == target.numSites()) {
      site = static_cast<size_t>(freeSite);
      freeSite = search.used.find_next_unset(freeSite);
    }
  }
  return layout;
}

} // namespace mlir::qco
