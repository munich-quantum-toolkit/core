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

#include <cstddef>
#include <optional>
#include <utility>

namespace mlir::qco {
namespace {
struct SearchStep {
  size_t wire;
  SmallVector<size_t> previous;
  std::optional<size_t> otherEnd = std::nullopt;
};
} // namespace

// Bind interacting wires first, preferring the most already-bound neighbors.
static SmallVector<SearchStep>
planSearch(ArrayRef<SmallVector<Interaction>> graph, ArrayRef<size_t> degree,
           size_t cutoff) {
  SmallVector<size_t> remaining;
  for (const auto [wire, count] : llvm::enumerate(degree)) {
    if (count != 0) {
      remaining.push_back(wire);
    }
  }
  SmallVector<size_t> bound(graph.size(), 0);
  llvm::BitVector selected(graph.size());
  SmallVector<SearchStep> steps;
  bool singleCycle = true;
  while (!remaining.empty()) {
    const auto rank = [&](size_t wire) {
      return std::pair{bound[wire], degree[wire]};
    };
    auto* const best = llvm::max_element(
        remaining, [&](size_t a, size_t b) { return rank(a) < rank(b); });
    const auto wire = *best;
    remaining.erase(best);
    auto& step = steps.emplace_back(SearchStep{wire, {}});
    for (const auto& [neighbor, weight] : graph[wire]) {
      if (weight <= cutoff) {
        continue;
      }
      if (selected[neighbor]) {
        step.previous.push_back(neighbor);
      }
      ++bound[neighbor];
    }
    selected.set(wire);
    singleCycle = singleCycle && degree[wire] == 2 &&
                  (steps.size() == 1 || !step.previous.empty());
  }
  // On a single cycle each intermediate step extends one end of a path.
  // Record the opposite end even when the search alternates between ends.
  if (singleCycle && steps.size() >= 3) {
    auto other = steps.front().wire;
    for (size_t i = 1; i + 1 < steps.size(); ++i) {
      if (steps[i].previous.front() == other) {
        other = steps[i - 1].wire;
      }
      steps[i].otherEnd = other;
    }
  }
  return steps;
}

// The unbound arc must reach the other end through enough distinct free sites.
// Include the proposed site in the count and exclude a direct closing edge.
static bool canCloseCycle(const CompilerTarget& target, llvm::BitVector seen,
                          size_t site, size_t otherEnd, size_t required,
                          size_t& probeBudget) {
  SmallVector<size_t> reachable{site};
  seen.set(site);
  bool closes = false;
  for (size_t i = 0; i < reachable.size(); ++i) {
    if (probeBudget == 0) {
      return true; // An incomplete probe cannot rule out a placement.
    }
    --probeBudget;
    for (const auto next : target.explicitNeighbours(reachable[i])) {
      if (next == otherEnd && i != 0) {
        closes = true;
      }
      if (!seen[next]) {
        seen.set(next);
        reachable.push_back(next);
      }
    }
    if (closes && reachable.size() >= required) {
      return true;
    }
  }
  return false;
}

std::optional<SmallVector<size_t>>
findTopologyLayout(ArrayRef<SmallVector<Interaction>> graph,
                   const CompilerTarget& target, size_t& budget, size_t cutoff,
                   bool attachLeaf) {
  if (graph.size() > target.numSites() || graph.size() > budget) {
    return std::nullopt;
  }
  SmallVector<size_t> degree;
  degree.reserve(graph.size());
  for (const auto& neighbors : graph) {
    const auto count = static_cast<size_t>(
        llvm::count_if(neighbors, [cutoff](const auto& edge) {
          return edge.weight > cutoff;
        }));
    // Only try the distance-two start when the entire graph is a cycle.
    if (count > target.maxDegree() || (attachLeaf && count != 2)) {
      return std::nullopt;
    }
    degree.push_back(count);
  }
  auto sites = llvm::to_vector(llvm::seq(target.numSites()));
  if (target.connectivityKind() ==
      CompilerTarget::Connectivity::Kind::AllToAll) {
    if (attachLeaf) {
      return std::nullopt;
    }
    budget -= graph.size();
    return sites;
  }

  // At every degree threshold, each wire needs a distinct site with at
  // least that many neighbors. Attaching a leaf changes the required degrees.
  if (!attachLeaf) {
    SmallVector<ptrdiff_t> spare(target.maxDegree() + 1, 0);
    for (const auto site : sites) {
      ++spare[target.explicitNeighbours(site).size()];
    }
    for (const auto count : degree) {
      --spare[count];
    }
    ptrdiff_t available = 0;
    for (const auto delta : llvm::reverse(spare)) {
      available += delta;
      if (available < 0) {
        return std::nullopt;
      }
    }
  }

  auto steps = planSearch(graph, degree, cutoff);
  size_t cycleSize = steps.size();
  if (attachLeaf) {
    if (steps.size() < 4 || !steps[1].otherEnd) {
      return std::nullopt;
    }
    // Close the path one step early and attach the last wire to one end.
    // The omitted interaction then spans two couplings via the junction.
    --cycleSize;
    auto& close = steps[cycleSize - 1];
    const auto junction = *close.otherEnd;
    close.previous.push_back(junction);
    close.otherEnd.reset();
    steps.back().previous.assign(1, junction);
    ++degree[junction];
    --degree[steps.back().wire];
  }
  const size_t idle = graph.size() - steps.size();
  SmallVector<size_t> layout(sites.size(), sites.size());
  llvm::BitVector used(sites.size());
  // Each frame borrows the untried suffix of a sorted neighbor list.
  SmallVector<ArrayRef<size_t>> candidates(steps.size() + 1);
  candidates.front() = sites;
  // Bound connectivity probes separately so they never consume assignments.
  size_t probeBudget = budget;
  size_t depth = 0;
  while (depth < steps.size()) {
    auto& choices = candidates[depth];
    if (choices.empty()) {
      if (depth == 0) {
        return std::nullopt;
      }
      used.reset(layout[steps[--depth].wire]);
      continue;
    }
    if (budget == idle) {
      return std::nullopt;
    }
    --budget;
    const auto site = choices.front();
    choices = choices.drop_front();
    const auto& step = steps[depth];
    if (used[site] ||
        target.explicitNeighbours(site).size() < degree[step.wire] ||
        llvm::any_of(step.previous, [&](size_t neighbor) {
          return !target.areAdjacent(site, layout[neighbor]);
        })) {
      continue;
    }
    // A chord between the leaf and the last site of the shorter cycle
    // would make the omitted interaction adjacent as well.
    if (attachLeaf && depth == cycleSize &&
        target.areAdjacent(site, layout[steps[cycleSize - 1].wire])) {
      continue;
    }
    if (step.otherEnd && probeBudget != 0 &&
        !canCloseCycle(target, used, site, layout[*step.otherEnd],
                       cycleSize - depth, probeBudget)) {
      continue;
    }
    used.set(site);
    layout[step.wire] = site;
    ++depth;
    if (depth < steps.size()) {
      auto& next = candidates[depth];
      next = sites;
      for (const auto neighbor : steps[depth].previous) {
        const auto adjacent = target.explicitNeighbours(layout[neighbor]);
        if (adjacent.size() < next.size()) {
          next = adjacent;
        }
      }
    }
  }
  budget -= idle; // Each idle program wire takes one free site.
  auto freeSite = used.find_first_unset();
  for (auto& site : layout) {
    if (site == sites.size()) {
      site = static_cast<size_t>(freeSite);
      freeSite = used.find_next_unset(freeSite);
    }
  }
  return layout;
}

} // namespace mlir::qco
