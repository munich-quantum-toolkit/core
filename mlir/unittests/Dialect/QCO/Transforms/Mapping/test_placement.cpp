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

#include "gtest/gtest.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <cstddef>

using namespace mlir;
using namespace mlir::qco;

TEST(TopologyEmbedding, MatchBruteForceOnEveryFiveWireGraph) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(5,
                             CompilerTarget::Connectivity::fromCouplings(
                                 {{0, 1}, {0, 2}, {1, 2}, {1, 3}, {3, 4}}),
                             CompilerTarget::NativeOperations::unrestricted()));
  bool sawPartial = false;
  for (unsigned mask = 0; mask < (1U << 10U); ++mask) {
    SCOPED_TRACE(mask);
    SmallVector<SmallVector<Interaction>, 0> graph(5);
    unsigned bit = 0;
    for (size_t a = 0; a < graph.size(); ++a) {
      for (size_t b = 0; b < a; ++b, ++bit) {
        if ((mask & (1U << bit)) != 0) {
          graph[a].emplace_back(b, 1);
          graph[b].emplace_back(a, 1);
        }
      }
    }
    const auto embeds = [&](const auto& layout) {
      for (const auto [wire, neighbors] : llvm::enumerate(graph)) {
        for (const auto& other : neighbors) {
          if (layout[wire] != target.numSites() &&
              layout[other.neighbor] != target.numSites() &&
              !target.areAdjacent(layout[wire], layout[other.neighbor])) {
            return false;
          }
        }
      }
      return true;
    };
    auto permutation = llvm::to_vector(llvm::seq(graph.size()));
    const auto sites = permutation;
    while (!embeds(permutation) &&
           std::ranges::next_permutation(permutation).found) {
    }
    for (const size_t limit : {5U, 17U, 100'000U}) {
      auto budget = limit;
      SmallVector<size_t> partial;
      auto result =
          findTopologyLayout(graph, target, budget, 0, false, &partial);
      ASSERT_LE(budget, limit);
      if (limit == 100'000U) {
        ASSERT_EQ(result.has_value(), embeds(permutation));
      }
      if (result) {
        EXPECT_LE(budget, limit - graph.size());
        ASSERT_TRUE(std::ranges::is_permutation(*result, sites));
        EXPECT_TRUE(embeds(*result));
        EXPECT_TRUE(partial.empty());
      } else if (!partial.empty()) {
        ASSERT_EQ(partial.size(), target.numSites());
        for (auto site : partial) {
          if (site != target.numSites()) {
            ASSERT_LT(site, target.numSites());
            EXPECT_EQ(llvm::count(partial, site), 1);
            sawPartial = true;
          }
        }
        EXPECT_TRUE(embeds(partial));
      }
    }
  }
  EXPECT_TRUE(sawPartial);
}

TEST(TopologyEmbedding, SkipShortCycleWhenGrowingFromBothEnds) {
  // A triangle and a hexagon share site 0. Trying the triangle first would
  // exhaust the assignment budget before reaching the hexagon.
  const auto target = llvm::cantFail(
      CompilerTarget::create(8,
                             CompilerTarget::Connectivity::fromCouplings({
                                 {0, 1},
                                 {1, 2},
                                 {2, 0},
                                 {0, 3},
                                 {3, 4},
                                 {4, 5},
                                 {5, 6},
                                 {6, 7},
                                 {7, 0},
                             }),
                             CompilerTarget::NativeOperations::unrestricted()));
  // Number wires so that the search extends alternating ends of the path.
  const SmallVector<size_t> cycle{0, 1, 3, 5, 4, 2};
  SmallVector<SmallVector<Interaction>, 0> graph(cycle.size());
  for (const auto [i, wire] : llvm::enumerate(cycle)) {
    const auto next = cycle[(i + 1) % cycle.size()];
    graph[wire].emplace_back(next, 1);
    graph[next].emplace_back(wire, 1);
  }
  size_t budget = 24;
  auto layout = findTopologyLayout(graph, target, budget);
  ASSERT_TRUE(layout);
  EXPECT_TRUE(std::ranges::is_permutation(
      *layout, llvm::to_vector(llvm::seq(target.numSites()))));
  for (const auto [i, wire] : llvm::enumerate(cycle)) {
    const auto next = cycle[(i + 1) % cycle.size()];
    EXPECT_TRUE(target.areAdjacent((*layout)[wire], (*layout)[next]));
  }
}

TEST(TopologyEmbedding, AttachOneWireToAnEvenCycle) {
  // The target has a square with a two-site tail. The logical numbering
  // alternates the search direction so the junction is not the first wire.
  const auto target = llvm::cantFail(CompilerTarget::create(
      6,
      CompilerTarget::Connectivity::fromCouplings(
          {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {0, 4}, {4, 5}}),
      CompilerTarget::NativeOperations::unrestricted()));
  const SmallVector<size_t> cycle{0, 1, 3, 4, 2};
  SmallVector<SmallVector<Interaction>, 0> graph(cycle.size());
  for (const auto [i, wire] : llvm::enumerate(cycle)) {
    const auto next = cycle[(i + 1) % cycle.size()];
    graph[wire].emplace_back(next, 1);
    graph[next].emplace_back(wire, 1);
  }
  // A complete target has no pair at distance two, regardless of how
  // its connectivity is specified.
  using Connectivity = CompilerTarget::Connectivity;
  const auto explicitGraph = Connectivity::fromCouplings({
      {0, 1},
      {0, 2},
      {0, 3},
      {0, 4},
      {1, 2},
      {1, 3},
      {1, 4},
      {2, 3},
      {2, 4},
      {3, 4},
  });
  for (const auto& links : {Connectivity::allToAll(), explicitGraph}) {
    const auto complete = llvm::cantFail(CompilerTarget::create(
        5, links, CompilerTarget::NativeOperations::unrestricted()));
    size_t completeBudget = 1000;
    EXPECT_FALSE(findTopologyLayout(graph, complete, completeBudget,
                                    /*cutoff=*/0,
                                    /*attachLeaf=*/true));
  }

  size_t budget = 1000;
  EXPECT_FALSE(findTopologyLayout(graph, target, budget));
  auto layout = findTopologyLayout(graph, target, budget, /*cutoff=*/0,
                                   /*attachLeaf=*/true);
  ASSERT_TRUE(layout);
  ASSERT_TRUE(std::ranges::is_permutation(
      *layout, llvm::to_vector(llvm::seq(target.numSites()))));
  size_t span = 0;
  for (const auto [i, wire] : llvm::enumerate(cycle)) {
    const auto next = cycle[(i + 1) % cycle.size()];
    span += target.distanceBetween((*layout)[wire], (*layout)[next]);
  }
  EXPECT_EQ(span, cycle.size() + 1);

  // With an idle wire the cycle must not displace another routing trial.
  graph.emplace_back();
  EXPECT_FALSE(findTopologyLayout(graph, target, budget, /*cutoff=*/0,
                                  /*attachLeaf=*/true));
}

TEST(TopologyEmbedding, ReuseRemainingBudgetForFrequentEdges) {
  SmallVector<SmallVector<Interaction>, 0> graph{
      {{.neighbor = 1, .weight = 2}, {.neighbor = 2, .weight = 2}},
      {{.neighbor = 0, .weight = 2}, {.neighbor = 2, .weight = 1}},
      {{.neighbor = 0, .weight = 2}, {.neighbor = 1, .weight = 1}},
  };
  size_t budget = 100;
  // A triangle needs three sites of degree two. A four-site line has only
  // two, so no search is necessary. A five-site line still needs a search.
  const auto shortLine = llvm::cantFail(CompilerTarget::create(
      4, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}}),
      CompilerTarget::NativeOperations::unrestricted()));
  EXPECT_FALSE(findTopologyLayout(graph, shortLine, budget));
  EXPECT_EQ(budget, 100U);
  const auto target = llvm::cantFail(
      CompilerTarget::create(5,
                             CompilerTarget::Connectivity::fromCouplings(
                                 {{0, 1}, {1, 2}, {2, 3}, {3, 4}}),
                             CompilerTarget::NativeOperations::unrestricted()));
  EXPECT_FALSE(findTopologyLayout(graph, target, budget));
  EXPECT_LT(budget, 100U);
  auto layout = findTopologyLayout(graph, target, budget, /*cutoff=*/1);
  ASSERT_TRUE(layout);
  EXPECT_TRUE(std::ranges::is_permutation(
      *layout, llvm::to_vector(llvm::seq(target.numSites()))));
  EXPECT_TRUE(target.areAdjacent((*layout)[0], (*layout)[1]));
  EXPECT_TRUE(target.areAdjacent((*layout)[0], (*layout)[2]));
}

TEST(TopologyEmbedding, ChargeIdleWiresOnceAndCompleteUnusedSites) {
  SmallVector<CompilerTarget::Coupling> edges;
  for (size_t wire = 1; wire < 100; ++wire) {
    edges.emplace_back(0, wire);
  }
  const auto target = llvm::cantFail(CompilerTarget::create(
      100, CompilerTarget::Connectivity::fromCouplings(edges),
      CompilerTarget::NativeOperations::unrestricted()));
  SmallVector<SmallVector<Interaction>, 0> graph(90);
  for (size_t leaf = 1; leaf <= 3; ++leaf) {
    graph[leaf].emplace_back(0, 1);
    graph[0].emplace_back(leaf, 1);
  }
  size_t budget = graph.size() - 1;
  EXPECT_FALSE(findTopologyLayout(graph, target, budget));
  budget = 100;
  auto layout = findTopologyLayout(graph, target, budget);
  ASSERT_TRUE(layout);
  EXPECT_LE(budget, 100U - graph.size());
  ASSERT_TRUE(std::ranges::is_permutation(
      *layout, llvm::to_vector(llvm::seq(target.numSites()))));
  for (const auto& leaf : graph[0]) {
    EXPECT_TRUE(target.areAdjacent((*layout)[0], (*layout)[leaf.neighbor]));
  }
}
