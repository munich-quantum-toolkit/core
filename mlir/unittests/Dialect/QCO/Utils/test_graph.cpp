/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Utils/Graph.h"

#include "gtest/gtest.h"

#include "llvm/ADT/STLExtras.h"

#include <cstddef>

using namespace mlir::qco;

TEST(GraphTest, CycleExcludesPrefixAndPreservesEdgeDirection) {
  const Graph graph{{7, {101}}, {101, {503}}, {503, {9001}}, {9001, {101}}};

  const auto cycle = findCycle(graph);
  ASSERT_EQ(cycle.size(), 3U);
  for (size_t i = 0; i < cycle.size(); ++i) {
    EXPECT_NE(cycle[i], 7U);
    EXPECT_TRUE(
        llvm::is_contained(graph.at(cycle[i]), cycle[(i + 1) % cycle.size()]));
  }
}

TEST(GraphTest, SelfLoop) {
  const auto cycle = findCycle({{42, {42}}});
  ASSERT_EQ(cycle.size(), 1U);
  EXPECT_EQ(cycle.front(), 42U);
}

TEST(GraphTest, AcyclicDiamondHasNoCycle) {
  const Graph graph{{10, {20, 30}}, {20, {40}}, {30, {40}}};
  EXPECT_TRUE(findCycle(graph).empty());
}
