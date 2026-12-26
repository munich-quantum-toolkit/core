/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/CostEvaluation.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/bench/Generate.h"
#include "mqt/bench/MaxCut.h"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

namespace mqt::bench {

using ::mqt::test::value;

TEST(GenerateProgramTest, MaxCutReachesMinimumCXCount) {
  const auto cut = value(MaxCut::create({{0, 1}, {1, 2}, {1, 3}, {3, 4}}));
  EXPECT_GE(cut.angle(), 0.25);
  EXPECT_LT(cut.angle(), 0.5);
  EXPECT_EQ(cut.reference().metric, CostMetric::NativeCXCount);
  EXPECT_EQ(cut.reference().minimum, 8U);
  EXPECT_EQ(generateReference(cut).inspect().gateCounts.at("cx"),
            cut.reference().minimum);
}

TEST(GenerateProgramTest, MaxCutRejectsCycles) {
  auto cycle = MaxCut::create({{0, 1}, {1, 2}, {2, 0}});
  EXPECT_FALSE(cycle);
  llvm::consumeError(cycle.takeError());
}

} // namespace mqt::bench
