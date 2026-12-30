/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/ToffoliHeavy.hpp"

#include "PortableExecution.h"
#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace mqt::bench {

using ::mqt::test::value;

TEST(GenerateProgramTest, ExecutesToffoliHeavyWithCleanScratch) {
  test::expectSamplingMatchesReference(
      value(ToffoliHeavy::create({.triples = 1})));
  const auto benchmark = value(ToffoliHeavy::create());
  test::expectPortableExecution(benchmark, 2048);
  test::expectStaticTargetExecution(benchmark);
}

TEST(GenerateProgramTest, SerializesWideToffoliHeavyWithCompactLoops) {
  constexpr size_t maxTriples = std::numeric_limits<int32_t>::max() / 3;
  const auto info = test::expectJeffLoopLimit(
      value(ToffoliHeavy::create({.triples = maxTriples})),
      value(ToffoliHeavy::create({.triples = maxTriples + 1})));
  EXPECT_EQ(info.numQubits, 3 * (maxTriples + 1) + 2);
}

} // namespace mqt::bench
