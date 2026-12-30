/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/XAS.hpp"

#include "PortableExecution.h"
#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/LogicalResult.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace mqt::bench {

using ::mqt::test::value;

TEST(GenerateProgramTest, SamplesXASAgainstReference) {
  test::expectSamplingMatchesReference(value(XAS::create()));
  const auto benchmark = value(XAS::create({.sites = 3, .timeIndex = 2}));
  test::expectPortableExecution(benchmark, 2048);
  test::expectOpenQASMRoundTrip(benchmark, 2048);
  test::expectStaticTargetExecution(benchmark);
}

TEST(GenerateProgramTest, SerializesWideXASWithCompactLoops) {
  constexpr size_t sites = std::numeric_limits<int32_t>::max();
  auto program =
      test::expectStructuredCircuit(value(XAS::create({.sites = sites})));
  EXPECT_EQ(program.inspect().numQubits, 2 * (sites + 1));
  test::expectJeffRoundTrip(std::move(program));
  auto oversized =
      value(test::generateQCO(value(XAS::create({.sites = sites + 1}))));
  EXPECT_TRUE(mlir::failed(std::move(oversized).intoJeff()));
}

} // namespace mqt::bench
