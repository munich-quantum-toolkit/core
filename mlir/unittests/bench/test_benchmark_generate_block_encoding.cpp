/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/BlockEncoding.hpp"

#include "PortableExecution.h"
#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace mqt::bench {

using ::mqt::test::value;

TEST(GenerateProgramTest, SamplesBlockEncodingAgainstReference) {
  test::expectSamplingMatchesReference(value(BlockEncoding::create()));
  const auto benchmark = value(BlockEncoding::create({.dataQubits = 3}));
  test::expectPortableExecution(benchmark, 2048);
}

TEST(GenerateProgramTest, SerializesWideBlockEncodingWithCompactLoops) {
  constexpr size_t maxQubits = std::numeric_limits<int32_t>::max();
  const auto info = test::expectJeffLoopLimit(
      value(BlockEncoding::create({.dataQubits = maxQubits})),
      value(BlockEncoding::create({.dataQubits = maxQubits + 1})));
  EXPECT_EQ(info.numQubits, maxQubits + 2);
}

} // namespace mqt::bench
