/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/BlockEncoding.hpp"
#include "mqt/bench/Generate.h"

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

TEST(GenerateProgramTest, SamplesBlockEncodingAgainstReference) {
  test::expectSamplingMatchesReference(value(BlockEncoding::create()));
  test::expectPortableExecution(value(BlockEncoding::create({.dataQubits = 3})),
                                2048);
}

TEST(GenerateProgramTest, SerializesWideBlockEncodingWithCompactLoops) {
  constexpr size_t maxQubits = std::numeric_limits<int32_t>::max();
  const auto wide = value(BlockEncoding::create({.dataQubits = maxQubits}));
  test::expectStructuredCircuit(wide);
  test::expectJeffRoundTrip(value(generate(wide)));

  // The number of data qubits is a signed 32-bit loop bound in jeff.
  auto oversized = value(test::generateQCO(
      value(BlockEncoding::create({.dataQubits = maxQubits + 1}))));
  EXPECT_EQ(oversized.inspect().numQubits, maxQubits + 2);
  EXPECT_TRUE(mlir::failed(std::move(oversized).intoJeff()));
}

} // namespace mqt::bench
