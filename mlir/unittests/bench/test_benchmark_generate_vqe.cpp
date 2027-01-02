/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Evaluation.hpp"
#include "bench/VQE.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"

#include "PortableExecution.h"
#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace mqt::bench {

using ::mqt::test::value;

template <>
void test::expectReference(const VQE& benchmark, const Counts& counts) {
  // For one qubit, the rotations add. Enumerating two X shots per shift
  // gives this mean after three sweeps at depth two.
  EXPECT_NEAR(value(benchmark.evaluate(counts)).meanEnergy, -0.9675407, 0.055);
}

TEST(GenerateProgramTest, SamplesVQEAfterJeffRoundTrip) {
  const auto benchmark = value(VQE::create({.qubits = 2, .trainingShots = 2}));
  auto program =
      test::roundTripQCOThroughJeff(value(test::generateQCO(benchmark)));
  // Enumerating the three possible updates per angle gives the values below.
  // Reversing either half preserves each score but changes the probability
  // of 1000 or 1001. Each tolerance spans at least six standard errors.
  constexpr size_t shots = 4096;
  const auto counts = value(
      mlir::qco::sample(mlir::mqt::getEntryPoint(program.module()), shots, 17));
  EXPECT_NEAR(value(benchmark.evaluate(counts)).meanEnergy, -1.5258581, 0.14);
  EXPECT_NEAR(static_cast<double>(counts.at("0000")) / shots, 0.3321443, 0.05);
  EXPECT_NEAR(static_cast<double>(counts.at("1000")) / shots, 0.1307486, 0.035);
  EXPECT_NEAR(static_cast<double>(counts.at("1001")) / shots, 0.0366105, 0.019);
}

TEST(GenerateProgramTest, ExecutesVQEAcrossFormats) {
  const auto benchmark = value(
      VQE::create({.qubits = 1, .depth = 2, .sweeps = 3, .trainingShots = 2}));
  test::expectPortableExecution(benchmark, 1024);
  test::expectOpenQASMRoundTrip(benchmark, 1024);
}

TEST(GenerateProgramTest, SerializesWideVQEWithCompactLoops) {
  constexpr size_t maximum = std::numeric_limits<int32_t>::max();
  const auto largest = value(VQE::create({
      .qubits = 1,
      .depth = maximum - 1,
      .sweeps = maximum,
      .trainingShots = maximum,
  }));
  const auto oversized = value(VQE::create({.qubits = 1, .depth = maximum}));
  test::expectJeffLoopLimit(largest, oversized, 160);

  const auto wide = value(VQE::create({
      .qubits = 512,
      .depth = 1'000'000,
      .sweeps = 1'000'000,
      .trainingShots = 1'000'000,
  }));
  test::expectJeffRoundTrip(test::expectStructuredCircuit(wide, 160));
}

} // namespace mqt::bench
