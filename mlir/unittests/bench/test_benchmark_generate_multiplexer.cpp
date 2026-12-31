/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Multiplexer.hpp"
#include "dd/Pauli.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/LogicalResult.h"

#include <array>
#include <numbers>
#include <utility>

namespace mqt::bench {

using ::mqt::test::value;

TEST(GenerateProgramTest, SerializesTheLargestQuantumMultiplexer) {
  auto program = generate(
      value(Multiplexer::create({.qubits = MultiplexerOptions::MAX_QUBITS})));
  ASSERT_TRUE(mlir::succeeded(program));
  EXPECT_LT(test::countOperations(program->module()), 150U);

  test::expectJeffRoundTrip(std::move(*program));
}

TEST(GenerateProgramTest, ChecksMultiplexerInZAndXBases) {
  const auto benchmark = value(Multiplexer::create({.qubits = 3}));
  test::expectSamplingMatchesReference(benchmark);

  // Negating the rotations preserves Z counts. For control word x, the
  // target has X expectation sin(pi*x/4). Average over all four words.
  auto program = value(test::generateQCO(benchmark));
  const std::array targetX{dd::PauliObservable{{.paulis = "XII"}}};
  const auto expectations = value(mlir::qco::expectationValues(
      mlir::mqt::getEntryPoint(program.module()), targetX));
  ASSERT_EQ(expectations.size(), 1U);
  EXPECT_NEAR(expectations.front(), (1. + std::numbers::sqrt2) / 4., 1e-12);
}

} // namespace mqt::bench
