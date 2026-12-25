/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Evaluation.hpp"
#include "bench/MBQC.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Verifier.h"

#include "llvm/Support/LogicalResult.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace mqt::bench {

using ::mqt::test::value;

TEST(GenerateProgramTest, CorrectsEveryMBQCMeasurementBranch) {
  for (const size_t qubits : {5U, 6U, 7U}) {
    SCOPED_TRACE(qubits);
    auto program =
        value(test::generateQCO(value(MBQC::create({.qubits = qubits}))));
    EXPECT_EQ(program.inspect().numQubits, qubits);
    // Without a classical result the sampler reads all wires. The leftmost
    // bit checks the rotation for each record of the earlier measurements.
    auto entry = mlir::mqt::getEntryPoint(program.module());
    entry.front().getTerminator()->setOperands({});
    ASSERT_TRUE(mlir::succeeded(entry.eraseResult(0)));
    ASSERT_TRUE(mlir::succeeded(mlir::verify(program.module())));
    const auto branches = size_t{1} << (qubits - 1);
    const auto counts = value(mlir::qco::sample(entry, 32 * branches, 17));
    EXPECT_EQ(counts.size(), branches);
    for (const auto& [outcome, count] : counts) {
      EXPECT_TRUE(outcome.starts_with('0')) << outcome;
    }
  }
}

TEST(GenerateProgramTest, SamplesCorrectedMBQCRotationAfterJeffRoundTrip) {
  const auto benchmark = value(MBQC::create({.qubits = 8}));
  auto qco = test::roundTripQCOThroughJeff(value(test::generateQCO(benchmark)));
  const auto counts =
      value(mlir::qco::sample(mlir::mqt::getEntryPoint(qco.module()), 128, 17));
  EXPECT_EQ(counts, (Counts{{"0", 128}}));
}

TEST(GenerateProgramTest, SerializesWideMBQCWithCompactLoops) {
  constexpr size_t maxQubits = std::numeric_limits<int32_t>::max();
  const auto wide = value(MBQC::create({.qubits = maxQubits}));
  test::expectStructuredCircuit(wide);
  test::expectJeffRoundTrip(value(generate(wide)));

  // The cluster size is a signed 32-bit loop bound in jeff.
  auto oversized =
      value(test::generateQCO(value(MBQC::create({.qubits = maxQubits + 1}))));
  EXPECT_TRUE(mlir::failed(std::move(oversized).intoJeff()));
}

} // namespace mqt::bench
