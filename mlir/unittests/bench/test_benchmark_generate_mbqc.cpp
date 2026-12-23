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

#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Verifier.h"

#include "llvm/Support/LogicalResult.h"

namespace mqt::bench {

using ::mqt::test::value;

TEST(GenerateProgramTest, CorrectsEveryMBQCMeasurementBranch) {
  auto program = value(test::generateQCO(MBQC{}));
  EXPECT_EQ(program.inspect().numQubits, 5U);
  // Without a classical result the sampler reads all five wires. The
  // leftmost bit checks the rotation for each of the 16 measurement records.
  auto entry = mlir::mqt::getEntryPoint(program.module());
  entry.front().getTerminator()->setOperands({});
  ASSERT_TRUE(mlir::succeeded(entry.eraseResult(0)));
  ASSERT_TRUE(mlir::succeeded(mlir::verify(program.module())));
  const auto counts = value(mlir::qco::sample(entry, 512, 17));
  EXPECT_EQ(counts.size(), 16U);
  for (const auto& [outcome, count] : counts) {
    EXPECT_TRUE(outcome.starts_with('0')) << outcome;
  }
}

TEST(GenerateProgramTest, SamplesCorrectedMBQCRotationAfterJeffRoundTrip) {
  auto qco = test::roundTripQCOThroughJeff(value(test::generateQCO(MBQC{})));
  const auto counts =
      value(mlir::qco::sample(mlir::mqt::getEntryPoint(qco.module()), 128, 17));
  EXPECT_EQ(counts, (Counts{{"0", 128}}));
}

} // namespace mqt::bench
