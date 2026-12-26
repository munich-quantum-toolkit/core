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
#include "bench/SyndromeMeasurementAndCorrection.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "PortableExecution.h"
#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Verifier.h"

#include "llvm/Support/LogicalResult.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>

namespace mqt::bench {

using namespace mlir;
using ::mqt::test::value;

TEST(GenerateProgramTest, CorrectsEveryFiveQubitBitFlipSyndrome) {
  const auto benchmark =
      value(SyndromeMeasurementAndCorrection::create({.dataQubits = 5}));
  auto program = value(test::generateQCO(benchmark));
  EXPECT_EQ(program.inspect().numQubits, 15U);
  // Without a classical result the sampler reads all wires. In big-endian
  // order these are the reference, syndrome, injected flips, and decoded data.
  auto entry = mlir::mqt::getEntryPoint(program.module());
  entry.front().getTerminator()->setOperands({});
  ASSERT_TRUE(succeeded(entry.eraseResult(0)));
  ASSERT_TRUE(succeeded(verify(program.module())));
  // Each of the 1 + 5 + 10 patterns has probability at least 1/32.
  const auto counts = value(qco::sample(entry, 1024, 17));
  EXPECT_EQ(counts.size(), 16U);
  for (const auto& [outcome, count] : counts) {
    SCOPED_TRACE(outcome);
    ASSERT_EQ(outcome.size(), 15U);
    EXPECT_EQ(outcome.front(), '0');
    EXPECT_TRUE(outcome.ends_with("00000"));
    const auto errors = std::string_view(outcome).substr(5, 5);
    EXPECT_LE(std::ranges::count(errors, '1'), 2);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(outcome[i + 1], errors[i] == errors[i + 1] ? '0' : '1');
    }
  }
}

TEST(GenerateProgramTest, DetectsLogicalErrorsAfterSyndromeCorrection) {
  const auto benchmark = value(SyndromeMeasurementAndCorrection::create());
  for (const bool phaseFlip : {false, true}) {
    SCOPED_TRACE(phaseFlip);
    auto program = value(generate(benchmark));
    auto entry = mlir::mqt::getEntryPoint(program.module());
    auto controls = entry.front().getOps<qc::CtrlOp>();
    ASSERT_FALSE(controls.empty());
    auto prepare = *controls.begin();
    OpBuilder builder(prepare);
    builder.setInsertionPointAfter(prepare);
    // On the data half of the Bell pair, Z reverses the relative phase.
    // Encoding spreads X to all three qubits, leaving two or three flips
    // after injection. Neither logical error changes the syndrome.
    if (phaseFlip) {
      qc::ZOp::create(builder, prepare.getLoc(), prepare.getTarget(0));
    } else {
      qc::XOp::create(builder, prepare.getLoc(), prepare.getTarget(0));
    }
    auto qco =
        test::roundTripQCOThroughJeff(value(std::move(program).intoQCO()));
    const auto counts = value(
        mlir::qco::sample(mlir::mqt::getEntryPoint(qco.module()), 32, 17));
    EXPECT_EQ(counts, (Counts{{"1", 32}}));
  }
}

TEST(GenerateProgramTest, SamplesSyndromeMeasurementAndCorrection) {
  test::expectPortableExecution(
      value(SyndromeMeasurementAndCorrection::create()), 32);
}

TEST(GenerateProgramTest,
     SerializesWideSyndromeMeasurementAndCorrectionWithCompactLoops) {
  constexpr size_t maxQubits = std::numeric_limits<int32_t>::max();
  const auto wide = value(
      SyndromeMeasurementAndCorrection::create({.dataQubits = maxQubits}));
  test::expectStructuredCircuit(wide);
  test::expectJeffRoundTrip(value(generate(wide)));

  // The number of data qubits is a signed 32-bit loop bound in jeff.
  auto oversized =
      value(test::generateQCO(value(SyndromeMeasurementAndCorrection::create(
          {.dataQubits = maxQubits + 2}))));
  EXPECT_TRUE(failed(std::move(oversized).intoJeff()));
}

} // namespace mqt::bench
