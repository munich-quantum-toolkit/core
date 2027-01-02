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
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"

#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Value.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/LogicalResult.h"

#include <algorithm>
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
    ASSERT_TRUE(mlir::succeeded(program.runPassPipeline(
        "func.func(quantum-loop-unroll),canonicalize")));
    const auto info = program.inspect();
    EXPECT_EQ(info.numQubits, qubits);
    EXPECT_EQ(info.numTwoQubitGates, qubits - 1);

    // Check the cluster separately from the sequential adaptive measurements.
    llvm::DenseMap<mlir::Value, size_t> layers;
    program.module().walk([&](mlir::qco::CtrlOp cz) {
      const auto layer = 1 + std::max(layers.lookup(cz.getControlsIn().front()),
                                      layers.lookup(cz.getTargetsIn().front()));
      EXPECT_LE(layer, 2U);
      for (auto qubit : cz->getResults()) {
        layers[qubit] = layer;
      }
    });

    // The leftmost bit checks the rotation for each measurement record.
    const auto branches = size_t{1} << (qubits - 1);
    const auto counts =
        value(test::sampleAllWires(std::move(program), 32 * branches));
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
  test::expectJeffLoopLimit(value(MBQC::create({.qubits = maxQubits})),
                            value(MBQC::create({.qubits = maxQubits + 1})));
}

} // namespace mqt::bench
