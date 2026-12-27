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
#include "bench/LogicalStatePreparation.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "PortableExecution.h"
#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"

#include "llvm/ADT/ArrayRef.h"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace mqt::bench {

using namespace mlir;
using ::mqt::test::value;

TEST(GenerateProgramTest, CorrectsEveryDistanceThreeSiteSyndrome) {
  const auto benchmark = value(LogicalStatePreparation::create());
  auto program = value(test::generateQCO(benchmark));
  EXPECT_EQ(program.inspect().numQubits, 19U);
  // The six site outcomes precede the thirteen decoded data bits.
  const auto counts = value(test::sampleAllWires(std::move(program), 2048));
  EXPECT_EQ(counts.size(), 64U);
  for (const auto& [outcome, count] : counts) {
    SCOPED_TRACE(outcome);
    ASSERT_EQ(outcome.size(), 19U);
    EXPECT_TRUE(outcome.ends_with("0000000000000"));
  }
}

TEST(GenerateProgramTest, ChecksPlanarCodeStabilizersAndLogicalZero) {
  auto original = value(generate(value(LogicalStatePreparation::create())));
  const auto check = [&](char pauli, llvm::ArrayRef<int64_t> edges,
                         const char* expected) {
    SCOPED_TRACE(testing::PrintToString(std::pair{pauli, edges}));
    auto program = original.copy();
    qc::ZOp correction;
    program.module().walk([&](qc::ZOp op) { correction = op; });
    ASSERT_TRUE(correction);
    auto entry = mlir::mqt::getEntryPoint(program.module());
    auto* loop = entry.front().findAncestorOpInBlock(*correction);
    auto load = correction.getQubit(0).getDefiningOp<memref::LoadOp>();
    ASSERT_TRUE(loop);
    ASSERT_TRUE(load);
    // Apply the Pauli string after correction and before decoding.
    ImplicitLocOpBuilder builder(loop->getLoc(), loop);
    builder.setInsertionPointAfter(loop);
    for (const auto edge : edges) {
      auto index = arith::ConstantIndexOp::create(builder, edge).getResult();
      auto qubit = memref::LoadOp::create(builder, load.getMemRef(), index);
      if (pauli == 'Z') {
        qc::ZOp::create(builder, qubit);
      } else {
        qc::XOp::create(builder, qubit);
      }
    }
    auto qco = value(std::move(program).intoQCO());
    const auto counts =
        value(mlir::qco::sample(mlir::mqt::getEntryPoint(qco.module()), 8, 17));
    EXPECT_EQ(counts, (Counts{{expected, 8}}));
  };

  // Vertical columns 0–2, 5–7, 10–12. Horizontal edges 3–4 and 8–9.
  check('X', {0, 1, 3}, "0");    // Smooth boundary site.
  check('X', {4, 6, 7, 9}, "0"); // Interior site.
  check('Z', {5, 10, 8}, "0");   // Rough boundary plaquette.
  check('Z', {1, 6, 3, 4}, "0"); // Interior plaquette.
  check('Z', {0, 1, 2}, "0");    // Logical Z.
  check('X', {0, 5, 10}, "1");   // Logical X preserves all stabilizers.
  check('Z', {0}, "1");          // Site defect.
  check('X', {3}, "1");          // Plaquette defects.
}

TEST(GenerateProgramTest, SamplesLogicalStatePreparation) {
  // Cover a single row and a correction propagating through two more sites.
  for (const size_t distance : {2U, 4U}) {
    test::expectPortableExecution(
        value(LogicalStatePreparation::create({.distance = distance})), 8);
  }
}

TEST(GenerateProgramTest,
     SerializesWideLogicalStatePreparationWithCompactLoops) {
  // The data register has 2d(d-1)+1 qubits.
  constexpr size_t maxDistance = 32'768;
  test::expectJeffLoopLimit(
      value(LogicalStatePreparation::create({.distance = maxDistance})),
      value(LogicalStatePreparation::create({.distance = maxDistance + 1})),
      /*maxOps=*/150);
}

} // namespace mqt::bench
