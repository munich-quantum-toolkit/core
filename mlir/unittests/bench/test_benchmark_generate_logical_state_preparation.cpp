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
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Verifier.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/LogicalResult.h"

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
  // Without a classical result the sampler reads all wires. In big-endian
  // order these are the six site outcomes and the thirteen decoded data bits.
  auto entry = mlir::mqt::getEntryPoint(program.module());
  entry.front().getTerminator()->setOperands({});
  ASSERT_TRUE(succeeded(entry.eraseResult(0)));
  ASSERT_TRUE(succeeded(verify(program.module())));
  const auto counts = value(qco::sample(entry, 2048, 17));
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
    auto loop = correction->getParentOfType<scf::ForOp>();
    auto load = correction.getQubit(0).getDefiningOp<memref::LoadOp>();
    ASSERT_TRUE(loop);
    ASSERT_TRUE(load);
    // Apply the Pauli string after correction and before decoding.
    OpBuilder builder(loop);
    builder.setInsertionPointAfter(loop);
    auto loc = loop.getLoc();
    for (const auto edge : edges) {
      auto index =
          arith::ConstantIndexOp::create(builder, loc, edge).getResult();
      auto qubit =
          memref::LoadOp::create(builder, loc, load.getMemRef(), index);
      if (pauli == 'Z') {
        qc::ZOp::create(builder, loc, qubit);
      } else {
        qc::XOp::create(builder, loc, qubit);
      }
    }
    auto qco = value(std::move(program).intoQCO());
    const auto counts =
        value(mlir::qco::sample(mlir::mqt::getEntryPoint(qco.module()), 8, 17));
    EXPECT_EQ(counts, (Counts{{expected, 8}}));
  };

  // Vertical edges 0–8 and horizontal edges 9–12, each in row-major order.
  check('X', {0, 3, 9}, "0");      // Smooth boundary site.
  check('X', {4, 7, 11, 12}, "0"); // Interior site.
  check('Z', {1, 2, 10}, "0");     // Rough boundary plaquette.
  check('Z', {3, 4, 9, 11}, "0");  // Interior plaquette.
  check('Z', {0, 3, 6}, "0");      // Logical Z.
  check('X', {0, 1, 2}, "1");      // Logical X preserves all stabilizers.
  check('Z', {0}, "1");            // Site defect.
  check('X', {9}, "1");            // Plaquette defects.
}

TEST(GenerateProgramTest, SamplesLogicalStatePreparation) {
  // Three rows of sites let a correction propagate through two more sites.
  test::expectPortableExecution(
      value(LogicalStatePreparation::create({.distance = 4})), 8);
}

TEST(GenerateProgramTest,
     SerializesWideLogicalStatePreparationWithCompactLoops) {
  constexpr size_t maxDistance = 32'768;
  auto program = generate(
      value(LogicalStatePreparation::create({.distance = maxDistance})));
  ASSERT_TRUE(succeeded(program));
  // Generation must not expand a gate list with one operation per qubit.
  EXPECT_LT(test::countOperations(program->module()), 150U);
  test::expectJeffRoundTrip(std::move(*program));

  // The data register size is a signed 32-bit loop bound in jeff.
  auto oversized = value(test::generateQCO(
      value(LogicalStatePreparation::create({.distance = maxDistance + 1}))));
  EXPECT_TRUE(failed(std::move(oversized).intoJeff()));
}

} // namespace mqt::bench
