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
#include "bench/LogicalStatePreparation.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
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
#include "llvm/ADT/DenseSet.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::bench {

using namespace mlir;
using ::mqt::test::value;

TEST(GenerateProgramTest, CorrectsEveryDistanceThreeSiteSyndrome) {
  const auto benchmark = value(LogicalStatePreparation::create());
  auto program = value(test::generateQCO(benchmark));
  // Four CNOT layers for the sites keep the entire distance-three circuit,
  // including correction, decoding and readout, within 14 layers.
  ASSERT_TRUE(succeeded(
      program.runPassPipeline("func.func(quantum-loop-unroll),canonicalize")));
  const auto info = program.inspect();
  EXPECT_EQ(info.numQubits, 19U);
  ASSERT_TRUE(info.depth);
  EXPECT_LE(*info.depth, 14U);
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
  auto original = value(generate(
      value(LogicalStatePreparation::create({.verificationRounds = 2}))));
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
    // Inject after the initial correction and before both verification rounds.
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
  check('X', {0, 1, 3}, "00");    // Smooth boundary site.
  check('X', {4, 6, 7, 9}, "00"); // Interior site.
  check('Z', {5, 10, 8}, "00");   // Rough boundary plaquette.
  check('Z', {1, 6, 3, 4}, "00"); // Interior plaquette.
  check('Z', {0, 1, 2}, "00");    // Logical Z.
  check('X', {0, 5, 10}, "01");   // Logical X preserves all stabilizers.
  check('Z', {0}, "11");          // Site defect.
  check('X', {3}, "11");          // Plaquette defects.
}

TEST(GenerateProgramTest, RejectsFlaggedPreparationEvenWhenDataPasses) {
  const auto benchmark =
      value(LogicalStatePreparation::create({.verificationRounds = 2}));
  // Static placement exposes the commuting flag CNOTs to cancellation.
  const TargetEnvironment env(
      value(CompilerTarget::create(
          15, CompilerTarget::Connectivity::allToAll(),
          CompilerTarget::NativeOperations::unrestricted())),
      value(PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM3)));
  auto program = std::get<QCProgram>(value(
      runDefaultPipeline(value(generate(benchmark)), ProgramFormat::QC, env)));
  // Only the two recycled ancillas are reset.
  llvm::SmallDenseSet<Value, 2> ancillas;
  qc::CtrlOp contact;
  program.module().walk(
      [&](qc::ResetOp op) { ancillas.insert(op.getQubit()); });
  program.module().walk([&](qc::CtrlOp cx) {
    if (ancillas.contains(cx.getControl(0)) &&
        ancillas.contains(cx.getTarget(0))) {
      contact = cx;
    }
  });
  ASSERT_TRUE(contact);
  // A transient Z across the last flag CNOT flips the X-basis flag alone.
  ImplicitLocOpBuilder builder(contact.getLoc(), contact);
  qc::ZOp::create(builder, contact.getTarget(0));
  builder.setInsertionPointAfter(contact);
  qc::ZOp::create(builder, contact.getTarget(0));
  auto qco = test::roundTripQCOThroughJeff(value(std::move(program).intoQCO()));
  const auto counts =
      value(qco::sample(mlir::mqt::getEntryPoint(qco.module()), 8, 17));
  EXPECT_EQ(counts, (Counts{{"10", 8}}));
}

TEST(GenerateProgramTest, SamplesLogicalStatePreparation) {
  test::expectPortableExecution(
      value(LogicalStatePreparation::create({.verificationRounds = 2})), 8);
  // Cover a single row and a correction propagating through two more sites.
  for (const size_t distance : {2U, 4U}) {
    test::expectPortableExecution(
        value(LogicalStatePreparation::create({.distance = distance})), 8);
  }
}

TEST(GenerateProgramTest, RoundTripsLogicalStatePreparationThroughOpenQASM) {
  test::expectOpenQASMRoundTrip(value(LogicalStatePreparation::create()), 8);
  test::expectOpenQASMRoundTrip(
      value(LogicalStatePreparation::create({.verificationRounds = 2})), 8);
}

TEST(GenerateProgramTest, RoutesRepeatedChecksAtSurfaceCodeBoundaries) {
  const auto benchmark =
      value(LogicalStatePreparation::create({.verificationRounds = 2}));
  // A zero-trip boundary loop must not expose an out-of-range neighbor
  // when the mapper specializes the checks inside a repeated round.
  std::vector<CompilerTarget::Coupling> line;
  for (size_t i = 1; i < 15; ++i) {
    line.emplace_back(i - 1, i);
  }
  const TargetEnvironment env(
      value(CompilerTarget::create(
          15, CompilerTarget::Connectivity::fromCouplings(line),
          CompilerTarget::NativeOperations::unrestricted())),
      value(
          PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive)));
  auto compiled = runDefaultPipeline(value(generate(benchmark)), env);
  MQT_ASSERT_SUCCESS(compiled);
  test::expectQIRSampling(benchmark, std::get<QIRProgram>(std::move(*compiled)),
                          8);
}

TEST(GenerateProgramTest,
     SerializesWideLogicalStatePreparationWithCompactLoops) {
  // The data register has 2d(d-1)+1 qubits.
  constexpr size_t maxDistance = 32'768;
  test::expectJeffRoundTrip(test::expectStructuredCircuit(
      value(LogicalStatePreparation::create(
          {.distance = maxDistance, .verificationRounds = maxDistance})),
      /*maxOps=*/200));
  test::expectJeffLoopLimit(
      value(LogicalStatePreparation::create({.distance = maxDistance})),
      value(LogicalStatePreparation::create({.distance = maxDistance + 1})),
      /*maxOps=*/150);
}

} // namespace mqt::bench
