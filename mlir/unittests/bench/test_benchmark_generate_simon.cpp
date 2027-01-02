/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Simon.hpp"
#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"

#include "PortableExecution.h"
#include "TestUtils.h"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <complex>
#include <string>

namespace mqt::bench {

TEST(GenerateProgramTest,
     SamplesSimonsOrthogonalSubspaceThroughJeffAndAdaptiveQIR) {
  test::expectPortableExecution(
      llvm::cantFail(Simon::create({.hiddenBitstring = "110"})), 2048);
}

TEST(GenerateProgramTest, SimonUsesLowestSetBitAsOracleControl) {
  auto program = test::generateQCO(
      llvm::cantFail(Simon::create({.hiddenBitstring = "110"})));
  ASSERT_TRUE(mlir::succeeded(program));
  ASSERT_TRUE(succeeded(program->runPassPipeline(
      "func.func(quantum-loop-unroll),canonicalize,cse")));
  // Two copies and one controlled toggle. The pivot needs no copy.
  EXPECT_LE(program->inspect().gateCounts.at("cx"), 3U);
  auto package = llvm::cantFail(dd::Package::create(0));
  auto state = mlir::qco::simulateStatevector(
      mlir::mqt::getEntryPoint(program->module()), *package);
  ASSERT_TRUE(mlir::succeeded(state));
  // For s=110 the oracle clears output bit 1. With query 000, output 100
  // is possible and 010 is forbidden. Output wires occupy odd positions.
  EXPECT_NEAR(llvm::cantFail(dd::getValueByIndex(*state, 0b10'00'00)).real(),
              0.25, 1e-10);
  EXPECT_NEAR(llvm::cantFail(dd::getValueByIndex(*state, 0b00'10'00)).real(),
              0., 1e-10);
}

TEST(GenerateProgramTest, KeepsSimonsDecisionDiagramCompact) {
  const std::string hidden(10, '1');
  auto program = test::generateQCO(
      llvm::cantFail(Simon::create({.hiddenBitstring = hidden})));
  ASSERT_TRUE(mlir::succeeded(program));
  auto package = llvm::cantFail(dd::Package::create(0));
  auto state = mlir::qco::simulateStatevector(
      mlir::mqt::getEntryPoint(program->module()), *package);
  ASSERT_TRUE(mlir::succeeded(state));
  // Even a dense period needs only a few nodes per interleaved pair.
  EXPECT_LE(state->size(), 8 * hidden.size());
}

TEST(GenerateProgramTest, KeepsSimonStructured) {
  test::expectStructuredCircuit(llvm::cantFail(
      Simon::create({.hiddenBitstring = test::alternatingBits()})));
}

} // namespace mqt::bench
