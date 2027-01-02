/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/FanOut.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Package.hpp"
#include "dd/StateGeneration.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "PortableExecution.h"
#include "TestUtils.h"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <array>
#include <cstddef>
#include <utility>

namespace mqt::bench {

TEST(GenerateProgramTest, FanOutMatchesSequentialPhasesAndCleansAncillas) {
  for (const size_t controls : {1U, 3U, 6U, 257U}) {
    SCOPED_TRACE(controls);
    auto program = test::generateQCO(
        llvm::cantFail(FanOut::create({.controls = controls})));
    ASSERT_TRUE(mlir::succeeded(program));
    auto packageOwner = llvm::cantFail(dd::Package::create(0));
    auto& package = *packageOwner;
    auto state = mlir::qco::simulateStatevector(
        mlir::mqt::getEntryPoint(program->module()), package);
    ASSERT_TRUE(mlir::succeeded(state));
    ASSERT_EQ(package.qubits(), 2U * controls);

    // The sequential reference never touches the clean ancillas.
    auto expected = llvm::cantFail(dd::makeZeroState(2U * controls, package));
    const auto target = static_cast<dd::Qubit>(controls);
    expected = package.applyOperation(
        llvm::cantFail(package.makeGateDD(
            mlir::qco::HOp::getUnitaryMatrix().entries(), std::array{target})),
        expected);
    for (dd::Qubit control = 0; control < target; ++control) {
      expected = package.applyOperation(
          llvm::cantFail(
              package.makeGateDD(mlir::qco::HOp::getUnitaryMatrix().entries(),
                                 std::array{control})),
          expected);
      expected = package.applyOperation(
          llvm::cantFail(
              package.makeGateDD(mlir::qco::SOp::getUnitaryMatrix().entries(),
                                 std::array{target}, {{control}})),
          expected);
    }
    expected = package.applyOperation(
        llvm::cantFail(package.makeGateDD(
            mlir::qco::HOp::getUnitaryMatrix().entries(), std::array{target})),
        expected);
    EXPECT_NEAR(package.fidelity(*state, expected), 1., 1e-10);
    package.decRef(expected);
    package.decRef(*state);
  }
}

TEST(GenerateProgramTest, SamplesFanOutAgainstReference) {
  const auto benchmark = llvm::cantFail(FanOut::create({.controls = 5}));
  test::expectSamplingMatchesReference(benchmark);
  test::expectOpenQASMRoundTrip(benchmark, 2048);
}

TEST(GenerateProgramTest, SerializesTheLargestFanOutWithCompactLoops) {
  auto program = generate(llvm::cantFail(
      FanOut::create({.controls = FanOutOptions::MAX_CONTROLS})));
  ASSERT_TRUE(mlir::succeeded(program));
  // Generation must not expand a gate list with one operation per qubit.
  EXPECT_LT(test::countOperations(program->module()), 150U);
  test::expectJeffRoundTrip(std::move(*program));
}

} // namespace mqt::bench
