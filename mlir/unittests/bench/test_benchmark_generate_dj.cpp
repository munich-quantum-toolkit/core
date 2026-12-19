/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/DJ.hpp"
#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"

#include "PortableExecution.h"
#include "TestUtils.h"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <complex>
#include <numbers>

namespace mqt::bench {

TEST(GenerateProgramTest, DecodesConstantAndBalancedDeutschJozsaOracles) {
  test::expectPortableExecution(
      llvm::cantFail(DJ::create({.mask = "000", .offset = true})), 1);
  test::expectPortableExecution(llvm::cantFail(DJ::create({.mask = "011"})), 1);
}

TEST(GenerateProgramTest, DeutschJozsaOffsetChangesTheOraclePhase) {
  // For a zero mask the state is (-1)^offset |0>|->. Counts lose the sign.
  for (const bool offset : {false, true}) {
    SCOPED_TRACE(offset);
    auto program = test::generateQCO(
        llvm::cantFail(DJ::create({.mask = "0", .offset = offset})));
    ASSERT_TRUE(mlir::succeeded(program));
    auto package = llvm::cantFail(dd::Package::create(0));
    auto state = mlir::qco::simulateStatevector(
        mlir::mqt::getEntryPoint(program->module()), *package);
    ASSERT_TRUE(mlir::succeeded(state));
    const auto amplitude = llvm::cantFail(state->getValueByPath(2, "00"));
    EXPECT_NEAR(amplitude.real(), (offset ? -1. : 1.) / std::numbers::sqrt2,
                1e-10);
  }
}

TEST(GenerateProgramTest, KeepsDJStructured) {
  test::expectStructuredCircuit(
      llvm::cantFail(DJ::create({.mask = test::alternatingBits()})));
}

} // namespace mqt::bench
