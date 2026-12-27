/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/BlockEncoding.hpp"
#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "PauliString.h"
#include "PortableExecution.h"
#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "llvm/Support/LogicalResult.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <utility>

namespace mqt::bench {

using namespace mlir;
using ::mqt::test::value;

TEST(GenerateProgramTest, BlockEncodingMatchesBothAncillaBlocks) {
  auto context = createCompilerContext();
  qc::QCProgramBuilder builder(context.get());
  auto ancilla = builder.allocQubit();
  auto data = builder.allocQubitRegisterStorage(2);
  detail::applyBlockEncoding(builder, ancilla, data, 2);
  auto program = value(QCProgram::fromModule(context, builder.finalize()));
  auto qco = value(std::move(program).intoQCO());
  auto package = value(dd::Package::create(3));
  auto matrix = value(qco::buildFunctionality(
      mlir::mqt::getEntryPoint(qco.module()), *package));

  // The ancilla is wire zero. Check both output blocks for every data input.
  for (size_t column = 0; column < 4; ++column) {
    for (size_t row = 0; row < 4; ++row) {
      SCOPED_TRACE(testing::PrintToString(std::pair{row, column}));
      const auto identity = row == column ? 1. : 0.;
      const auto flipped = row == 3 - column ? 1. : 0.;
      const auto success =
          value(dd::getValueByIndex(matrix, 3, 2 * row, 2 * column));
      const auto failure =
          value(dd::getValueByIndex(matrix, 3, 2 * row + 1, 2 * column));
      EXPECT_NEAR(std::abs(success - (3. * identity + flipped) / 4.), 0.,
                  1e-12);
      EXPECT_NEAR(
          std::abs(failure - std::numbers::sqrt3 * (flipped - identity) / 4.),
          0., 1e-12);
    }
  }
  package->decRef(matrix);
}

TEST(GenerateProgramTest, SamplesBlockEncodingAgainstReference) {
  test::expectSamplingMatchesReference(value(BlockEncoding::create()));
  test::expectPortableExecution(value(BlockEncoding::create({.dataQubits = 3})),
                                2048);
}

TEST(GenerateProgramTest, SerializesWideBlockEncodingWithCompactLoops) {
  constexpr size_t maxQubits = std::numeric_limits<int32_t>::max();
  const auto wide = value(BlockEncoding::create({.dataQubits = maxQubits}));
  test::expectStructuredCircuit(wide);
  test::expectJeffRoundTrip(value(generate(wide)));

  // The number of data qubits is a signed 32-bit loop bound in jeff.
  auto oversized = value(test::generateQCO(
      value(BlockEncoding::create({.dataQubits = maxQubits + 1}))));
  EXPECT_EQ(oversized.inspect().numQubits, maxQubits + 2);
  EXPECT_TRUE(failed(std::move(oversized).intoJeff()));
}

} // namespace mqt::bench
