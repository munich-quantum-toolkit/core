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
#include "bench/Teleportation.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <utility>

namespace mqt::bench {

using namespace mlir;
using ::mqt::test::value;

TEST(GenerateProgramTest, PreservesEntanglementThroughTeleportation) {
  auto program = value(test::generateQCO(Teleportation{}));
  EXPECT_EQ(program.inspect().numQubits, 4U);
  const auto counts =
      value(qco::sample(mlir::mqt::getEntryPoint(program.module()), 128, 17));
  EXPECT_EQ(counts, (Counts{{"0", 128}}));
}

TEST(GenerateProgramTest, ChecksEachTeleportationBranch) {
  enum class Omit : uint8_t { Neither, X, Z };
  for (const auto omit : {Omit::Neither, Omit::X, Omit::Z}) {
    SCOPED_TRACE(::testing::PrintToString(omit));
    auto program = value(generate(Teleportation{}));
    auto entry = mlir::mqt::getEntryPoint(program.module());
    auto& block = entry.front();
    auto measurements = llvm::to_vector(block.getOps<qc::MeasureOp>());
    auto corrections = llvm::to_vector(block.getOps<scf::IfOp>());
    ASSERT_EQ(measurements.size(), 4U);
    ASSERT_EQ(corrections.size(), 2U);

    // Both corrections must act on Bob's qubit. Correcting the reference
    // instead would also pass the Bell check.
    qc::XOp x;
    qc::ZOp z;
    corrections[0].walk([&](qc::XOp op) { x = op; });
    corrections[1].walk([&](qc::ZOp op) { z = op; });
    ASSERT_TRUE(x);
    ASSERT_TRUE(z);
    EXPECT_EQ(x.getQubit(0), measurements.back().getQubit());
    EXPECT_EQ(z.getQubit(0), measurements.back().getQubit());

    if (omit != Omit::Neither) {
      corrections[omit == Omit::X ? 0 : 1].erase();
    }
    // Return the two measurement bits alongside the benchmark's Bell check.
    Value message = measurements[0].getResult();
    Value alice = measurements[1].getResult();
    ASSERT_TRUE(succeeded(
        entry.insertResults({1, 1}, {message.getType(), alice.getType()},
                            {DictionaryAttr{}, DictionaryAttr{}})));
    block.getTerminator()->insertOperands(1, {message, alice});
    const auto check = [omit](QCOProgram qco) {
      const auto counts =
          value(qco::sample(mlir::mqt::getEntryPoint(qco.module()), 1024, 17));
      ASSERT_EQ(counts.size(), 4U);
      for (const auto& [bits, count] : counts) {
        SCOPED_TRACE(bits);
        ASSERT_EQ(bits.size(), 3U);
        // In big-endian order Alice controls X and the message controls Z.
        const bool failedCheck = (omit == Omit::X && bits[0] == '1') ||
                                 (omit == Omit::Z && bits[1] == '1');
        EXPECT_EQ(bits[2], failedCheck ? '1' : '0');
        EXPECT_NEAR(count, 256., 80.);
      }
    };
    test::checkDirectAndCompiled(std::move(program), check);
  }
}

} // namespace mqt::bench
