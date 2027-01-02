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

#include "llvm/ADT/SmallVector.h"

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

TEST(GenerateProgramTest, DetectsEitherMissingTeleportationCorrection) {
  for (const bool omitX : {false, true}) {
    SCOPED_TRACE(omitX);
    auto program = value(generate(Teleportation{}));
    auto& block = mlir::mqt::getEntryPoint(program.module()).front();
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

    // Without one correction the Bell check fails on half the branches.
    corrections[omitX ? 0 : 1].erase();
    auto qco = value(std::move(program).intoQCO());
    const auto counts =
        value(qco::sample(mlir::mqt::getEntryPoint(qco.module()), 256, 17));
    ASSERT_TRUE(counts.contains("1"));
    EXPECT_NEAR(counts.at("1"), 128., 48.);
  }
}

} // namespace mqt::bench
