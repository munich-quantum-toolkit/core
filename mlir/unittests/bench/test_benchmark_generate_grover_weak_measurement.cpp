/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/GroverWeakMeasurement.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <numbers>

namespace mqt::bench {

using namespace mlir;

TEST(GenerateProgramTest, EmitsWeakMeasurementAfterEachGroverIteration) {
  auto program = generate(llvm::cantFail(GroverWeakMeasurement::create(
      {.markedBitstring = "01", .measurementStrength = 0.5})));
  ASSERT_TRUE(mlir::succeeded(program));
  auto moduleOp = program->module();

  SmallVector<scf::WhileOp> loops;
  moduleOp.walk([&](scf::WhileOp loop) { loops.push_back(loop); });
  ASSERT_EQ(loops.size(), 1U);
  auto loop = loops.front();

  SmallVector<qc::CtrlOp> controls;
  loop.walk([&](qc::CtrlOp control) { controls.push_back(control); });
  ASSERT_EQ(controls.size(), 3U);
  auto detector = controls.back();
  EXPECT_EQ(detector.getNumControls(), 2U);
  ASSERT_EQ(detector.getNumTargets(), 1U);
  auto rotation = dyn_cast_if_present<qc::RYOp>(
      mlir::mqt::getSoleBodyUnitary<qc::UnitaryOpInterface>(*detector.getBody())
          .getOperation());
  ASSERT_TRUE(rotation);

  SmallVector<qc::MeasureOp> loopMeasurements;
  loop.walk([&](qc::MeasureOp measurement) {
    loopMeasurements.push_back(measurement);
  });
  ASSERT_EQ(loopMeasurements.size(), 1U);
  auto detection = loopMeasurements.front();
  EXPECT_EQ(detector.getTarget(0), detection.getQubit());

  auto angle = rotation.getTheta().getDefiningOp<arith::ConstantOp>();
  ASSERT_TRUE(angle);
  auto angleValue = dyn_cast<FloatAttr>(angle.getValue());
  ASSERT_TRUE(angleValue);
  EXPECT_NEAR(angleValue.getValueAsDouble(), std::numbers::pi / 2., 1e-15);
}

TEST(GenerateProgramTest, SamplesGroverWeakMeasurementAgainstReference) {
  auto program = test::generateQCO(llvm::cantFail(
      GroverWeakMeasurement::create({.markedBitstring = "110"})));
  ASSERT_TRUE(mlir::succeeded(program));
  auto counts =
      qco::sample(mlir::mqt::getEntryPoint(program->module()), 64, 17);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(*counts, (Counts{{"110", 64}}));
}

TEST(GenerateProgramTest, RetriesUntilWeakDetection) {
  using ::mqt::test::value;
  const auto benchmark = value(GroverWeakMeasurement::create(
      {.markedBitstring = "01", .measurementStrength = 0.5}));
  test::checkDirectAndCompiled(
      value(generate(benchmark)), [](mlir::QCOProgram program) {
        // A miss leaves the marked state. Its probability drops from 1 to
        // 1/4 at the next Grover iteration. Each detection has strength 1/2.
        test::expectRetryTail(program, 0, 0.5);
        test::expectRetryTail(program, 1, 7. / 16.);
        auto counts = value(
            qco::sample(mlir::mqt::getEntryPoint(program.module()), 64, 17));
        EXPECT_EQ(counts, (Counts{{"01", 64}}));
      });
}

} // namespace mqt::bench
