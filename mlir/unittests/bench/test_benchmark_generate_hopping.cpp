/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/CostEvaluation.hpp"
#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/bench/Generate.h"
#include "mqt/bench/Hopping.h"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <cstdint>
#include <variant>
#include <vector>

namespace mqt::bench {

using namespace mlir;
using ::mqt::test::value;

TEST(GenerateProgramTest, HoppingSharesParityAcrossRotations) {
  const std::vector<CompilerTarget::Coupling> edges{{0, 1}};
  const auto hopping = value(Hopping::create(edges));
  const auto separate =
      value(Hopping::create(edges, hopping.seed(), HoppingMethod::Separate));
  EXPECT_GE(hopping.angle(), 0.5);
  EXPECT_LT(hopping.angle(), 1.);
  EXPECT_EQ(hopping.angle(), separate.angle());
  EXPECT_EQ(hopping.initialLayout(), separate.initialLayout());
  EXPECT_EQ(generate(hopping).inspect().gateCounts.at("cx"), 2U);
  EXPECT_EQ(generate(separate).inspect().gateCounts.at("cx"), 4U);

  const auto ref = hopping.reference();
  EXPECT_EQ(ref.metric, CostMetric::NativeCXCount);
  EXPECT_EQ(ref.minimum, 2U);
  EXPECT_EQ(generateReference(hopping).inspect().gateCounts.at("cx"),
            ref.minimum);
}

TEST(GenerateProgramTest, HoppingRequiresAnEdge) {
  auto empty = Hopping::create({});
  EXPECT_FALSE(empty);
  llvm::consumeError(empty.takeError());
}

TEST(GenerateProgramTest, SharesWideParityAcrossBranches) {
  std::vector<CompilerTarget::Coupling> edges;
  for (int64_t i = 1; i < 64; ++i) {
    edges.emplace_back((i - 1) / 2, i);
  }
  const auto hopping =
      value(Hopping::create(edges, 10, HoppingMethod::Separate));
  const TargetEnvironment environment(
      hopping.target(),
      value(PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM3)));
  auto compiled =
      runDefaultPipeline(generate(hopping), ProgramFormat::QC, environment);
  MQT_ASSERT_SUCCESS(compiled);
  EXPECT_EQ(std::get<QCProgram>(*compiled).inspect().gateCounts.at("cx"),
            hopping.reference().minimum);
}

} // namespace mqt::bench
