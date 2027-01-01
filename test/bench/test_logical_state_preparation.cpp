/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/JSON.hpp"
#include "bench/LogicalStatePreparation.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <string>
#include <system_error>

namespace mqt::bench {

TEST(LogicalStatePreparation, ValidatesDistanceAndChecksTheLogicalState) {
  const auto benchmark = llvm::cantFail(LogicalStatePreparation::create());
  EXPECT_EQ(benchmark.options().distance, 3U);
  constexpr auto maxDistance = LogicalStatePreparationOptions::MAX_DISTANCE;
  EXPECT_EQ(
      llvm::cantFail(LogicalStatePreparation::create({.distance = maxDistance}))
          .options()
          .distance,
      maxDistance);
  for (const size_t distance : {size_t{1}, maxDistance + 1}) {
    test::expectError(LogicalStatePreparation::create({.distance = distance}),
                      std::errc::invalid_argument);
  }
  test::expectZeroBitReference(benchmark);
  const auto verified = llvm::cantFail(LogicalStatePreparation::create(
      {.distance = 5, .verificationRounds = 2}));
  EXPECT_EQ(verified.output().width, 2U);
  EXPECT_EQ(verified.probability("00"), 1.);
  EXPECT_EQ(verified.probability("10"), 0.);
  EXPECT_NE(
      caseId(llvm::cantFail(LogicalStatePreparation::create({.distance = 5}))),
      caseId(verified));
  EXPECT_NE(toManifestJSON(verified).find(R"("success_outcome":"00")"),
            std::string::npos);
}

TEST(LogicalStatePreparation, RoundTripsJSON) {
  const auto defaults = test::fromInstanceSpecification<
      LogicalStatePreparation>(
      R"({"schema_version":1,"benchmark":"logical-state-preparation","parameters":{}})");
  EXPECT_EQ(
      toInstanceSpecificationJSON(defaults),
      R"({"benchmark":"logical-state-preparation","parameters":{"distance":3},"schema_version":1})");

  const auto benchmark =
      llvm::cantFail(LogicalStatePreparation::create({.distance = 2}));
  const auto instance = toInstanceSpecificationJSON(benchmark);
  EXPECT_EQ(
      toInstanceSpecificationJSON(
          test::fromInstanceSpecification<LogicalStatePreparation>(instance)),
      instance);
  const auto manifest = toManifestJSON(benchmark);
  EXPECT_EQ(
      toManifestJSON(test::fromManifest<LogicalStatePreparation>(manifest)),
      manifest);
  EXPECT_NE(manifest.find("\"model\":\"logical_state_preparation\""),
            std::string::npos);
  EXPECT_NE(manifest.find(R"("parameters":{"distance":2})"), std::string::npos);
}

TEST(LogicalStatePreparation, UsesSemanticCaseIds) {
  const auto defaults = llvm::cantFail(LogicalStatePreparation::create());
  EXPECT_EQ(
      caseId(defaults),
      caseId(llvm::cantFail(LogicalStatePreparation::create({.distance = 3}))));
  EXPECT_NE(
      caseId(defaults),
      caseId(llvm::cantFail(LogicalStatePreparation::create({.distance = 4}))));
  EXPECT_EQ(caseId(defaults),
            "sha256-"
            "6f4e566df0f8e7238a77675ed7d640c5e6277afbe2b0e6e0e252b77fce0759d1");
}

TEST(LogicalStatePreparation, DescribesJSONSchema) {
  const auto schema =
      llvm::cantFail(describeBenchmarkJSON("logical-state-preparation"));
  EXPECT_NE(schema.find(R"("default":3)"), std::string::npos);
  EXPECT_NE(schema.find(R"("minimum":2)"), std::string::npos);
  EXPECT_NE(
      schema.find("\"maximum\":" +
                  std::to_string(LogicalStatePreparationOptions::MAX_DISTANCE)),
      std::string::npos);
  EXPECT_NE(schema.find(R"("verification_rounds":false)"), std::string::npos);
  EXPECT_NE(schema.find(R"("distance":{"maximum":4})"), std::string::npos);
}

TEST(LogicalStatePreparation, RejectsInvalidJSONParameters) {
  test::expectInvalidParameters("logical-state-preparation",
                                R"({"distance":1})", "distance");
  test::expectInvalidParameters("logical-state-preparation",
                                R"({"verification_rounds":0})",
                                "verification rounds");
  test::expectInvalidParameters("logical-state-preparation",
                                R"({"distance":2,"verification_rounds":1})",
                                "distance");
  test::expectInvalidParameters("logical-state-preparation",
                                R"({"distance":5,"verification_rounds":1})",
                                "verification rounds");
  test::expectInvalidParameters("logical-state-preparation",
                                R"({"extra":true})", "extra");
}

} // namespace mqt::bench
