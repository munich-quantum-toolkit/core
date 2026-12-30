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
#include "bench/JSON.hpp"
#include "bench/XAS.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <system_error>

namespace mqt::bench {

TEST(XAS, ValidatesSitesAndTimeIndex) {
  constexpr size_t maxSites = (std::numeric_limits<int64_t>::max() / 2) - 1;
  constexpr size_t maxTimeIndex = std::numeric_limits<uint32_t>::max();
  const auto wide = llvm::cantFail(
      XAS::create({.sites = maxSites, .timeIndex = maxTimeIndex}));
  EXPECT_EQ(wide.options().sites, maxSites);
  EXPECT_EQ(wide.options().timeIndex, maxTimeIndex);
  for (const size_t sites : {size_t{2}, maxSites + 1}) {
    test::expectError(XAS::create({.sites = sites}),
                      std::errc::invalid_argument);
  }
  test::expectError(XAS::create({.timeIndex = maxTimeIndex + 1}),
                    std::errc::invalid_argument);
}

TEST(XAS, GivesTheJointProbeDistribution) {
  const auto initial = llvm::cantFail(XAS::create({
      .sites = (std::numeric_limits<int64_t>::max() / 2) - 1,
      .timeIndex = 0,
  }));
  EXPECT_DOUBLE_EQ(initial.probability("00"), 0.5);
  EXPECT_DOUBLE_EQ(initial.probability("01"), 0.5);

  // The triangle has energies 1, 4, 4 and C(π) = 1/3.
  const auto triangle =
      llvm::cantFail(XAS::create({.sites = 3, .timeIndex = 6}));
  EXPECT_NEAR(triangle.probability("00"), 1. / 3., 1e-12);

  // The four energies 1, 3, 5, 3 give C(π/6) = −3i/4.
  const auto benchmark = llvm::cantFail(XAS::create());
  EXPECT_EQ(benchmark.output(), (Output{"result", 2}));
  EXPECT_NEAR(benchmark.probability("00"), 1. / 16., 1e-12);
  EXPECT_NEAR(benchmark.probability("01"), 7. / 16., 1e-12);
  EXPECT_NEAR(benchmark.probability("10"), 1. / 16., 1e-12);
  EXPECT_NEAR(benchmark.probability("11"), 7. / 16., 1e-12);
  const auto evaluation = llvm::cantFail(
      benchmark.evaluate({{"00", 1}, {"01", 7}, {"10", 1}, {"11", 7}}));
  EXPECT_NEAR(evaluation.totalVariationDistance, 0., 1e-12);
  EXPECT_NEAR(evaluation.squaredHellingerFidelity, 1., 1e-12);
  EXPECT_FALSE(evaluation.successProbability);
}

TEST(XAS, RoundTripsJSON) {
  const auto defaults = test::fromInstanceSpecification<XAS>(
      R"({"schema_version":1,"benchmark":"xas","parameters":{}})");
  EXPECT_EQ(
      toInstanceSpecificationJSON(defaults),
      R"({"benchmark":"xas","parameters":{"sites":4,"time_index":1},"schema_version":1})");

  constexpr auto instance =
      R"({"benchmark":"xas","parameters":{"sites":5,"time_index":2},"schema_version":1})";
  const auto benchmark = test::fromInstanceSpecification<XAS>(instance);
  EXPECT_EQ(toInstanceSpecificationJSON(benchmark), instance);
  const auto manifest = toManifestJSON(benchmark);
  const auto restored = test::fromManifest<XAS>(manifest);
  EXPECT_EQ(toManifestJSON(restored), manifest);
  EXPECT_EQ(restored.options().sites, 5U);
  EXPECT_EQ(restored.options().timeIndex, 2U);
  EXPECT_NE(manifest.find(R"("model":"xas")"), std::string::npos);
  EXPECT_NE(manifest.find(R"("parameters":{"sites":5,"time_index":2})"),
            std::string::npos);
}

TEST(XAS, DescribesJSONSchema) {
  const auto schema = llvm::cantFail(describeBenchmarkJSON("xas"));
  EXPECT_NE(
      schema.find(
          R"("sites":{"default":4,"maximum":4611686018427387902,"minimum":3,"type":"integer"})"),
      std::string::npos);
  EXPECT_NE(
      schema.find(
          R"("time_index":{"default":1,"maximum":4294967295,"minimum":0,"type":"integer"})"),
      std::string::npos);
}

TEST(XAS, RejectsInvalidJSONParameters) {
  test::expectInvalidParameters("xas", R"({"sites":2})", "sites");
  test::expectInvalidParameters("xas", R"({"time_index":4294967296})",
                                "time index");
}

} // namespace mqt::bench
