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
#include "bench/Teleportation.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <system_error>

namespace mqt::bench {

using test::expectInvalidJSON;

TEST(Teleportation, ChecksTheTeleportedState) {
  const Teleportation benchmark;
  EXPECT_EQ(benchmark.output(), (Output{"result", 1}));
  EXPECT_DOUBLE_EQ(benchmark.probability("0"), 1.);
  EXPECT_DOUBLE_EQ(benchmark.probability("1"), 0.);
  test::expectError(benchmark.evaluate({{"00", 1}}),
                    std::errc::invalid_argument);
  test::expectError(benchmark.evaluate({{"x", 1}}),
                    std::errc::invalid_argument);

  const auto exact = llvm::cantFail(benchmark.evaluate({{"0", 8}}));
  EXPECT_DOUBLE_EQ(exact.totalVariationDistance, 0.);
  EXPECT_DOUBLE_EQ(exact.squaredHellingerFidelity, 1.);
  EXPECT_EQ(exact.successProbability, 1.);

  const auto noisy = llvm::cantFail(benchmark.evaluate({{"0", 6}, {"1", 2}}));
  EXPECT_DOUBLE_EQ(noisy.totalVariationDistance, 0.25);
  EXPECT_DOUBLE_EQ(noisy.squaredHellingerFidelity, 0.75);
  EXPECT_EQ(noisy.successProbability, 0.75);

  // The numerator rounds if it is converted to double before division.
  constexpr auto digits =
      static_cast<unsigned>(std::numeric_limits<double>::digits);
  constexpr auto shots = static_cast<size_t>((uint64_t{1} << digits) + 2);
  const auto rare =
      llvm::cantFail(benchmark.evaluate({{"0", shots - 1}, {"1", 1}}));
  EXPECT_EQ(rare.successProbability, rare.squaredHellingerFidelity);
  EXPECT_DOUBLE_EQ(rare.totalVariationDistance,
                   1. / static_cast<double>(shots));
}

TEST(Teleportation, RoundTripsJSON) {
  const auto parsed = test::fromInstanceSpecification<Teleportation>(
      R"({"schema_version":1,"benchmark":"teleportation","parameters":{}})");
  EXPECT_EQ(
      toInstanceSpecificationJSON(parsed),
      R"({"benchmark":"teleportation","parameters":{},"schema_version":1})");

  const Teleportation benchmark;
  const auto manifest = toManifestJSON(benchmark);
  EXPECT_EQ(toManifestJSON(test::fromManifest<Teleportation>(manifest)),
            manifest);
  test::expectManifestBenchmark(manifest, "teleportation");
  EXPECT_NE(manifest.find("\"model\":\"teleportation\""), std::string::npos);
  EXPECT_NE(manifest.find("\"parameters\":{}"), std::string::npos);
}

TEST(Teleportation, UsesSemanticCaseIds) {
  EXPECT_EQ(caseId(Teleportation{}),
            "sha256-"
            "de1348477e2604539b963a28bc19f5d3ed27ed86fc6608366bbc6eb9b55855f6");
}

TEST(Teleportation, DescribesJSONSchema) {
  EXPECT_NE(
      llvm::cantFail(describeBenchmarkJSON("teleportation"))
          .find(
              R"("parameters":{"additionalProperties":false,"properties":{},"type":"object"})"),
      std::string::npos);
}

TEST(Teleportation, RejectsInvalidJSONParameters) {
  expectInvalidJSON(
      [] {
        return parseInstanceSpecificationJSON(
            R"({"schema_version":1,"benchmark":"teleportation","parameters":{"qubits":3}})");
      },
      "qubits");
}

} // namespace mqt::bench
