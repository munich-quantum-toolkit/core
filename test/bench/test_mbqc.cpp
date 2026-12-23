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
#include "bench/MBQC.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <string>
#include <system_error>

namespace mqt::bench {

using test::expectInvalidJSON;

TEST(MBQC, ChecksTheRotatedState) {
  const MBQC benchmark;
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
}

TEST(MBQC, RoundTripsJSON) {
  const auto parsed = test::fromInstanceSpecification<MBQC>(
      R"({"schema_version":1,"benchmark":"mbqc","parameters":{}})");
  EXPECT_EQ(toInstanceSpecificationJSON(parsed),
            R"({"benchmark":"mbqc","parameters":{},"schema_version":1})");

  const MBQC benchmark;
  const auto manifest = toManifestJSON(benchmark);
  EXPECT_EQ(toManifestJSON(test::fromManifest<MBQC>(manifest)), manifest);
  test::expectManifestBenchmark(manifest, "mbqc");
  EXPECT_NE(manifest.find("\"model\":\"mbqc\""), std::string::npos);
  EXPECT_NE(manifest.find("\"parameters\":{}"), std::string::npos);
}

TEST(MBQC, UsesSemanticCaseIds) {
  EXPECT_EQ(caseId(MBQC{}),
            "sha256-"
            "de620451ed4252d9b059741647d22f74680be081bca1d4ef1ea0fadac987850e");
}

TEST(MBQC, DescribesJSONSchema) {
  EXPECT_NE(
      llvm::cantFail(describeBenchmarkJSON("mbqc"))
          .find(
              R"("parameters":{"additionalProperties":false,"properties":{},"type":"object"})"),
      std::string::npos);
}

TEST(MBQC, RejectsInvalidJSONParameters) {
  expectInvalidJSON(
      [] {
        return parseInstanceSpecificationJSON(
            R"({"schema_version":1,"benchmark":"mbqc","parameters":{"qubits":3}})");
      },
      "qubits");
}

} // namespace mqt::bench
