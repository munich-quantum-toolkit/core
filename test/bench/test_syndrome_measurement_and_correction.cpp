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
#include "bench/SyndromeMeasurementAndCorrection.hpp"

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

TEST(SyndromeMeasurementAndCorrection, ValidatesDataWidthAndChecksRecovery) {
  const auto benchmark =
      llvm::cantFail(SyndromeMeasurementAndCorrection::create());
  EXPECT_EQ(benchmark.options().dataQubits, 3U);
  constexpr auto maxQubits =
      static_cast<size_t>(std::numeric_limits<uint64_t>::max() / 3);
  EXPECT_EQ(llvm::cantFail(SyndromeMeasurementAndCorrection::create(
                               {.dataQubits = maxQubits}))
                .options()
                .dataQubits,
            maxQubits);
  for (const size_t dataQubits : {size_t{1}, size_t{4}, maxQubits + 2}) {
    test::expectError(
        SyndromeMeasurementAndCorrection::create({.dataQubits = dataQubits}),
        std::errc::invalid_argument);
  }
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

TEST(SyndromeMeasurementAndCorrection, RoundTripsJSON) {
  const auto defaults = test::fromInstanceSpecification<
      SyndromeMeasurementAndCorrection>(
      R"({"schema_version":1,"benchmark":"syndrome-measurement-and-correction","parameters":{}})");
  EXPECT_EQ(
      toInstanceSpecificationJSON(defaults),
      R"({"benchmark":"syndrome-measurement-and-correction","parameters":{"data_qubits":3},"schema_version":1})");

  const auto benchmark = llvm::cantFail(
      SyndromeMeasurementAndCorrection::create({.dataQubits = 5}));
  const auto instance = toInstanceSpecificationJSON(benchmark);
  EXPECT_EQ(
      toInstanceSpecificationJSON(
          test::fromInstanceSpecification<SyndromeMeasurementAndCorrection>(
              instance)),
      instance);
  const auto manifest = toManifestJSON(benchmark);
  EXPECT_EQ(toManifestJSON(
                test::fromManifest<SyndromeMeasurementAndCorrection>(manifest)),
            manifest);
  test::expectManifestBenchmark(manifest,
                                "syndrome-measurement-and-correction");
  EXPECT_NE(manifest.find("\"model\":\"syndrome_measurement_and_correction\""),
            std::string::npos);
  EXPECT_NE(manifest.find(R"("parameters":{"data_qubits":5})"),
            std::string::npos);
}

TEST(SyndromeMeasurementAndCorrection, UsesSemanticCaseIds) {
  const auto defaults =
      llvm::cantFail(SyndromeMeasurementAndCorrection::create());
  EXPECT_EQ(caseId(defaults),
            caseId(llvm::cantFail(
                SyndromeMeasurementAndCorrection::create({.dataQubits = 3}))));
  EXPECT_NE(caseId(defaults),
            caseId(llvm::cantFail(
                SyndromeMeasurementAndCorrection::create({.dataQubits = 5}))));
  EXPECT_EQ(caseId(defaults),
            "sha256-"
            "ae19fd449671b92b090b6e690a286312e8e6262d5c834a70a9f0ddfda8314637");
}

TEST(SyndromeMeasurementAndCorrection, DescribesJSONSchema) {
  const auto schema = llvm::cantFail(
      describeBenchmarkJSON("syndrome-measurement-and-correction"));
  EXPECT_NE(schema.find(R"("default":3)"), std::string::npos);
  EXPECT_NE(schema.find(R"("minimum":3)"), std::string::npos);
  EXPECT_NE(schema.find(R"("not":{"multipleOf":2})"), std::string::npos);
  EXPECT_NE(
      schema.find("\"maximum\":" +
                  std::to_string(std::numeric_limits<uint64_t>::max() / 3)),
      std::string::npos);
}

TEST(SyndromeMeasurementAndCorrection, RejectsInvalidJSONParameters) {
  expectInvalidJSON(
      [] {
        return parseInstanceSpecificationJSON(
            R"({"schema_version":1,"benchmark":"syndrome-measurement-and-correction","parameters":{"data_qubits":4}})");
      },
      "data qubits must be odd");
  expectInvalidJSON(
      [] {
        return parseInstanceSpecificationJSON(
            R"({"schema_version":1,"benchmark":"syndrome-measurement-and-correction","parameters":{"extra":true}})");
      },
      "extra");
}

} // namespace mqt::bench
