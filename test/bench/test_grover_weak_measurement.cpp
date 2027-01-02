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
#include "bench/GroverWeakMeasurement.hpp"
#include "bench/JSON.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <cmath>
#include <limits>
#include <string>
#include <system_error>

namespace mqt::bench {

TEST(GroverWeakMeasurement, ResolvesTheDefaultMeasurementStrength) {
  const auto benchmark =
      llvm::cantFail(GroverWeakMeasurement::create({.markedBitstring = "101"}));
  ASSERT_TRUE(benchmark.options().measurementStrength);
  EXPECT_DOUBLE_EQ(*benchmark.options().measurementStrength,
                   std::exp2(-3. / 2.));
  EXPECT_EQ(benchmark.qubits(), 3);
  EXPECT_EQ(benchmark.output(), (Output{"result", 4}));
  EXPECT_EQ(benchmark.maxProbes(), 3U);
  EXPECT_NEAR(benchmark.probability("1101"), 0.5921664607218794, 1e-14);
  EXPECT_DOUBLE_EQ(benchmark.probability("1001"), 0.);
}

TEST(GroverWeakMeasurement, AcceptsStrengthsInTheProvenRegime) {
  const auto boundary = llvm::cantFail(GroverWeakMeasurement::create(
      {.markedBitstring = "10", .measurementStrength = 0.5}));
  EXPECT_DOUBLE_EQ(*boundary.options().measurementStrength, 0.5);

  const auto weaker = llvm::cantFail(GroverWeakMeasurement::create(
      {.markedBitstring = "0000", .measurementStrength = 0.125}));
  EXPECT_DOUBLE_EQ(*weaker.options().measurementStrength, 0.125);

  const auto largest = llvm::cantFail(GroverWeakMeasurement::create({
      .markedBitstring =
          std::string(GroverWeakMeasurementOptions::MAX_QUBITS, '0'),
  }));
  ASSERT_TRUE(largest.options().measurementStrength);
  EXPECT_DOUBLE_EQ(*largest.options().measurementStrength,
                   std::numeric_limits<double>::min());
}

TEST(GroverWeakMeasurement, RejectsUnsupportedOptions) {
  for (const auto& marked : {
           std::string{"0"},
           std::string{"0x"},
           std::string(GroverWeakMeasurementOptions::MAX_QUBITS + 1, '0'),
       }) {
    test::expectError(
        GroverWeakMeasurement::create({.markedBitstring = marked}),
        std::errc::invalid_argument);
  }

  for (const auto strength : {
           0.,
           -0.1,
           0.51,
           std::numeric_limits<double>::infinity(),
           std::numeric_limits<double>::quiet_NaN(),
       }) {
    test::expectError(
        GroverWeakMeasurement::create(
            {.markedBitstring = "00", .measurementStrength = strength}),
        std::errc::invalid_argument);
  }
  test::expectError(GroverWeakMeasurement::create({
                        .markedBitstring = "0000",
                        .measurementStrength = 0.3,
                    }),
                    std::errc::invalid_argument);
}

TEST(GroverWeakMeasurement, CountsOnlyDetectedMarksAsSuccess) {
  const auto benchmark =
      llvm::cantFail(GroverWeakMeasurement::create({.markedBitstring = "01"}));
  // The first iteration reaches the mark exactly. The two probes detect
  // it with unconditional probabilities 1/2 and 1/16.
  EXPECT_NEAR(benchmark.probability("101"), 9. / 16., 1e-15);
  EXPECT_NEAR(benchmark.probability("001"), 1. / 16., 1e-15);
  EXPECT_NEAR(benchmark.probability("000"), 1. / 8., 1e-15);
  const auto evaluation =
      llvm::cantFail(benchmark.evaluate({{"101", 9}, {"001", 1}, {"100", 6}}));
  EXPECT_EQ(evaluation.successProbability, 9. / 16.);
}

TEST(GroverWeakMeasurement, RoundTripsJSON) {
  const auto defaults = test::fromInstanceSpecification<GroverWeakMeasurement>(
      R"({"schema_version":1,"benchmark":"grover-weak-measurement","parameters":{"marked_bitstring":"10"}})");
  ASSERT_TRUE(defaults.options().measurementStrength);
  EXPECT_DOUBLE_EQ(*defaults.options().measurementStrength, 0.5);
  EXPECT_EQ(
      toInstanceSpecificationJSON(defaults),
      R"({"benchmark":"grover-weak-measurement","parameters":{"marked_bitstring":"10","measurement_strength":0.5},"schema_version":1})");
  const auto weaker = llvm::cantFail(GroverWeakMeasurement::create(
      {.markedBitstring = "10", .measurementStrength = 0.25}));
  const auto manifest = toManifestJSON(weaker);
  EXPECT_EQ(toManifestJSON(test::fromManifest<GroverWeakMeasurement>(manifest)),
            manifest);
  EXPECT_NE(manifest.find(R"("model":"grover_weak_measurement")"),
            std::string::npos);
  EXPECT_NE(manifest.find(R"("success_outcome":"110")"), std::string::npos);
}

TEST(GroverWeakMeasurement, DescribesJSONSchema) {
  const auto schema =
      llvm::cantFail(describeBenchmarkJSON("grover-weak-measurement"));
  EXPECT_NE(schema.find(R"("exclusiveMinimum":0)"), std::string::npos);
  EXPECT_NE(schema.find(R"("maximum":0.5)"), std::string::npos);
  EXPECT_NE(schema.find(R"("maxLength":2044)"), std::string::npos);
}

TEST(GroverWeakMeasurement, RejectsInvalidJSONParameters) {
  for (const auto* strength : {"0", "0.3", "true", "\"0.25\""}) {
    test::expectInvalidParameters(
        "grover-weak-measurement",
        std::string{R"({"marked_bitstring":"0000","measurement_strength":)"} +
            strength + "}",
        "strength");
  }
}

} // namespace mqt::bench
