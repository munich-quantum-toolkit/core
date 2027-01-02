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
#include "bench/ToffoliHeavy.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <system_error>

namespace mqt::bench {

TEST(ToffoliHeavy, ValidatesTripleCount) {
  constexpr size_t maxTriples = std::numeric_limits<int64_t>::max() / 3;
  const auto wide =
      llvm::cantFail(ToffoliHeavy::create({.triples = maxTriples}));
  EXPECT_EQ(wide.options().triples, maxTriples);
  EXPECT_EQ(wide.output().width, (3 * maxTriples) + 1);
  for (const size_t triples : {size_t{0}, maxTriples + 1}) {
    test::expectError(ToffoliHeavy::create({.triples = triples}),
                      std::errc::invalid_argument);
  }
}

TEST(ToffoliHeavy, ChecksParityAgainstTheMeasuredTriples) {
  const auto benchmark = llvm::cantFail(ToffoliHeavy::create());
  EXPECT_EQ(benchmark.output(), (Output{"result", 7}));
  EXPECT_DOUBLE_EQ(benchmark.probability("0111111"), 1. / 64.);
  EXPECT_DOUBLE_EQ(benchmark.probability("1011111"), 1. / 64.);
  EXPECT_DOUBLE_EQ(benchmark.probability("1111111"), 0.);
  const auto evaluation = llvm::cantFail(
      benchmark.evaluate({{"0111111", 1}, {"1011111", 2}, {"1111111", 1}}));
  EXPECT_EQ(evaluation.successProbability, 0.75);
}

TEST(ToffoliHeavy, ScoresParityEvenWhenIndividualProbabilitiesUnderflow) {
  const auto benchmark = llvm::cantFail(ToffoliHeavy::create({.triples = 400}));
  const std::string zero(benchmark.output().width, '0');
  EXPECT_EQ(benchmark.probability(zero), 0.);
  EXPECT_EQ(llvm::cantFail(benchmark.evaluate({{zero, 1}})).successProbability,
            1.);
}

TEST(ToffoliHeavy, RoundTripsJSON) {
  const auto defaults = test::fromInstanceSpecification<ToffoliHeavy>(
      R"({"schema_version":1,"benchmark":"toffoli-heavy","parameters":{}})");
  EXPECT_EQ(
      toInstanceSpecificationJSON(defaults),
      R"({"benchmark":"toffoli-heavy","parameters":{"triples":2},"schema_version":1})");

  constexpr auto instance =
      R"({"benchmark":"toffoli-heavy","parameters":{"triples":5},"schema_version":1})";
  const auto benchmark =
      test::fromInstanceSpecification<ToffoliHeavy>(instance);
  EXPECT_EQ(toInstanceSpecificationJSON(benchmark), instance);
  const auto manifest = toManifestJSON(benchmark);
  const auto restored = test::fromManifest<ToffoliHeavy>(manifest);
  EXPECT_EQ(toManifestJSON(restored), manifest);
  EXPECT_EQ(restored.options().triples, 5U);
  EXPECT_NE(manifest.find(R"("model":"toffoli_heavy")"), std::string::npos);
  EXPECT_NE(manifest.find(R"("parameters":{"triples":5})"), std::string::npos);
}

TEST(ToffoliHeavy, DescribesJSONSchema) {
  const auto schema = llvm::cantFail(describeBenchmarkJSON("toffoli-heavy"));
  EXPECT_NE(
      schema.find(
          R"("triples":{"default":2,"maximum":3074457345618258602,"minimum":1,"type":"integer"})"),
      std::string::npos);
}

TEST(ToffoliHeavy, RejectsInvalidJSONParameters) {
  test::expectInvalidParameters("toffoli-heavy", R"({"triples":0})", "triples");
}

} // namespace mqt::bench
