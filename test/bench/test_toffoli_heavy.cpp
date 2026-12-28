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

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <system_error>

namespace mqt::bench {

TEST(ToffoliHeavy, ValidatesTripleCount) {
  constexpr size_t maxTriples = std::numeric_limits<int64_t>::max() / 3;
  const auto wide =
      llvm::cantFail(ToffoliHeavy::create({.triples = maxTriples}));
  EXPECT_EQ(wide.options().triples, maxTriples);
  EXPECT_DOUBLE_EQ(wide.probability("1"), 0.5);
  for (const size_t triples : {size_t{0}, maxTriples + 1}) {
    test::expectError(ToffoliHeavy::create({.triples = triples}),
                      std::errc::invalid_argument);
  }
}

TEST(ToffoliHeavy, GivesTheParityDistribution) {
  const auto single = llvm::cantFail(ToffoliHeavy::create({.triples = 1}));
  EXPECT_DOUBLE_EQ(single.probability("1"), 0.125);
  const auto benchmark = llvm::cantFail(ToffoliHeavy::create());
  EXPECT_EQ(benchmark.options().triples, 2U);
  EXPECT_EQ(benchmark.output(), (Output{"result", 1}));
  EXPECT_DOUBLE_EQ(benchmark.probability("0"), 25. / 32.);
  EXPECT_DOUBLE_EQ(benchmark.probability("1"), 7. / 32.);
}

TEST(ToffoliHeavy, EvaluatesTheReferenceWithoutASuccessOutcome) {
  const auto benchmark = llvm::cantFail(ToffoliHeavy::create({.triples = 3}));
  const auto evaluation =
      llvm::cantFail(benchmark.evaluate({{"0", 91}, {"1", 37}}));
  EXPECT_DOUBLE_EQ(evaluation.totalVariationDistance, 0.);
  EXPECT_DOUBLE_EQ(evaluation.squaredHellingerFidelity, 1.);
  EXPECT_FALSE(evaluation.successProbability);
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
  EXPECT_TRUE(llvm::StringRef(manifest).contains(R"("model":"toffoli_heavy")"));
  EXPECT_TRUE(
      llvm::StringRef(manifest).contains(R"("parameters":{"triples":5})"));
}

TEST(ToffoliHeavy, DescribesJSONSchema) {
  const auto schema = llvm::cantFail(describeBenchmarkJSON("toffoli-heavy"));
  EXPECT_TRUE(llvm::StringRef(schema).contains(
      R"("triples":{"default":2,"maximum":3074457345618258602,"minimum":1,"type":"integer"})"));
}

TEST(ToffoliHeavy, RejectsInvalidJSONParameters) {
  test::expectInvalidParameters("toffoli-heavy", R"({"triples":0})", "triples");
}

} // namespace mqt::bench
