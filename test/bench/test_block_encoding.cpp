/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/BlockEncoding.hpp"
#include "bench/Evaluation.hpp"
#include "bench/JSON.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <system_error>

namespace mqt::bench {

TEST(BlockEncoding, ValidatesDataWidth) {
  constexpr size_t maxQubits = std::numeric_limits<int64_t>::max();
  const auto wide =
      llvm::cantFail(BlockEncoding::create({.dataQubits = maxQubits}));
  EXPECT_EQ(wide.options().dataQubits, maxQubits);
  for (const size_t dataQubits : {size_t{0}, maxQubits + 1}) {
    test::expectError(BlockEncoding::create({.dataQubits = dataQubits}),
                      std::errc::invalid_argument);
  }
}

TEST(BlockEncoding, GivesTheAncillaAndParityDistribution) {
  const auto benchmark = llvm::cantFail(BlockEncoding::create());
  EXPECT_EQ(benchmark.options().dataQubits, 1U);
  EXPECT_EQ(benchmark.output(), (Output{"result", 2}));
  EXPECT_DOUBLE_EQ(benchmark.probability("00"), 0.5);
  EXPECT_DOUBLE_EQ(benchmark.probability("01"), 0.125);
  EXPECT_DOUBLE_EQ(benchmark.probability("10"), 0.375);
  EXPECT_DOUBLE_EQ(benchmark.probability("11"), 0.);
}

TEST(BlockEncoding, EvaluatesTheReferenceWithoutASuccessOutcome) {
  const auto benchmark =
      llvm::cantFail(BlockEncoding::create({.dataQubits = 3}));
  const auto evaluation =
      llvm::cantFail(benchmark.evaluate({{"00", 4}, {"01", 1}, {"10", 3}}));
  EXPECT_DOUBLE_EQ(evaluation.totalVariationDistance, 0.);
  EXPECT_DOUBLE_EQ(evaluation.squaredHellingerFidelity, 1.);
  EXPECT_FALSE(evaluation.successProbability);
}

TEST(BlockEncoding, RoundTripsJSON) {
  const auto defaults = test::fromInstanceSpecification<BlockEncoding>(
      R"({"schema_version":1,"benchmark":"block-encoding","parameters":{}})");
  EXPECT_EQ(
      toInstanceSpecificationJSON(defaults),
      R"({"benchmark":"block-encoding","parameters":{"data_qubits":1},"schema_version":1})");

  constexpr auto instance =
      R"({"benchmark":"block-encoding","parameters":{"data_qubits":5},"schema_version":1})";
  const auto benchmark =
      test::fromInstanceSpecification<BlockEncoding>(instance);
  EXPECT_EQ(toInstanceSpecificationJSON(benchmark), instance);
  const auto manifest = toManifestJSON(benchmark);
  const auto restored = test::fromManifest<BlockEncoding>(manifest);
  EXPECT_EQ(toManifestJSON(restored), manifest);
  EXPECT_EQ(restored.options().dataQubits, 5U);
  EXPECT_TRUE(
      llvm::StringRef(manifest).contains(R"("model":"block_encoding")"));
  EXPECT_TRUE(
      llvm::StringRef(manifest).contains(R"("parameters":{"data_qubits":5})"));
}

TEST(BlockEncoding, DescribesJSONSchema) {
  const auto schema = llvm::cantFail(describeBenchmarkJSON("block-encoding"));
  EXPECT_TRUE(llvm::StringRef(schema).contains(
      R"("data_qubits":{"default":1,"maximum":9223372036854775807,"minimum":1,"type":"integer"})"));
}

TEST(BlockEncoding, RejectsInvalidJSONParameters) {
  test::expectInvalidParameters("block-encoding", R"({"data_qubits":0})",
                                "data qubits");
}

} // namespace mqt::bench
