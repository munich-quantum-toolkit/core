/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/JSON.hpp"
#include "bench/MBQC.hpp"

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

TEST(MBQC, ValidatesQubitsAndChecksTheRotatedState) {
  const auto benchmark = llvm::cantFail(MBQC::create());
  EXPECT_EQ(benchmark.options().qubits, 5U);
  constexpr auto maxQubits =
      static_cast<size_t>(std::numeric_limits<int64_t>::max());
  EXPECT_EQ(
      llvm::cantFail(MBQC::create({.qubits = maxQubits})).options().qubits,
      maxQubits);
  for (const size_t qubits : {size_t{4}, maxQubits + 1}) {
    test::expectError(MBQC::create({.qubits = qubits}),
                      std::errc::invalid_argument);
  }
  test::expectZeroBitReference(benchmark);
}

TEST(MBQC, RoundTripsJSON) {
  const auto defaults = test::fromInstanceSpecification<MBQC>(
      R"({"schema_version":1,"benchmark":"mbqc","parameters":{}})");
  EXPECT_EQ(
      toInstanceSpecificationJSON(defaults),
      R"({"benchmark":"mbqc","parameters":{"qubits":5},"schema_version":1})");

  const auto benchmark = llvm::cantFail(MBQC::create({.qubits = 8}));
  const auto instance = toInstanceSpecificationJSON(benchmark);
  EXPECT_EQ(toInstanceSpecificationJSON(
                test::fromInstanceSpecification<MBQC>(instance)),
            instance);
  const auto manifest = toManifestJSON(benchmark);
  EXPECT_EQ(toManifestJSON(test::fromManifest<MBQC>(manifest)), manifest);
  EXPECT_NE(manifest.find("\"model\":\"mbqc\""), std::string::npos);
  EXPECT_NE(manifest.find(R"("parameters":{"qubits":8})"), std::string::npos);
}

TEST(MBQC, UsesSemanticCaseIds) {
  const auto defaults = llvm::cantFail(MBQC::create());
  EXPECT_EQ(caseId(defaults),
            caseId(llvm::cantFail(MBQC::create({.qubits = 5}))));
  EXPECT_NE(caseId(defaults),
            caseId(llvm::cantFail(MBQC::create({.qubits = 6}))));
  EXPECT_EQ(caseId(defaults),
            "sha256-"
            "2f9fdfceda294197861212ce76fd6e69989137817fef3da6c97ad279645fce20");
}

TEST(MBQC, DescribesJSONSchema) {
  const auto schema = llvm::cantFail(describeBenchmarkJSON("mbqc"));
  EXPECT_NE(schema.find(R"("default":5)"), std::string::npos);
  EXPECT_NE(schema.find(R"("minimum":5)"), std::string::npos);
  EXPECT_NE(schema.find("\"maximum\":" +
                        std::to_string(std::numeric_limits<int64_t>::max())),
            std::string::npos);
}

TEST(MBQC, RejectsInvalidJSONParameters) {
  expectInvalidJSON(
      [] {
        return parseInstanceSpecificationJSON(
            R"({"schema_version":1,"benchmark":"mbqc","parameters":{"qubits":4}})");
      },
      "qubits");
  expectInvalidJSON(
      [] {
        return parseInstanceSpecificationJSON(
            R"({"schema_version":1,"benchmark":"mbqc","parameters":{"extra":true}})");
      },
      "extra");
}

} // namespace mqt::bench
