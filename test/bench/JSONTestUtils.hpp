/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "bench/Evaluation.hpp"
#include "bench/JSON.hpp"

#include "gtest/gtest.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"

#include <string>
#include <string_view>
#include <system_error>

namespace mqt::bench::test {

template <class Benchmark>
Benchmark fromInstanceSpecification(const std::string_view json) {
  return std::get<Benchmark>(
      llvm::cantFail(parseInstanceSpecificationJSON(json)).instance);
}

template <class Benchmark> Benchmark fromManifest(const std::string_view json) {
  return std::get<Benchmark>(llvm::cantFail(parseManifestJSON(json)).instance);
}

template <class T>
void expectError(llvm::Expected<T> result, const std::errc code) {
  ASSERT_FALSE(static_cast<bool>(result)) << "Expected invalid benchmark input";
  EXPECT_EQ(llvm::errorToErrorCode(result.takeError()),
            std::make_error_code(code));
}

template <class Benchmark>
void expectZeroBitReference(const Benchmark& benchmark) {
  EXPECT_EQ(benchmark.output(), (Output{"result", 1}));
  EXPECT_DOUBLE_EQ(benchmark.probability("0"), 1.);
  EXPECT_DOUBLE_EQ(benchmark.probability("1"), 0.);
  expectError(benchmark.evaluate({{"00", 1}}), std::errc::invalid_argument);
  expectError(benchmark.evaluate({{"x", 1}}), std::errc::invalid_argument);

  const auto exact = llvm::cantFail(benchmark.evaluate({{"0", 8}}));
  EXPECT_DOUBLE_EQ(exact.totalVariationDistance, 0.);
  EXPECT_DOUBLE_EQ(exact.squaredHellingerFidelity, 1.);
  EXPECT_EQ(exact.successProbability, 1.);

  const auto noisy = llvm::cantFail(benchmark.evaluate({{"0", 6}, {"1", 2}}));
  EXPECT_DOUBLE_EQ(noisy.totalVariationDistance, 0.25);
  EXPECT_DOUBLE_EQ(noisy.squaredHellingerFidelity, 0.75);
  EXPECT_EQ(noisy.successProbability, 0.75);
}

template <class Operation>
void expectInvalidJSON(const Operation& operation,
                       const std::string_view diagnostic) {
  auto result = operation();
  ASSERT_FALSE(static_cast<bool>(result)) << "Expected invalid JSON input";
  const auto error = llvm::toString(result.takeError());
  EXPECT_NE(error.find(diagnostic), std::string::npos) << error;
}

inline void
expectInvalidParameters(const std::string& benchmark,
                        const std::string& parameters,
                        const std::string_view diagnostic = "$/parameters") {
  SCOPED_TRACE(parameters);
  const auto specification = R"({"schema_version":1,"benchmark":")" +
                             benchmark + R"(","parameters":)" + parameters +
                             "}";
  expectInvalidJSON(
      [&] { return parseInstanceSpecificationJSON(specification); },
      diagnostic);
}

inline void expectSchemaAndReference(std::string_view specification,
                                     llvm::StringRef key,
                                     llvm::StringRef model) {
  const auto parsed =
      llvm::cantFail(parseInstanceSpecificationJSON(specification));
  const auto schema = llvm::cantFail(llvm::json::parse(
      llvm::cantFail(describeBenchmarkJSON(parsed.benchmarkId))));
  const auto* parameters =
      schema.getAsObject()->getObject("properties")->getObject("parameters");
  ASSERT_NE(parameters, nullptr);
  const auto* required = parameters->getArray("required");
  ASSERT_NE(required, nullptr);
  ASSERT_EQ(required->size(), 1U);
  EXPECT_EQ(required->front().getAsString(), key);
  EXPECT_NE(parameters->getObject("properties")->getObject(key), nullptr);

  const auto missing = R"({"schema_version":1,"benchmark":")" +
                       parsed.benchmarkId + R"(","parameters":{}})";
  expectInvalidJSON([&] { return parseInstanceSpecificationJSON(missing); },
                    "$/parameters." + key.str());

  const auto manifest = llvm::cantFail(llvm::json::parse(parsed.manifestJSON));
  const auto* reference = manifest.getAsObject()->getObject("reference");
  ASSERT_NE(reference, nullptr);
  EXPECT_EQ(reference->getString("model"), model);
}

} // namespace mqt::bench::test
