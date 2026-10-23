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
#include "bench/VQEAnsatz.hpp"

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

TEST(VQEAnsatz, ValidatesTheConfiguredInstance) {
  test::expectError(VQEAnsatz::create({.qubits = 0}),
                    std::errc::invalid_argument);
  test::expectError(VQEAnsatz::create({.qubits = 3, .depth = 0}),
                    std::errc::invalid_argument);
}

TEST(VQEAnsatz, ValidatesParameterDimensionsWithoutOverflow) {
  constexpr auto maximum =
      static_cast<size_t>(std::numeric_limits<int64_t>::max());
  for (const size_t width : {size_t{1}, size_t{3}, maximum / 2}) {
    const auto layers = maximum / width;
    const auto benchmark = llvm::cantFail(
        VQEAnsatz::create({.qubits = width, .depth = layers - 1}));
    EXPECT_EQ(benchmark.numParameters(), width * layers);
    test::expectError(VQEAnsatz::create({.qubits = width, .depth = layers}),
                      std::errc::invalid_argument);
  }
  test::expectError(
      VQEAnsatz::create(
          {.qubits = 1, .depth = std::numeric_limits<size_t>::max()}),
      std::errc::invalid_argument);
}

TEST(VQEAnsatz, RoundTripsJSON) {
  const auto parsed = test::fromInstanceSpecification<VQEAnsatz>(
      R"({"schema_version":1,"benchmark":"vqe-ansatz","parameters":{"qubits":5,"depth":2}})");
  EXPECT_EQ(parsed.options().qubits, 5);
  EXPECT_EQ(parsed.options().depth, 2);
  EXPECT_EQ(parsed.numParameters(), 15);
  EXPECT_EQ(parsed.output(), (Output{"result", 5}));
  EXPECT_EQ(
      toInstanceSpecificationJSON(parsed),
      R"({"benchmark":"vqe-ansatz","parameters":{"depth":2,"qubits":5},"schema_version":1})");
  const auto manifest = toManifestJSON(parsed);
  EXPECT_EQ(toManifestJSON(test::fromManifest<VQEAnsatz>(manifest)), manifest);
  test::expectManifestBenchmark(manifest, "vqe-ansatz");
  EXPECT_NE(manifest.find(R"("reference":{"kind":"none"})"), std::string::npos);
  EXPECT_NE(caseId(parsed),
            caseId(llvm::cantFail(VQEAnsatz::create({.qubits = 5}))));
  auto changed = parsed.options();
  changed.qubits = 7;
  EXPECT_NE(caseId(parsed), caseId(llvm::cantFail(VQEAnsatz::create(changed))));
}

TEST(VQEAnsatz, ResolvesDefaultDepth) {
  const auto parsed = test::fromInstanceSpecification<VQEAnsatz>(
      R"({"schema_version":1,"benchmark":"vqe-ansatz","parameters":{"qubits":3}})");
  const auto defaults = llvm::cantFail(VQEAnsatz::create({.qubits = 3}));
  EXPECT_EQ(toInstanceSpecificationJSON(parsed),
            toInstanceSpecificationJSON(defaults));
  EXPECT_EQ(caseId(parsed), caseId(defaults));
}

TEST(VQEAnsatz, DescribesJSONSchema) {
  const auto schema = llvm::cantFail(describeBenchmarkJSON("vqe-ansatz"));
  EXPECT_NE(schema.find(R"("qubits":{"maximum":)" +
                        std::to_string(VQEAnsatzOptions::MAX_PARAMETERS / 2) +
                        R"(,"minimum":1,"type":"integer"})"),
            std::string::npos);
  EXPECT_NE(schema.find(R"("depth":{"default":1,"maximum":)" +
                        std::to_string(VQEAnsatzOptions::MAX_PARAMETERS - 1) +
                        R"(,"minimum":1,"type":"integer"})"),
            std::string::npos);
  EXPECT_NE(schema.find(R"("required":["qubits"])"), std::string::npos);
}

TEST(VQEAnsatz, RejectsInvalidJSONParameters) {
  for (const auto* parameters : {
           R"({})",
           R"({"qubits":0})",
           R"({"qubits":3,"depth":0})",
           R"({"qubits":3,"depth":4611686018427387903})",
       }) {
    const auto specification =
        std::string(
            R"({"schema_version":1,"benchmark":"vqe-ansatz","parameters":)") +
        parameters + "}";
    test::expectInvalidJSON(
        [&] { return parseInstanceSpecificationJSON(specification); }, "");
  }
  expectInvalidJSON(
      [] {
        return parseInstanceSpecificationJSON(
            R"({"schema_version":1,"benchmark":"vqe-ansatz","parameters":{"qubits":3,"thetas":[1]}})");
      },
      "thetas");
}

TEST(VQEAnsatz, DoesNotDefineAnEvaluation) {
  expectInvalidJSON(
      [] {
        return evaluateJSON(
            toManifestJSON(llvm::cantFail(VQEAnsatz::create({.qubits = 1}))),
            R"({"schema_version":1,"counts":{"0":1}})");
      },
      "does not define a built-in evaluation");
}

} // namespace mqt::bench
