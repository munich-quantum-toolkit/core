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
#include "llvm/Support/JSON.h"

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
  test::expectError(VQEAnsatz::create({
                        .qubits = (maximum / 6) + 1,
                        .rotation = VQERotation::RZRYRZ,
                    }),
                    std::errc::invalid_argument);
  test::expectError(
      VQEAnsatz::create(
          {.qubits = 1, .depth = std::numeric_limits<size_t>::max()}),
      std::errc::invalid_argument);
}

TEST(VQEAnsatz, RoundTripsJSON) {
  const auto parsed = test::fromInstanceSpecification<VQEAnsatz>(
      R"({"schema_version":1,"benchmark":"vqe-ansatz","parameters":{"qubits":5,"depth":2,"rotation":"ry_rz","entanglement":"pairwise"}})");
  EXPECT_EQ(parsed.options().qubits, 5);
  EXPECT_EQ(parsed.options().depth, 2);
  EXPECT_EQ(parsed.options().rotation, VQERotation::RYRZ);
  EXPECT_EQ(parsed.options().entanglement, VQEEntanglement::Pairwise);
  EXPECT_EQ(parsed.numParameters(), 30);
  EXPECT_EQ(parsed.output(), (Output{"result", 5}));
  EXPECT_EQ(
      toInstanceSpecificationJSON(parsed),
      R"({"benchmark":"vqe-ansatz","parameters":{"depth":2,"entanglement":"pairwise","qubits":5,"rotation":"ry_rz"},"schema_version":1})");
  const auto manifest = toManifestJSON(parsed);
  EXPECT_EQ(toManifestJSON(test::fromManifest<VQEAnsatz>(manifest)), manifest);
  test::expectManifestBenchmark(manifest, "vqe-ansatz");
  EXPECT_NE(manifest.find(R"("reference":{"kind":"none"})"), std::string::npos);
  const auto omitted = test::fromInstanceSpecification<VQEAnsatz>(
      R"({"schema_version":1,"benchmark":"vqe-ansatz","parameters":{"qubits":5}})");
  EXPECT_EQ(omitted.options().depth, 1);
  EXPECT_EQ(
      caseId(omitted),
      caseId(llvm::cantFail(VQEAnsatz::create({.qubits = 5, .depth = 1}))));
  EXPECT_EQ(omitted.options().rotation, VQERotation::RY);
  EXPECT_EQ(omitted.options().entanglement, VQEEntanglement::Linear);
  for (const auto& options : {
           VQEAnsatzOptions{.qubits = 7},
           VQEAnsatzOptions{.qubits = 5, .depth = 2},
           VQEAnsatzOptions{.qubits = 5, .rotation = VQERotation::RX},
           VQEAnsatzOptions{.qubits = 5, .entanglement = VQEEntanglement::Full},
       }) {
    EXPECT_NE(caseId(omitted),
              caseId(llvm::cantFail(VQEAnsatz::create(options))));
  }
}

TEST(VQEAnsatz, DescribesJSONSchema) {
  const auto schema = llvm::cantFail(
      llvm::json::parse(llvm::cantFail(describeBenchmarkJSON("vqe-ansatz"))));
  const auto& parameters =
      *schema.getAsObject()->getObject("properties")->getObject("parameters");
  const auto& fields = *parameters.getObject("properties");
  constexpr auto maximum = VQEAnsatzOptions::MAX_PARAMETERS;
  EXPECT_EQ(*fields.getObject("qubits"),
            (llvm::json::Object{{"type", "integer"},
                                {"minimum", 1},
                                {"maximum", maximum / 2}}));
  EXPECT_EQ(*fields.getObject("depth"),
            (llvm::json::Object{{"type", "integer"},
                                {"minimum", 1},
                                {"maximum", maximum - 1},
                                {"default", 1}}));
  EXPECT_EQ(fields.getObject("rotation")->getString("default"), "ry");
  EXPECT_EQ(fields.getObject("entanglement")->getString("default"), "linear");
  EXPECT_EQ(*parameters.getArray("required"), llvm::json::Array{"qubits"});
}

TEST(VQEAnsatz, RejectsInvalidJSONParameters) {
  const auto reject = [](const std::string& parameters,
                         const char* diagnostic) {
    expectInvalidJSON(
        [&] {
          return parseInstanceSpecificationJSON(
              R"({"schema_version":1,"benchmark":"vqe-ansatz","parameters":)" +
              parameters + "}");
        },
        diagnostic);
  };
  reject("{}", "qubits");
  reject(R"({"qubits":0})", "qubits");
  reject(R"({"qubits":3,"depth":0})", "depth");
  reject(R"({"qubits":3,"depth":4611686018427387903})", "parameter count");
  reject(R"({"qubits":3,"rotation":"rz"})", "rotation");
  reject(R"({"qubits":3,"entanglement":"unknown"})", "entanglement");
  reject(R"({"qubits":3,"thetas":[1]})", "thetas");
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
