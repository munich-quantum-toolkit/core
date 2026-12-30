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
#include "bench/VQE.hpp"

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

TEST(VQE, ValidatesTheConfiguredInstance) {
  constexpr auto maximum =
      static_cast<size_t>(std::numeric_limits<int64_t>::max());
  const auto widest = llvm::cantFail(VQE::create({.qubits = maximum / 2}));
  EXPECT_EQ(widest.output(), (Output{"result", maximum - 1}));
  test::expectError(VQE::create({.qubits = (maximum / 2) + 1}),
                    std::errc::invalid_argument);
  test::expectError(VQE::create({.qubits = maximum / 2, .depth = 2}),
                    std::errc::invalid_argument);
  static_cast<void>(llvm::cantFail(VQE::create(
      {.qubits = 2, .sweeps = maximum, .trainingShots = maximum / 3})));
  test::expectError(
      VQE::create({.qubits = 2, .trainingShots = (maximum / 3) + 1}),
      std::errc::invalid_argument);
}

TEST(VQE, ScoresOpenChainMeasurements) {
  const auto benchmark = llvm::cantFail(VQE::create({.qubits = 3}));
  EXPECT_EQ(benchmark.energy("000000"), -5);
  EXPECT_EQ(benchmark.energy("001000"), -3);
  EXPECT_EQ(benchmark.energy("000111"), 1);
  EXPECT_EQ(benchmark.energy("010111"), 5);
  const auto maximum = std::numeric_limits<size_t>::max();
  const auto evaluation =
      llvm::cantFail(benchmark.evaluate({{"000000", maximum}}));
  EXPECT_DOUBLE_EQ(evaluation.meanEnergy, -5.);
  const auto balanced = llvm::cantFail(benchmark.evaluate(
      {{"000000", maximum / 2}, {"010111", (maximum / 2) + 1}}));
  EXPECT_DOUBLE_EQ(balanced.meanEnergy, 5. / static_cast<double>(maximum));
  test::expectError(benchmark.evaluate({{"000", 1}}),
                    std::errc::invalid_argument);
  test::expectError(benchmark.evaluate({{"00000x", 1}}),
                    std::errc::invalid_argument);
  test::expectError(benchmark.evaluate({{"000000", maximum}, {"000001", 1}}),
                    std::errc::value_too_large);
}

TEST(VQE, RoundTripsJSON) {
  const auto parsed = test::fromInstanceSpecification<VQE>(
      R"({"schema_version":1,"benchmark":"vqe","parameters":{"qubits":3,"depth":2,"sweeps":4,"training_shots":5}})");
  EXPECT_EQ(parsed.options().qubits, 3);
  EXPECT_EQ(parsed.options().depth, 2);
  EXPECT_EQ(parsed.options().sweeps, 4);
  EXPECT_EQ(parsed.options().trainingShots, 5);
  EXPECT_EQ(
      toInstanceSpecificationJSON(parsed),
      R"({"benchmark":"vqe","parameters":{"depth":2,"qubits":3,"sweeps":4,"training_shots":5},"schema_version":1})");
  const auto manifest = toManifestJSON(parsed);
  EXPECT_EQ(toManifestJSON(test::fromManifest<VQE>(manifest)), manifest);
  EXPECT_NE(manifest.find(R"("kind":"verification")"), std::string::npos);
  constexpr auto specification =
      R"({"schema_version":1,"benchmark":"vqe","parameters":{"qubits":3}})";
  test::expectSchemaAndReference(specification, "qubits", "vqe_ising_chain");
  const auto defaults = test::fromInstanceSpecification<VQE>(specification);
  EXPECT_EQ(caseId(defaults),
            caseId(llvm::cantFail(VQE::create(
                {.qubits = 3, .depth = 1, .sweeps = 1, .trainingShots = 1}))));
}

TEST(VQE, RejectsInvalidJSONParameters) {
  test::expectInvalidParameters("vqe", R"({"qubits":0})", "qubits");
  test::expectInvalidParameters("vqe", R"({"qubits":2,"depth":0})", "depth");
  test::expectInvalidParameters("vqe", R"({"qubits":2,"sweeps":0})", "sweeps");
  test::expectInvalidParameters("vqe", R"({"qubits":2,"training_shots":0})",
                                "training shots");
}

TEST(VQE, EvaluatesCountsFromJSON) {
  const auto benchmark = llvm::cantFail(VQE::create({.qubits = 2}));
  const auto evaluation = llvm::cantFail(llvm::json::parse(llvm::cantFail(
      evaluateJSON(toManifestJSON(benchmark),
                   R"({"schema_version":1,"counts":{"0000":3,"0111":1}})"))));
  const auto& object = *evaluation.getAsObject();
  EXPECT_EQ(object.getString("case_id"), caseId(benchmark));
  EXPECT_EQ(object.getInteger("shots"), 4);
  EXPECT_EQ(*object.getObject("metrics"),
            (llvm::json::Object{{"mean_energy", -1.5}}));
}

} // namespace mqt::bench
