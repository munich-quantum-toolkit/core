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
#include "bench/Shor.hpp"
#include "bench/VQE.hpp"
#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QIR/Execution/JIT/Session.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace mqt::bench::test {

template <class Benchmark>
void expectReference(const Benchmark& benchmark, const Counts& counts) {
  EXPECT_LT(llvm::cantFail(benchmark.evaluate(counts)).totalVariationDistance,
            0.08);
}

inline void expectReference(const Shor& benchmark, const Counts& counts) {
  const auto result = llvm::cantFail(benchmark.evaluate(counts));
  ASSERT_TRUE(result.factors);
  EXPECT_EQ(result.factors->first * result.factors->second,
            benchmark.options().number);
  // Base 2 has order 4 modulo 15: four equally likely phases, with no tails.
  double distance = 1.;
  size_t shots = 0;
  for (const auto& [outcome, count] : counts) {
    shots += count;
  }
  for (const auto& [outcome, count] : counts) {
    EXPECT_TRUE(outcome == "00000000" || outcome == "01000000" ||
                outcome == "10000000" || outcome == "11000000");
    distance -=
        std::min(0.25, static_cast<double>(count) / static_cast<double>(shots));
  }
  EXPECT_LT(distance, 0.4);
}

inline void expectReference(const VQE& benchmark, const Counts& counts) {
  // For one qubit, the rotations add. Enumerating two X shots per shift
  // gives this mean after three sweeps at depth two.
  const auto result = llvm::cantFail(benchmark.evaluate(counts));
  EXPECT_NEAR(result.meanEnergy, -0.9675407, 0.055);
}

template <class Benchmark>
void expectOpenQASMSampling(const Benchmark& benchmark, std::string_view source,
                            size_t shots, bool hasLoop = false) {
  auto restored = mlir::QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(restored);
  if (hasLoop) {
    EXPECT_GT(countOps<mlir::scf::ForOp>(restored->module()), 0);
  }
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto counts =
      mlir::qco::sample(mlir::mqt::getEntryPoint(qco->module()), shots, 17);
  ASSERT_TRUE(mlir::succeeded(counts));
  expectReference(benchmark, *counts);
}

template <class Benchmark>
void expectOpenQASMRoundTrip(const Benchmark& benchmark, size_t shots) {
  SCOPED_TRACE(toManifestJSON(benchmark));
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  const bool hasLoop = countOps<mlir::scf::ForOp>(qc->module()) != 0;
  for (const bool optimize : {false, true}) {
    SCOPED_TRACE(optimize);
    mlir::FailureOr<mlir::OpenQASMProgram> qasm = mlir::failure();
    if (optimize) {
      auto compiled = mlir::runDefaultPipeline(mlir::CompilerInput{qc->copy()},
                                               mlir::ProgramFormat::OpenQASM3);
      MQT_ASSERT_SUCCESS(compiled);
      qasm = std::get<mlir::OpenQASMProgram>(std::move(*compiled));
    } else {
      qasm = qc->copy().intoOpenQASM3();
    }
    ASSERT_TRUE(mlir::succeeded(qasm));
    ASSERT_NO_FATAL_FAILURE(
        expectOpenQASMSampling(benchmark, qasm->source, shots, hasLoop));
  }
}

template <class Benchmark>
void expectQIRSampling(const Benchmark& benchmark, mlir::QIRProgram qirProgram,
                       size_t shots) {
  const auto bitcode =
      std::move(qirProgram).intoLLVMIR(mlir::PayloadEncoding::Binary);
  ASSERT_TRUE(mlir::succeeded(bitcode));
  ASSERT_FALSE(bitcode->empty());
  auto session = ::mqt::test::value(qir::JitSession::create(
      *bitcode, "benchmark-bitcode", qir::Execution::Sampling, 17));
  Counts recordedCounts;
  ASSERT_EQ(::mqt::test::value(session->sampleCounts(shots, recordedCounts)),
            0);
  Counts qirCounts;
  size_t recordedShots = 0;
  for (const auto& [outcome, count] : recordedCounts) {
    // QIR records bit zero first; benchmark evaluators use big-endian strings.
    qirCounts.emplace(std::string(outcome.rbegin(), outcome.rend()), count);
    recordedShots += count;
  }
  ASSERT_EQ(recordedShots, shots);
  expectReference(benchmark, qirCounts);
}

template <class Benchmark>
void expectPortableExecution(const Benchmark& benchmark, size_t shots) {
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  const auto bytes = compileJeffBytes(qc->copy());
  ASSERT_FALSE(bytes.empty());
  auto restored = mlir::JeffProgram::fromBytes(bytes);
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto counts =
      mlir::qco::sample(mlir::mqt::getEntryPoint(qco->module()), shots, 17);
  ASSERT_TRUE(mlir::succeeded(counts));
  expectReference(benchmark, *counts);

  auto compiled = mlir::runDefaultPipeline(std::move(*qc),
                                           mlir::ProgramFormat::QIRAdaptive);
  MQT_ASSERT_SUCCESS(compiled);
  expectQIRSampling(benchmark, std::get<mlir::QIRProgram>(std::move(*compiled)),
                    shots);
}

template <class Benchmark>
void expectStaticTargetExecution(const Benchmark& benchmark) {
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  auto target = mlir::CompilerTarget::create(
      16, mlir::CompilerTarget::Connectivity::allToAll(),
      mlir::CompilerTarget::NativeOperations::unrestricted());
  MQT_ASSERT_SUCCESS(target);
  auto basePayload = mlir::PayloadSpecification::create(
      {.id = "qir", .version = "2.1", .profile = "base"});
  MQT_ASSERT_SUCCESS(basePayload);
  const mlir::TargetEnvironment baseTarget(*target, std::move(*basePayload));
  auto compiled =
      mlir::runDefaultPipeline(mlir::CompilerInput{qc->copy()}, baseTarget);
  MQT_ASSERT_SUCCESS(compiled);
  auto& qirProgram = std::get<mlir::QIRProgram>(*compiled);
  EXPECT_EQ(qirProgram.profile(), mlir::QIRProfile::Base);
  expectQIRSampling(benchmark, std::move(qirProgram), 2048);

  auto qasmPayload =
      mlir::PayloadSpecification::create({.id = "openqasm", .version = "3.1"});
  MQT_ASSERT_SUCCESS(qasmPayload);
  const mlir::TargetEnvironment qasmTarget(*target, std::move(*qasmPayload));
  compiled =
      mlir::runDefaultPipeline(mlir::CompilerInput{std::move(*qc)}, qasmTarget);
  MQT_ASSERT_SUCCESS(compiled);
  expectOpenQASMSampling(
      benchmark, std::get<mlir::OpenQASMProgram>(*compiled).source, 2048);
}

} // namespace mqt::bench::test
