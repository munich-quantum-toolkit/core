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
#include "bench/Shor.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QIR/Execution/JIT/Session.h"
#include "mqt/bench/Generate.h"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <cstddef>
#include <string>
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
  for (const auto& [outcome, count] : counts) {
    EXPECT_TRUE(outcome == "00000000" || outcome == "01000000" ||
                outcome == "10000000" || outcome == "11000000");
  }
}

template <class Benchmark>
void expectQIRSampling(const Benchmark& benchmark, mlir::QIRProgram qirProgram,
                       size_t shots) {
  const auto bitcode = std::move(qirProgram).intoBitcode();
  ASSERT_TRUE(mlir::succeeded(bitcode));
  ASSERT_FALSE(bitcode->empty());
  auto session = ::mqt::test::value(qir::JitSession::create(
      llvm::StringRef(reinterpret_cast<const char*>(bitcode->data()),
                      bitcode->size()),
      "benchmark-bitcode", qir::Execution::Sampling, 17));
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
  auto compiled = mlir::runDefaultPipeline(mlir::CompilerInput{qc->copy()},
                                           mlir::ProgramFormat::Jeff);
  MQT_ASSERT_SUCCESS(compiled);
  auto& jeff = std::get<mlir::JeffProgram>(*compiled);
  const auto bytes = jeff.toBytes();
  ASSERT_FALSE(bytes.empty());
  auto restored = mlir::JeffProgram::fromBytes(bytes);
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto counts =
      mlir::qco::sample(mlir::mqt::getEntryPoint(qco->module()), shots, 17);
  ASSERT_TRUE(mlir::succeeded(counts));
  expectReference(benchmark, *counts);

  compiled = mlir::runDefaultPipeline(mlir::CompilerInput{std::move(*qc)},
                                      mlir::ProgramFormat::QIRAdaptive);
  MQT_ASSERT_SUCCESS(compiled);
  expectQIRSampling(benchmark, std::get<mlir::QIRProgram>(std::move(*compiled)),
                    shots);
}

} // namespace mqt::bench::test
