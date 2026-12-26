/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/GHZ.hpp"
#include "bench/JSON.hpp"
#include "bench/ModularMultiplier.hpp"
#include "bench/QAE.hpp"
#include "bench/QFTAdder.hpp"
#include "bench/QPE.hpp"
#include "bench/Shor.hpp"
#include "bench/WState.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "PortableExecution.h"
#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <variant>

namespace mqt::bench {

using namespace mlir;
using test::expectPortableExecution;
using test::expectQIRSampling;
using test::expectReference;

TEST(GenerateProgramTest, ResolvesInstanceMetadata) {
  const auto benchmark = llvm::cantFail(GHZ::create({.qubits = 3}));
  auto generated = generate(
      R"({"schema_version":1,"benchmark":"ghz","parameters":{"qubits":3}})");
  ASSERT_TRUE(mlir::succeeded(generated));
  EXPECT_EQ(generated->benchmarkId, "ghz");
  EXPECT_EQ(generated->caseId, caseId(benchmark));
  EXPECT_EQ(generated->manifestJSON, toManifestJSON(benchmark));
  EXPECT_EQ(llvm::cantFail(parseManifestJSON(generated->manifestJSON)).caseId,
            caseId(benchmark));
}

TEST(GenerateProgramTest, RejectsInvalidInstanceSpecifications) {
  for (
      const auto* specification : {
          R"({"schema_version":1,"benchmark":"ghz","parameters":{"qubits":0}})",
          R"({"schema_version":1,"benchmark":"unknown","parameters":{}})",
      }) {
    EXPECT_TRUE(mlir::failed(generate(specification)));
  }
}

TEST(GenerateProgramTest, ExecutesRuntimePhasesThroughJeffAndAdaptiveQIR) {
  for (auto method : {QPEMethod::Standard, QPEMethod::Iterative}) {
    for (auto phase : {
             llvm::cantFail(Phase::create(1, 3)),
             llvm::cantFail(Phase::create(
                 uint64_t{1} << 63U, std::numeric_limits<uint64_t>::max())),
         }) {
      SCOPED_TRACE(static_cast<int>(method));
      SCOPED_TRACE(phase.numerator());
      expectPortableExecution(
          llvm::cantFail(
              QPE::create({.precision = 3, .phase = phase, .method = method})),
          2048);
    }
  }
  expectPortableExecution(
      llvm::cantFail(QAE::create({
          .problem = {.goodStates = {"001", "100", "110"}, .amplitude = 0.25},
          .method = QAECanonical{.precision = 3},
      })),
      2048);
  expectPortableExecution(llvm::cantFail(QFTAdder::create({
                              .addend = "101",
                              .accumulator = "011",
                              .method = QFTAdderMethod::Constant,
                              .overflow = QFTAdderOverflow::Carry,
                          })),
                          2048);
  expectPortableExecution(llvm::cantFail(ModularMultiplier::create({
                              .multiplier = "011",
                              .modulus = "101",
                              .multiplicand = "+++",
                              .control = '+',
                          })),
                          2048);
  expectPortableExecution(llvm::cantFail(Shor::create({.number = 15})), 64);
}

TEST(GenerateProgramTest, RunsMeasurementBasedGHZThroughJeffAndAdaptiveQIR) {
  // Width one needs no feedback. Four has an unpaired end qubit, and five
  // needs the XOR of two parity measurements for its last correction.
  for (const auto [width, basis] :
       {std::pair{1U, GHZBasis::X}, {4U, GHZBasis::X}, {5U, GHZBasis::Z}}) {
    SCOPED_TRACE(width);
    expectPortableExecution(llvm::cantFail(GHZ::create({
                                .qubits = width,
                                .topology = GHZTopology::MeasurementBased,
                                .basis = basis,
                            })),
                            2048);
  }
}

template <class Benchmark>
static void expectOpenQASMRoundTrip(const Benchmark& benchmark, size_t shots) {
  SCOPED_TRACE(toManifestJSON(benchmark));
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  const bool hasLoop = test::countOps<scf::ForOp>(qc->module()) != 0;
  for (const bool optimize : {false, true}) {
    SCOPED_TRACE(optimize);
    FailureOr<OpenQASMProgram> qasm = failure();
    if (optimize) {
      auto compiled = runDefaultPipeline(CompilerInput{qc->copy()},
                                         ProgramFormat::OpenQASM3);
      MQT_ASSERT_SUCCESS(compiled);
      qasm = std::get<OpenQASMProgram>(std::move(*compiled));
    } else {
      qasm = qc->copy().intoOpenQASM3();
    }
    ASSERT_TRUE(mlir::succeeded(qasm));
    auto restored = QCProgram::fromOpenQASMString(qasm->source);
    MQT_ASSERT_SUCCESS(restored);
    if (hasLoop) {
      EXPECT_GT(test::countOps<scf::ForOp>(restored->module()), 0);
    }
    auto qco = std::move(*restored).intoQCO();
    ASSERT_TRUE(mlir::succeeded(qco));
    auto counts =
        qco::sample(mlir::mqt::getEntryPoint(qco->module()), shots, 17);
    ASSERT_TRUE(succeeded(counts));
    expectReference(benchmark, *counts);
  }
}

TEST(GenerateProgramTest,
     RoundTripsStructuredOpenQASMThroughBothCompilerPaths) {
  expectOpenQASMRoundTrip(
      llvm::cantFail(QPE::create({
          .precision = 8,
          .phase = llvm::cantFail(Phase::create(
              uint64_t{1} << 63U, std::numeric_limits<uint64_t>::max())),
      })),
      2048);
  expectOpenQASMRoundTrip(llvm::cantFail(QPE::create({
                              .precision = 8,
                              .phase = llvm::cantFail(Phase::create(3, 8)),
                              .method = QPEMethod::Iterative,
                          })),
                          2048);
  expectOpenQASMRoundTrip(llvm::cantFail(QFTAdder::create({
                              .addend = "101",
                              .accumulator = "011",
                              .method = QFTAdderMethod::Register,
                          })),
                          2048);
  expectOpenQASMRoundTrip(llvm::cantFail(Shor::create({.number = 15})), 64);
}

template <class Benchmark>
static void expectStaticTargetExecution(const Benchmark& benchmark) {
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  auto target =
      CompilerTarget::create(16, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted());
  MQT_ASSERT_SUCCESS(target);
  auto basePayload = PayloadSpecification::create(
      {.id = "qir", .version = "2.1", .profile = "base"});
  MQT_ASSERT_SUCCESS(basePayload);
  const TargetEnvironment baseTarget(*target, std::move(*basePayload));
  auto compiled = runDefaultPipeline(CompilerInput{qc->copy()}, baseTarget);
  MQT_ASSERT_SUCCESS(compiled);
  auto& qirProgram = std::get<QIRProgram>(*compiled);
  EXPECT_EQ(qirProgram.profile(), QIRProfile::Base);
  expectQIRSampling(benchmark, std::move(qirProgram), 2048);

  auto qasmPayload =
      PayloadSpecification::create({.id = "openqasm", .version = "3.1"});
  MQT_ASSERT_SUCCESS(qasmPayload);
  const TargetEnvironment qasmTarget(*target, std::move(*qasmPayload));
  compiled = runDefaultPipeline(CompilerInput{std::move(*qc)}, qasmTarget);
  MQT_ASSERT_SUCCESS(compiled);
  auto restored = QCProgram::fromOpenQASMString(
      std::get<OpenQASMProgram>(*compiled).source);
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto sampled = qco::sample(mlir::mqt::getEntryPoint(qco->module()), 2048, 17);
  ASSERT_TRUE(succeeded(sampled));
  expectReference(benchmark, *sampled);
}

TEST(GenerateProgramTest, CompilesRuntimePhasesForStaticTargets) {
  expectStaticTargetExecution(llvm::cantFail(QPE::create(
      {.precision = 3, .phase = llvm::cantFail(Phase::create(1, 3))})));
  expectStaticTargetExecution(llvm::cantFail(QFTAdder::create({
      .addend = "101",
      .accumulator = "011",
      .method = QFTAdderMethod::Constant,
      .overflow = QFTAdderOverflow::Carry,
  })));
  expectStaticTargetExecution(llvm::cantFail(ModularMultiplier::create({
      .multiplier = "011",
      .modulus = "101",
      .multiplicand = "+++",
      .control = '+',
  })));
}

TEST(GenerateProgramTest, RoundTripsWStateThroughOpenQASM) {
  const auto benchmark = llvm::cantFail(WState::create({.qubits = 3}));
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  auto qasm = std::move(*qc).intoOpenQASM3();
  ASSERT_TRUE(mlir::succeeded(qasm));
  auto restored = QCProgram::fromOpenQASMString(qasm->source);
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(qco->module()), 2048, 17);
  ASSERT_TRUE(succeeded(counts));
  expectReference(benchmark, *counts);
}

} // namespace mqt::bench
