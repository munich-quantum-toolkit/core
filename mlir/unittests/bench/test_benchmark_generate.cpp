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
#include "mqt/Dialect/QIR/Execution/JIT/Session.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using mqt::test::value;

namespace mqt::bench {

using namespace mlir;

TEST(GenerateProgramTest, TreeCosts) {
  const std::vector<CompilerTarget::Coupling> edges{{0, 1}};
  const auto hopping = value(Hopping::create(edges));
  const auto separate =
      value(Hopping::create(edges, hopping.seed(), HoppingMethod::Separate));
  EXPECT_EQ(hopping.angle(), separate.angle());
  EXPECT_EQ(hopping.initialLayout(), separate.initialLayout());
  EXPECT_EQ(hopping.generate().gateCounts().at("cx"), 2U);
  EXPECT_EQ(separate.generate().gateCounts().at("cx"), 4U);

  const auto cut = value(MaxCut::create(edges));
  for (const auto ref : {hopping.reference(), cut.reference()}) {
    EXPECT_EQ(ref.metric, CostMetric::NativeCX);
    EXPECT_EQ(ref.minimum, 2U);
  }
  EXPECT_EQ(hopping.generateReference().gateCounts().at("cx"), 2U);
  EXPECT_EQ(cut.generateReference().gateCounts().at("cx"), 2U);

  const auto ref = hopping.reference();
  EXPECT_FALSE(value(ref.evaluate(2)).fractionClosed);
  EXPECT_FALSE(value(ref.evaluate(3, 2)).fractionClosed);
  EXPECT_EQ(value(ref.evaluate(2, 4)).fractionClosed, 1.);
  EXPECT_EQ(value(ref.evaluate(3, 4)).fractionClosed, 0.5);
  EXPECT_EQ(value(ref.evaluate(5, 4)).fractionClosed, -0.5);
  auto invalid = ref.evaluate(2, 1);
  EXPECT_FALSE(invalid);
  llvm::consumeError(invalid.takeError());
}

TEST(GenerateProgramTest, RequiresTree) {
  auto empty = Hopping::create({});
  EXPECT_FALSE(empty);
  llvm::consumeError(empty.takeError());
  auto cycle = MaxCut::create({{0, 1}, {1, 2}, {2, 0}});
  EXPECT_FALSE(cycle);
  llvm::consumeError(cycle.takeError());
}

TEST(GenerateProgramTest, RoutingRespectsSiteIdsAndSeed) {
  using Target = CompilerTarget;
  using Gate = Target::OperationCapability;
  const auto target = value(Target::create(
      {
          value(Target::Site::create(7)),
          value(Target::Site::create(21)),
          value(Target::Site::create(3)),
          value(Target::Site::create(40)),
      },
      Target::Connectivity::fromCouplings({{7, 21}, {21, 3}, {3, 40}}),
      Target::NativeOperations::fromOperations({
          value(Gate::create("xx", 2, 1)),
          value(Gate::create("gpi", 1, 1)),
          value(Gate::create("gpi2", 1, 1)),
          value(Gate::create("measure", 1, 0,
                             {
                                 value(Target::SiteTuple::create({7})),
                                 value(Target::SiteTuple::create({21})),
                                 value(Target::SiteTuple::create({3})),
                             })),
      })));
  auto routing = value(generateRoutingBenchmark(target, 6, 42, 1));
  const auto replay = value(generateRoutingBenchmark(target, 6, 42, 1));
  EXPECT_EQ(routing.initialLayout, replay.initialLayout);
  EXPECT_EQ(routing.swaps, replay.swaps);
  EXPECT_EQ(routing.program.str(), replay.program.str());
  std::ranges::sort(routing.initialLayout);
  EXPECT_EQ(routing.initialLayout, (std::vector<int64_t>{3, 7, 21}));
  const auto counts = routing.program.gateCounts();
  EXPECT_EQ(counts.at("rxx"), 3U);
  EXPECT_EQ(counts.at("r"), 9U);
  EXPECT_TRUE(succeeded(std::move(routing.program).intoQCO()));
}

TEST(GenerateProgramTest, RoutingUsesVariadicControls) {
  using Target = CompilerTarget;
  using Gate = Target::OperationCapability;
  const auto target = value(Target::create(
      3, Target::Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 0}}),
      Target::NativeOperations::fromOperations({
          value(Gate::create("u", 1, 3)),
          value(Gate::create("x", Gate::Arity::variadic(1), 0)),
      })));
  ASSERT_TRUE(target.supports(Target::GateKind::CX));
  const auto routing = value(generateRoutingBenchmark(target, 1));
  EXPECT_EQ(routing.program.gateCounts().at("cx"), 1U);
  EXPECT_TRUE(routing.swaps.empty());
  auto impossible = generateRoutingBenchmark(target, 6, 42, 1);
  EXPECT_FALSE(impossible);
  llvm::consumeError(impossible.takeError());
}

TEST(GenerateProgramTest, RoutesWideFullyConnectedTarget) {
  using Target = CompilerTarget;
  // Enumerating every ordered pair at this width would take over 1 GiB.
  constexpr size_t width = 8192;
  const auto target = value(
      Target::create(width, Target::Connectivity::allToAll(),
                     Target::NativeOperations::fromOperations({
                         value(Target::OperationCapability::create("u", 1, 3)),
                         value(Target::OperationCapability::create("cx", 2, 0)),
                     })));
  const auto routing = value(generateRoutingBenchmark(target, 2));
  EXPECT_EQ(routing.initialLayout.size(), width);
  EXPECT_EQ(routing.program.gateCounts().at("cx"), width / 2);
}

TEST(GenerateProgramTest, RoutingRejectsUnsupportedGateSignaturesAndAngles) {
  using Target = CompilerTarget;
  const auto zz = value(Target::OperationCapability::create(
      "rzz", 2, 1, {}, std::nullopt, std::nullopt, {}, std::nullopt,
      {std::pair{0., 0.1}}));
  // A controlled U with three parameters needs the explicit cu3 capability.
  const auto cu = value(Target::OperationCapability::create("cu", 2, 3));
  const auto u = value(Target::OperationCapability::create("u", 1, 3));
  const auto target = value(
      Target::create(2, Target::Connectivity::allToAll(),
                     Target::NativeOperations::fromOperations({u, zz, cu})));
  auto result = generateRoutingBenchmark(target, 1);
  EXPECT_FALSE(result);
  llvm::consumeError(result.takeError());
}

TEST(GenerateProgramTest, ResolvesInstanceMetadata) {
  const auto benchmark = llvm::cantFail(GHZ::create({.qubits = 3}));
  auto generated = generate(
      R"({"schema_version":1,"benchmark":"ghz","parameters":{"qubits":3}})");
  ASSERT_TRUE(mlir::succeeded(generated));
  EXPECT_EQ(generated->benchmarkId, "ghz");
  EXPECT_EQ(generated->caseId, caseId(benchmark));
  EXPECT_EQ(generated->manifestJSON, toManifestJSON(benchmark));
  EXPECT_EQ(
      llvm::cantFail(ghzFromManifestJSON(generated->manifestJSON)).output(),
      benchmark.output());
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

template <class Benchmark>
static void expectReference(const Benchmark& benchmark, const Counts& counts) {
  EXPECT_LT(llvm::cantFail(benchmark.evaluate(counts)).totalVariationDistance,
            0.08);
}

static void expectReference(const Shor& benchmark, const Counts& counts) {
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
static void expectQIRSampling(const Benchmark& benchmark, QIRProgram qirProgram,
                              size_t shots) {
  const auto bitcode = std::move(qirProgram).intoBitcode();
  ASSERT_TRUE(mlir::succeeded(bitcode));
  ASSERT_FALSE(bitcode->empty());
  auto session = value(qir::JitSession::create(
      llvm::StringRef(reinterpret_cast<const char*>(bitcode->data()),
                      bitcode->size()),
      "benchmark-bitcode", qir::Execution::Sampling, 17));
  Counts recordedCounts;
  ASSERT_EQ(value(session->sampleCounts(shots, recordedCounts)), 0);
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
static void expectPortableExecution(const Benchmark& benchmark, size_t shots) {
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  auto compiled =
      runDefaultPipeline(CompilerInput{qc->copy()}, ProgramFormat::Jeff);
  MQT_ASSERT_SUCCESS(compiled);
  auto& jeff = std::get<JeffProgram>(*compiled);
  const auto bytes = jeff.toBytes();
  ASSERT_FALSE(bytes.empty());
  auto restored = JeffProgram::fromBytes(bytes);
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(qco->module()), shots, 17);
  ASSERT_TRUE(succeeded(counts));
  expectReference(benchmark, *counts);

  compiled = runDefaultPipeline(CompilerInput{std::move(*qc)},
                                ProgramFormat::QIRAdaptive);
  MQT_ASSERT_SUCCESS(compiled);
  expectQIRSampling(benchmark, std::get<QIRProgram>(std::move(*compiled)),
                    shots);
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
    auto restored = QCProgram::fromOpenQASMString(qasm->source());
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
      std::get<OpenQASMProgram>(*compiled).source());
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
  auto restored = QCProgram::fromOpenQASMString(qasm->source());
  MQT_ASSERT_SUCCESS(restored);
  auto qco = std::move(*restored).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  auto counts = qco::sample(mlir::mqt::getEntryPoint(qco->module()), 2048, 17);
  ASSERT_TRUE(succeeded(counts));
  expectReference(benchmark, *counts);
}

} // namespace mqt::bench
