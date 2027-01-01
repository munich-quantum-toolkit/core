/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/QDMIAdapter.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QIR/Utils/QIRNames.h"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/LogicalResult.h"

#include <clocale>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace mlir;

static TargetEnvironment
makeIQMEnvironment(std::optional<double> period = std::nullopt) {
  using Capability = CompilerTarget::OperationCapability;
  using Site = CompilerTarget::Site;
  const auto site = llvm::cantFail(CompilerTarget::SiteTuple::create({5}));
  const SmallVector capabilities{
      llvm::cantFail(Capability::create("r", 1, 2)),
      llvm::cantFail(Capability::create("cz", 2, 0)),
      llvm::cantFail(Capability::create("measure", 1, 0)),
      llvm::cantFail(Capability::create("reset", 1, 0, {site})),
      llvm::cantFail(Capability::create("delay", 1, 1, {site})),
  };
  auto target = llvm::cantFail(CompilerTarget::create(
      {
          llvm::cantFail(Site::create(5, "readout-b")),
          llvm::cantFail(Site::create(17, "readout-a")),
          llvm::cantFail(Site::create(42, "spare")),
      },
      CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations(capabilities),
      std::nullopt, "sparse-iqm", period));
  auto payload = llvm::cantFail(
      PayloadSpecification::create({.id = "iqm-json"}, {}, true));
  return {target, std::move(payload)};
}

TEST(IQMJSONPipelineTest, CompilesInputFormatsForAnExplicitTarget) {
  constexpr llvm::StringLiteral source = R"qasm(
    OPENQASM 3.0;
    qubit[2] q;
    bit[2] result;
    r(1.25, -0.75) q[1];
    cz q[1], q[0];
    result[1] = measure q[1];
    result[0] = measure q[0];
  )qasm";
  auto qc = QCProgram::fromOpenQASMString(source.str());
  MQT_ASSERT_SUCCESS(qc);
  EXPECT_TRUE(llvm::errorToBool(
      (runDefaultPipeline(CompilerInput(qc->copy()), ProgramFormat::IQMJSON))
          .takeError()));
  auto qco = qc->copy().intoQCO();
  ASSERT_TRUE(succeeded(qco));
  auto jeff = qco->copy().intoJeff();
  ASSERT_TRUE(succeeded(jeff));
  SmallVector<CompilerInput> inputs;
  inputs.emplace_back(std::move(*qc));
  inputs.emplace_back(std::move(*qco));
  inputs.emplace_back(std::move(*jeff));
  for (auto& input : inputs) {
    SCOPED_TRACE(input.index());
    auto output = runDefaultPipeline(std::move(input), makeIQMEnvironment());
    MQT_ASSERT_SUCCESS(output);
    ASSERT_TRUE(std::holds_alternative<IQMJSONProgram>(*output));
    const auto& exported = std::get<IQMJSONProgram>(*output);
    const auto circuit = llvm::cantFail(llvm::json::parse(exported.source));
    const auto& instructions = *circuit.getAsObject()->getArray("instructions");
    EXPECT_EQ(instructions.front().getAsObject()->getString("name"), "prx");
    EXPECT_EQ(instructions.back().getAsObject()->getArray("locus")->size(), 1U);
    EXPECT_EQ(instructions.front().getAsObject()->getArray("locus")->front(),
              instructions.back().getAsObject()->getArray("locus")->front());
  }
}

TEST(IQMJSONPipelineTest, DiscardsPhaseForTheRequestedIQMOutput) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      {llvm::cantFail(CompilerTarget::Site::create(0, "q0"))},
      CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("r", 1, 2)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::OpenQASM3)));
  auto output = runDefaultPipeline(llvm::cantFail(QCProgram::fromOpenQASMString(
                                       "OPENQASM 3; qubit q; bit b; "
                                       "gphase(0.25); r(0.2, 0.1) q; "
                                       "b = measure q;")),
                                   ProgramFormat::IQMJSON, environment);
  MQT_ASSERT_SUCCESS(output);
  const auto circuit = llvm::cantFail(
      llvm::json::parse(std::get<IQMJSONProgram>(*output).source));
  const auto& instructions = *circuit.getAsObject()->getArray("instructions");
  ASSERT_EQ(instructions.size(), 2U);
  EXPECT_EQ(instructions.front().getAsObject()->getString("name"), "prx");
  EXPECT_EQ(instructions.back().getAsObject()->getString("name"), "measure");
}

TEST(IQMJSONPipelineTest, PreservesReversedStoresToDistinctOutputRegisters) {
  auto context = createCompilerContext();
  qc::QCProgramBuilder builder(context.get());
  auto q0 = builder.allocQubit();
  auto q1 = builder.allocQubit();
  auto r0 = builder.allocClassicalBitRegister(1);
  auto r1 = builder.allocClassicalBitRegister(1);
  builder.x(q0);
  auto a = builder.measure(q0);
  auto b = builder.measure(q1);
  builder.storeClassicalBit(b, r1, 0);
  builder.storeClassicalBit(a, r0, 0);
  auto program = QCProgram::fromModule(context, builder.finalize({r0, r1}));
  ASSERT_TRUE(succeeded(program));
  auto output = runDefaultPipeline(CompilerInput(std::move(*program)),
                                   makeIQMEnvironment());
  MQT_ASSERT_SUCCESS(output);
  const auto circuit = llvm::cantFail(
      llvm::json::parse(std::get<IQMJSONProgram>(*output).source));
  const auto& instructions = *circuit.getAsObject()->getArray("instructions");
  ASSERT_GE(instructions.size(), 3U);
  const auto& firstOutput = instructions[instructions.size() - 2];
  EXPECT_EQ(firstOutput.getAsObject()->getString("name"), "measure");
  EXPECT_EQ(instructions.back().getAsObject()->getString("name"), "measure");
  EXPECT_EQ(instructions.front().getAsObject()->getString("name"), "prx");
  EXPECT_EQ(*instructions.front().getAsObject()->getArray("locus"),
            *firstOutput.getAsObject()->getArray("locus"));
  EXPECT_NE(*firstOutput.getAsObject()->getArray("locus"),
            *instructions.back().getAsObject()->getArray("locus"));
}

TEST(IQMJSONPipelineTest, UnrollsLoopsAndSynthesizesIQMBasis) {
  auto output =
      runDefaultPipeline(llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    include "stdgates.inc";
    qubit[2] q;
    bit[2] result;
    for int i in [0:1] { h q[i]; }
    cx q[0], q[1];
    result = measure q;
  )qasm")),
                         makeIQMEnvironment());
  MQT_ASSERT_SUCCESS(output);
  const auto circuit = llvm::cantFail(
      llvm::json::parse(std::get<IQMJSONProgram>(*output).source));
  const auto& instructions = *circuit.getAsObject()->getArray("instructions");
  size_t rotations = 0;
  size_t entanglers = 0;
  for (const auto& instruction : instructions) {
    const auto name = instruction.getAsObject()->getString("name")->str();
    EXPECT_TRUE(name == "prx" || name == "cz" || name == "measure") << name;
    rotations += static_cast<size_t>(name == "prx");
    entanglers += static_cast<size_t>(name == "cz");
  }
  EXPECT_GT(rotations, 0U);
  EXPECT_GT(entanglers, 0U);
  EXPECT_EQ(instructions.back().getAsObject()->getString("name"), "measure");
  EXPECT_EQ(instructions.back().getAsObject()->getArray("locus")->size(), 1U);
}

TEST(IQMJSONPipelineTest, RejectsOutputsThatRequireAResultLayout) {
  for (const auto* source : {
           "qubit q; bit[2] result = 0; result[0] = measure q;",
           "qubit q; bit untouched = 0; bit result; result = measure q;",
           R"(qubit[2] q; bit result;
              result = measure q[0]; result = measure q[1];)",
           "qubit q; bit result; result = measure q; result = 0;",
           "qubit q; bit result; int value = 1; result = measure q;",
       }) {
    SCOPED_TRACE(source);
    auto input =
        QCProgram::fromOpenQASMString(std::string("OPENQASM 3.0; ") + source);
    MQT_ASSERT_SUCCESS(input);
    EXPECT_TRUE(llvm::errorToBool(
        (runDefaultPipeline(CompilerInput(input->copy()), makeIQMEnvironment()))
            .takeError()));
  }
}

TEST(IQMJSONPipelineTest, DelaysIndependentReadoutUntilRoutedGatesFinish) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      {
          llvm::cantFail(CompilerTarget::Site::create(10, "QB7")),
          llvm::cantFail(CompilerTarget::Site::create(30, "QB2")),
          llvm::cantFail(CompilerTarget::Site::create(90, "QB11")),
      },
      CompilerTarget::Connectivity::fromCouplings({{10, 30}, {30, 90}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("r", 1, 2)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
      })));
  const TargetEnvironment environment(
      target, makeIQMEnvironment().payloadSpecification());
  auto output =
      runDefaultPipeline(llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    include "stdgates.inc";
    qubit[3] q;
    bit[2] a;
    bit a_0;
    x q[0];
    cx q[0], q[2];
    a[1] = measure q[0];
    a_0 = measure q[1];
    a[0] = measure q[2];
  )qasm")),
                         environment);
  MQT_ASSERT_SUCCESS(output);
  const auto circuit = llvm::cantFail(
      llvm::json::parse(std::get<IQMJSONProgram>(*output).source));
  const auto& instructions = *circuit.getAsObject()->getArray("instructions");
  ASSERT_GT(instructions.size(), 3U);
  EXPECT_EQ(instructions[instructions.size() - 3]
                .getAsObject()
                ->getObject("args")
                ->getString("key"),
            "a_2_0_0");
  EXPECT_EQ(instructions[instructions.size() - 2]
                .getAsObject()
                ->getObject("args")
                ->getString("key"),
            "a_2_0_1");
  EXPECT_EQ(
      instructions.back().getAsObject()->getObject("args")->getString("key"),
      "a_0_1_1_0");
  for (size_t index = 0; index + 3 < instructions.size(); ++index) {
    EXPECT_NE(instructions[index].getAsObject()->getString("name"), "measure");
  }
}

TEST(IQMJSONPipelineTest,
     NativeExportPreparesClassicalControlAndPreservesBarrierLoci) {
  auto qc = QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    output bit[2] result;
    int scratch = 1;
    if (scratch == 1) { r(0.25, 0.5) $5; }
    barrier $5, $17;
    r(0.75, 1.0) $17;
    barrier $17;
    result[0] = measure $5;
    result[1] = measure $17;
  )qasm");
  MQT_ASSERT_SUCCESS(qc);
  const auto environment = makeIQMEnvironment();
  auto output = std::move(*qc).intoIQMJSON(environment.target());
  ASSERT_TRUE(succeeded(output));
  const auto circuit = llvm::cantFail(llvm::json::parse(output->source));
  EXPECT_EQ(*circuit.getAsObject()->get("instructions"),
            llvm::cantFail(llvm::json::parse(R"json([
    {"name":"prx","locus":["readout-b"],"args":{"angle":0.25,"phase":0.5}},
    {"name":"barrier","locus":["readout-b","readout-a"],"args":{}},
    {"name":"prx","locus":["readout-a"],"args":{"angle":0.75,"phase":1.0}},
    {"name":"barrier","locus":["readout-a"],"args":{}},
    {"name":"measure","locus":["readout-b"],"args":{"key":"result_2_0_0"}},
    {"name":"measure","locus":["readout-a"],"args":{"key":"result_2_0_1"}}
  ])json")));
}

TEST(IQMJSONPipelineTest, CompiledPayloadRetainsBarrierBetweenPlacedRotations) {
  constexpr auto source = R"qasm(
    OPENQASM 3.0;
    qubit[2] q;
    bit[2] result;
    r(0.25, 0.5) q[0];
    barrier q;
    r(0.75, 1.0) q[1];
    result = measure q;
  )qasm";
  auto qc = llvm::cantFail(QCProgram::fromOpenQASMString(source));
  auto output = CompiledProgram::compile(qc.copy(), makeIQMEnvironment());
  MQT_ASSERT_SUCCESS(output);
  const auto circuit = llvm::cantFail(llvm::json::parse(output->payload()));
  const auto& instructions = *circuit.getAsObject()->getArray("instructions");
  ASSERT_EQ(instructions.size(), 5U);
  EXPECT_EQ(instructions[0].getAsObject()->getString("name"), "prx");
  EXPECT_EQ(instructions[1].getAsObject()->getString("name"), "barrier");
  EXPECT_EQ(instructions[2].getAsObject()->getString("name"), "prx");
  const auto& locus = *instructions[1].getAsObject()->getArray("locus");
  ASSERT_EQ(locus.size(), 2U);
  EXPECT_TRUE(llvm::is_contained(
      locus, instructions[0].getAsObject()->getArray("locus")->front()));
  EXPECT_TRUE(llvm::is_contained(
      locus, instructions[2].getAsObject()->getArray("locus")->front()));
  EXPECT_NE(instructions[0].getAsObject()->getArray("locus")->front(),
            instructions[2].getAsObject()->getArray("locus")->front());

  // Ordinary QIR export retains its existing barrier-free contract.
  auto qirProgram = std::move(qc).intoQIR(QIRProfile::Base);
  ASSERT_TRUE(succeeded(qirProgram));
  auto llvmIR = std::move(*qirProgram).intoLLVMIR(PayloadEncoding::Text);
  ASSERT_TRUE(succeeded(llvmIR));
  EXPECT_FALSE(StringRef(*llvmIR).contains(mlir::qir::QIR_BARRIER));
}

TEST(IQMJSONPipelineTest, RequiresDistinctSiteNames) {
  using Site = CompilerTarget::Site;
  for (auto second : {
           llvm::cantFail(Site::create(17)),
           llvm::cantFail(Site::create(17, "QB1")),
       }) {
    const auto target = llvm::cantFail(CompilerTarget::create(
        {llvm::cantFail(Site::create(5, "QB1")), std::move(second)},
        CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(
                CompilerTarget::OperationCapability::create("measure", 1, 0)),
        })));
    auto qc = llvm::cantFail(
        QCProgram::fromOpenQASMString("OPENQASM 3; bit b; b = measure $17;"));
    EXPECT_TRUE(failed(std::move(qc).intoIQMJSON(target)));
  }
}

TEST(IQMJSONPipelineTest, FormatsParametersIndependentlyOfNumericLocale) {
  auto qc = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; bit b; r(0.25, 0.1) $5; b = measure $5;"));
  const auto original = std::string(std::setlocale(LC_NUMERIC, nullptr));
  const auto restore =
      llvm::scope_exit([&] { std::setlocale(LC_NUMERIC, original.c_str()); });
  if (std::setlocale(LC_NUMERIC, "de_DE.UTF-8") == nullptr &&
      std::setlocale(LC_NUMERIC, "de_DE.utf8") == nullptr) {
    GTEST_SKIP() << "A comma-decimal numeric locale is unavailable";
  }
  auto exported = std::move(qc).intoIQMJSON(makeIQMEnvironment().target());
  ASSERT_TRUE(succeeded(exported));
  std::setlocale(LC_NUMERIC, "C");
  const auto circuit = llvm::cantFail(llvm::json::parse(exported->source));
  const auto& ops = *circuit.getAsObject()->getArray("instructions");
  const auto* args = ops.front().getAsObject()->getObject("args");
  EXPECT_EQ(args->getNumber("angle"), 0.25);
  EXPECT_EQ(args->getNumber("phase"), 0.1);
}

TEST(IQMJSONPipelineTest, PreservesBarriersAfterReadout) {
  const auto environment = makeIQMEnvironment();
  auto physical = llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    bit[2] result;
    r(0.25, 0.5) $5;
    result[0] = measure $5;
    barrier $5, $17;
    r(0.75, 1.0) $17;
    result[1] = measure $17;
  )qasm"));
  auto program = CompiledProgram::serialize(physical.copy(), environment);
  const auto check = [](const CompiledProgram& result) {
    const auto json = llvm::cantFail(llvm::json::parse(result.payload()));
    const auto& ops = *json.getAsObject()->getArray("instructions");
    ASSERT_EQ(ops.size(), 5U);
    EXPECT_EQ(ops[1].getAsObject()->getString("name"), "measure");
    EXPECT_EQ(ops[2].getAsObject()->getString("name"), "barrier");
    EXPECT_EQ(ops[3].getAsObject()->getString("name"), "prx");
    EXPECT_EQ(ops[4].getAsObject()->getString("name"), "measure");
  };
  MQT_ASSERT_SUCCESS(program);
  check(*program);

  auto qc = llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    qubit[2] q;
    bit[2] result;
    r(0.25, 0.5) q[0];
    result[0] = measure q[0];
    barrier q;
    r(0.75, 1.0) q[1];
    result[1] = measure q[1];
  )qasm"));
  auto compiled = CompiledProgram::compile(std::move(qc), environment);
  MQT_ASSERT_SUCCESS(compiled);
  check(*compiled);
}

TEST(IQMJSONPipelineTest, SerializesTimedResetAndRepeatedReadout) {
  auto qc = llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    bit[2] result;
    result[1] = measure $5;
    reset $5;
    delay[40ns] $5;
    result[0] = measure $5;
  )qasm"));
  const auto environment = makeIQMEnvironment();
  EXPECT_TRUE(failed(qc.copy().intoIQMJSON(environment.target())));
  auto program = CompiledProgram::serialize(std::move(qc), environment);
  MQT_ASSERT_SUCCESS(program);
  const auto json = llvm::cantFail(llvm::json::parse(program->payload()));
  EXPECT_EQ(*json.getAsObject()->get("instructions"),
            llvm::cantFail(llvm::json::parse(R"json([
    {"name":"measure","locus":["readout-b"],"args":{"key":"c_2_0_0"}},
    {"name":"reset","locus":["readout-b"],"args":{}},
    {"name":"delay","locus":["readout-b"],"args":{"duration":4e-8}},
    {"name":"measure","locus":["readout-b"],"args":{"key":"c_2_0_1"}}
  ])json")));
  ASSERT_TRUE(program->resultLayout());
  EXPECT_EQ(llvm::cantFail(program->resultLayout()->decodeBits("01")), "10");
}

TEST(IQMJSONPipelineTest, PreservesFeedbackWhenTheOutputIsOverwritten) {
  auto qc = llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    bit b;
    b = measure $5;
    if (b) { r(1, 0) $17; r(2, 0) $42; }
    b = measure $17;
  )qasm"));
  const auto environment = makeIQMEnvironment();
  EXPECT_TRUE(failed(qc.copy().intoIQMJSON(environment.target())));
  auto program = CompiledProgram::serialize(std::move(qc), environment);
  MQT_ASSERT_SUCCESS(program);
  const auto json = llvm::cantFail(llvm::json::parse(program->payload()));
  EXPECT_EQ(*json.getAsObject()->get("instructions"),
            llvm::cantFail(llvm::json::parse(R"json([
    {"name":"measure","locus":["readout-b"],"args":{"key":"c_2_0_0","feedback_key":"c_2_0_0"}},
    {"name":"cc_prx","locus":["readout-a"],"args":{"angle":1.0,"phase":0.0,"feedback_key":"c_2_0_0","feedback_qubit":"readout-b"}},
    {"name":"cc_prx","locus":["spare"],"args":{"angle":2.0,"phase":0.0,"feedback_key":"c_2_0_0","feedback_qubit":"readout-b"}},
    {"name":"measure","locus":["readout-a"],"args":{"key":"c_2_0_1"}}
  ])json")));
  ASSERT_TRUE(program->resultLayout());
  EXPECT_EQ(llvm::cantFail(program->resultLayout()->decodeBits("01")), "0");
}

static TargetEnvironment
garnetSubset(std::optional<std::vector<CompilerTarget::Coupling>> routes) {
  using Site = CompilerTarget::Site;
  using Capability = CompilerTarget::OperationCapability;
  std::vector<Site> sites;
  for (const int q : {3, 8, 13, 9, 4, 5}) {
    sites.push_back(
        llvm::cantFail(Site::create(q - 1, "QB" + std::to_string(q))));
  }
  const auto target = llvm::cantFail(CompilerTarget::create(
      std::move(sites),
      CompilerTarget::Connectivity::fromCouplings(
          {{2, 3}, {2, 7}, {3, 4}, {3, 8}, {7, 8}, {7, 12}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("r", 1, 2)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
      }),
      std::nullopt, "IQM Garnet subset", std::nullopt, std::move(routes)));
  return {target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                      ProgramFormat::IQMJSON))};
}

TEST(IQMJSONPipelineTest, LowersMeasuredBranchesBeforeExport) {
  const auto calibrated =
      garnetSubset(std::vector<CompilerTarget::Coupling>{{2, 2}, {2, 3}});
  auto fanout = CompiledProgram::compile(
      llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
        OPENQASM 3.0;
        bit[2] b;
        b[0] = measure $2;
        if (b[0]) { r(1, 0) $2; }
        if (b[0]) { r(2, 0) $3; } else { r(0.5, 0) $3; }
        b[1] = measure $3;
      )qasm")),
      calibrated);
  MQT_ASSERT_SUCCESS(fanout);
  const auto circuit = llvm::cantFail(llvm::json::parse(fanout->payload()));
  const auto& ops = *circuit.getAsObject()->getArray("instructions");
  ASSERT_EQ(ops.size(), 5U);
  // The second drive needs one correction on top of the unconditional arm.
  EXPECT_EQ(ops[2].getAsObject()->getString("name"), "prx");
  EXPECT_EQ(ops[2].getAsObject()->getObject("args")->getNumber("angle"), 0.5);
  const auto correction =
      ops[3].getAsObject()->getObject("args")->getNumber("angle");
  ASSERT_TRUE(correction);
  EXPECT_DOUBLE_EQ(*correction, 1.5);
  for (auto i : {1U, 3U}) {
    EXPECT_EQ(ops[i].getAsObject()->getString("name"), "cc_prx");
    EXPECT_EQ(
        ops[i].getAsObject()->getObject("args")->getString("feedback_key"),
        ops.front().getAsObject()->getObject("args")->getString("key"));
  }
}

TEST(IQMJSONPipelineTest, ChecksOnlyTheRemainingConditionalDrives) {
  const auto calibrated =
      garnetSubset(std::vector<CompilerTarget::Coupling>{{2, 3}});
  // The common rotation on QB8 needs no signal from QB3.
  auto same = llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    bit[2] b;
    b[0] = measure $2;
    if (b[0]) { r(1,0) $7; r(1,0) $3; } else { r(1,0) $7; }
    b[1] = measure $7;
  )qasm"));
  auto compiled = CompiledProgram::compile(std::move(same), calibrated);
  MQT_ASSERT_SUCCESS(compiled);
  ASSERT_EQ(compiled->requiredFeedbackRoutes().size(), 1U);
  EXPECT_EQ(compiled->requiredFeedbackRoutes().front(),
            CompilerTarget::Coupling(2, 3));

  auto negativeFeedback = llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    bit[2] b;
    r(1, 0) $2;
    b[0] = measure $2;
    if (!b[0]) { r(2, 0) $3; } else { r(1, 0.5) $3; }
    b[1] = measure $3;
  )qasm"));
  // Staged compilation must leave only positive controls for serialization.
  auto staged = std::move(negativeFeedback).intoQCO();
  ASSERT_TRUE(succeeded(staged));
  ASSERT_TRUE(succeeded(staged->runPassPipeline(
      "mqt-target-prepare,legalize-qco-control-flow,place-and-route,"
      "mqt-target-finalize",
      {}, &calibrated, true)));
  auto placedQC = std::move(*staged).intoQC();
  ASSERT_TRUE(succeeded(placedQC));
  auto serialized =
      CompiledProgram::serialize(std::move(*placedQC), calibrated);
  MQT_ASSERT_SUCCESS(serialized);
  EXPECT_EQ(llvm::StringRef(serialized->payload()).count("\"cc_prx\""), 2U);
  auto invalid = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3.0; bit b; b = measure $2; if (b) { r(1,0) $7; }"));
  auto rejected = runDefaultPipeline(std::move(invalid),
                                     ProgramFormat::QCOOptimized, calibrated);
  ASSERT_FALSE(static_cast<bool>(rejected));
  EXPECT_NE(llvm::toString(rejected.takeError()).find("feedback route"),
            std::string::npos);
}

static std::vector<CompilerTarget::Coupling> garnetRoutes() {
  std::vector<CompilerTarget::Coupling> routes;
  for (const auto& group : {std::vector{3, 4, 5, 9}, std::vector{8, 13}}) {
    for (const int src : group) {
      for (const int dst : group) {
        routes.emplace_back(src - 1, dst - 1);
      }
    }
  }
  return routes;
}

TEST(IQMJSONPipelineTest, PlacesMultipleDrivesTogetherWithQuantumGates) {
  // The first four sites span two signal groups. Only one can drive three
  // other qubits. Exercise the deterministic start with a single trial.
  const auto env = garnetSubset(garnetRoutes());
  auto circuit = llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    include "stdgates.inc";
    qubit[4] q;
    bit[4] b;
    r(1,0) q[0]; r(1,0) q[1];
    cz q[0], q[1];
    b[0] = measure q[0];
    if (!b[0]) { r(1,0) q[1]; r(1,0) q[2]; r(1,0) q[3]; }
    b[1] = measure q[1]; b[2] = measure q[2]; b[3] = measure q[3];
  )qasm"));
  auto compiled = CompiledProgram::compile(std::move(circuit), env,
                                           {.mapping = {.trials = 1}});
  MQT_ASSERT_SUCCESS(compiled);
  const llvm::StringRef json = compiled->payload();
  EXPECT_EQ(json.count("\"cc_prx\""), 3U);
  EXPECT_EQ(json.count("\"cz\""), 1U);
  EXPECT_FALSE(json.contains("\"QB8\""));
  EXPECT_FALSE(json.contains("\"QB13\""));
}

TEST(IQMJSONPipelineTest, PlacesOnlyMeasurementDependentDrives) {
  // The second rotation is unconditional. Only one drive needs a route.
  const auto env = garnetSubset(std::vector<CompilerTarget::Coupling>{{2, 3}});
  auto circuit = llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    qubit[3] q;
    bit[3] b;
    r(1,0) q[0];
    b[0] = measure q[0];
    if (b[0]) { r(1,0) q[1]; r(2,0) q[2]; } else { r(2,0) q[2]; }
    b[1] = measure q[1]; b[2] = measure q[2];
  )qasm"));
  auto compiled = CompiledProgram::compile(std::move(circuit), env,
                                           {.mapping = {.trials = 1}});
  MQT_ASSERT_SUCCESS(compiled);
  EXPECT_EQ(compiled->requiredFeedbackRoutes().size(), 1U);
}

TEST(IQMJSONPipelineTest, CompilesFeedbackWithCalibratedRoutes) {
  using Route = CompilerTarget::Coupling;
  const auto routes = garnetRoutes();
  const auto logical = llvm::cantFail(QCProgram::fromOpenQASMString(R"qasm(
    OPENQASM 3.0;
    qubit[2] q;
    bit[2] b;
    r(1, 0) q[0];
    b[0] = measure q[0];
    if (b[0]) { r(2, 0) q[1]; }
    b[1] = measure q[1];
  )qasm"));
  auto unknown = garnetSubset(std::nullopt);
  auto empty = garnetSubset(std::vector<Route>{});
  EXPECT_TRUE(llvm::errorToBool(
      CompiledProgram::compile(logical.copy(), unknown).takeError()));
  auto rejected = CompiledProgram::compile(logical.copy(), empty);
  ASSERT_FALSE(static_cast<bool>(rejected));
  EXPECT_NE(llvm::toString(rejected.takeError()).find("trial budget"),
            std::string::npos);
  const auto calibrated = garnetSubset(routes);
  // The first adjacent pair (QB3, QB8) has no feedback route. The
  // optimized QCO layout must resolve this before serialization.
  auto optimized = runDefaultPipeline(logical.copy(),
                                      ProgramFormat::QCOOptimized, calibrated);
  MQT_ASSERT_SUCCESS(optimized);
  auto placed = std::get<QCOProgram>(*optimized).module();
  const auto layout =
      mlir::mqt::QubitLayout::fromAttr(placed->getAttr(mlir::mqt::kLayoutAttr),
                                       [&] { return placed.emitError(); });
  ASSERT_TRUE(succeeded(layout));
  ASSERT_TRUE(layout->sites);
  ASSERT_GE(layout->initial.size(), 2);
  const Route assigned{layout->sites->at(layout->initial[0]),
                       layout->sites->at(layout->initial[1])};
  EXPECT_TRUE(llvm::is_contained(routes, assigned));
  EXPECT_NE(assigned.first, assigned.second);
}

TEST(IQMJSONPipelineTest, ConvertsDeviceTicksWithExplicitSamplePeriod) {
  auto qc = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3.0; bit b; delay[20dt] $5; b = measure $5;"));
  auto program =
      CompiledProgram::serialize(std::move(qc), makeIQMEnvironment(2e-9));
  MQT_ASSERT_SUCCESS(program);
  const auto json = llvm::cantFail(llvm::json::parse(program->payload()));
  const auto& instructions = *json.getAsObject()->getArray("instructions");
  ASSERT_EQ(instructions.size(), 2U);
  EXPECT_EQ(instructions.front().getAsObject()->getObject("args")->getNumber(
                "duration"),
            4e-8);
}

TEST(IQMJSONPipelineTest, RejectsUnsupportedTimingSitesAndPredicates) {
  for (const auto* operation : {
           "delay[42dt] $5;",
           "delay[40ns] $17;",
           "reset $17;",
           "if (b) { r(1,0) $17; reset $42; }",
           "if (!b) { r(1,0) $17; }",
           "if (b) { r(1,0) $17; } else { r(2,0) $17; }",
       }) {
    SCOPED_TRACE(operation);
    auto qc = llvm::cantFail(QCProgram::fromOpenQASMString(
        std::string("OPENQASM 3.0; bit b; b = measure $5; ") + operation));
    auto program =
        CompiledProgram::serialize(std::move(qc), makeIQMEnvironment());
    EXPECT_TRUE(llvm::errorToBool(program.takeError()));
  }
}
