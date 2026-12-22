/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/QDMIAdapter.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Support/Passes.h"
#include "qdmi/QDMI.hpp"

#include "CompilerPipelineTest.h"
#include "QCOProgramBuilder.h"
#include "Support/IRVerification.h"
#include "VerificationTest.h"
#include "qco_programs.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"
#include "qdmi/constants.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::test::compiler::gate_compilation {

using namespace mlir;
using namespace mlir::qco;

TEST_F(CompilerPipelineTest, TargetPipelinesCompileCompositeGates) {
  using Capability = CompilerTarget::OperationCapability;
  const auto check = [](const std::string& source,
                        const std::string& expected = {},
                        std::optional<size_t> maxCZs = std::nullopt) {
    SCOPED_TRACE(source);
    const auto parse = [](const std::string& gates) {
      auto qc = QCProgram::fromOpenQASMString(
          R"(OPENQASM 3.1; include "stdgates.inc"; )" + gates);
      return llvm::cantFail(std::move(qc)).intoQCO();
    };
    auto input = parse(source);
    ASSERT_TRUE(succeeded(input));
    const auto width = input->inspect().numQubits;
    ASSERT_TRUE(width.has_value());
    const auto target = llvm::cantFail(CompilerTarget::create(
        *width, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(
                CompilerTarget::OperationCapability::create("measure", 1, 0)),
            llvm::cantFail(Capability::create("u", 1, 3)),
            llvm::cantFail(Capability::create("cz", 2, 0)),
            llvm::cantFail(Capability::create("gphase", 0, 1)),
        })));
    const TargetEnvironment environment(target, makePayloadSpecification());
    auto reference = expected.empty() ? input->copy() : parse(expected);
    ASSERT_TRUE(succeeded(reference));
    ASSERT_TRUE(succeeded(reference->runPassPipeline("inline,symbol-dce")));
    for (const bool synthesisOnly : {false, true}) {
      SCOPED_TRACE(synthesisOnly);
      auto program = input->copy();
      ASSERT_TRUE(mlir::succeeded(synthesisOnly
                                      ? program.synthesizeForTarget(environment)
                                      : program.compileForTarget(environment)));
      EXPECT_TRUE(succeeded(verify(program.module())));
      EXPECT_TRUE(succeeded(qco::verifyLinearity(program.module())));
      expectFullUnitaryEqual(reference->module(), program.module(), *width);
      if (maxCZs) {
        EXPECT_LE(program.inspect().numTwoQubitGates, *maxCZs);
      }
    }
  };
  check(R"(gate rotated(t) a { gphase(t); h a; rz(t) a; }
qubit[4] q;
pow(2) @ rotated(0.13) q;
)");
  // Spell out the effective controls so the reference never has to unroll
  // a composite or construct its five-qubit matrix.
  check(R"(gate turn a, b { cx b, a; ry(1.2) b; rz(0.7) b; gphase(0.5); }
qubit[5] q;
ctrl @ inv @ ctrl @ ctrl @ inv @ turn q[0], q[1], q[2], q[3], q[4];
)",
        R"(qubit[5] q;
ctrl(4) @ x q[0], q[1], q[2], q[4], q[3];
ctrl(3) @ ry(1.2) q[0], q[1], q[2], q[4];
ctrl(3) @ rz(0.7) q[0], q[1], q[2], q[4];
ctrl(2) @ p(0.5) q[0], q[1], q[2];
)");
  check(R"(gate pair a, b, c { ccx a, b, c; ccx b, c, a; }
qubit[5] q;
ctrl(2) @ pair q[0], q[1], q[2], q[3], q[4];
)",
        R"(qubit[5] q;
ctrl(4) @ x q[0], q[1], q[2], q[3], q[4];
ctrl(4) @ x q[0], q[1], q[3], q[4], q[2];
)");
  // The global phase becomes a relative phase on the controls. Invert the
  // body before decomposing the Toffoli so its auxiliary gates stay local.
  const std::string flip =
      "gate flip a, b, c { x a; ccx b, c, a; gphase(0.13); }";
  check(flip + R"(
qubit[4] q;
inv @ ctrl @ flip q[0], q[1], q[2], q[3];
)",
        R"(qubit[4] q;
p(-0.13) q[0];
ctrl(3) @ x q[0], q[2], q[3], q[1];
cx q[0], q[1];
)",
        14);
  check(flip + R"(
qubit[5] q;
inv @ ctrl(2) @ flip q[0], q[1], q[2], q[3], q[4];
)",
        R"(qubit[5] q;
cp(-0.13) q[0], q[1];
ctrl(4) @ x q[0], q[1], q[3], q[4], q[2];
ccx q[0], q[1], q[2];
)");
  // Both targets can share one three-control X and two CNOTs.
  check(R"(gate pair a, b { x a; x b; }
qubit[5] q;
ctrl(3) @ pair q[0], q[1], q[2], q[3], q[4];
)",
        R"(qubit[5] q;
ctrl(3) @ x q[0], q[1], q[2], q[3];
ctrl(3) @ x q[0], q[1], q[2], q[4];
)",
        16);
  // The gates on a cancel before the outer controls are distributed.
  // Prepare a so the three-control X cannot borrow it as a clean ancilla.
  for (const std::string gate : {
           "gate pair a, b, c { h a; cx c, b; h a; }",
           "gate pair a, b, c { y a; cx c, b; y a; }",
           "gate inner a, b, c { cx c, b; h a; } "
           "gate pair a, b, c { inv @ inner a, b, c; h a; }",
       }) {
    check(gate + R"(
qubit[5] q;
h q[2];
ctrl(2) @ pair q[0], q[1], q[2], q[3], q[4];
)",
          R"(qubit[5] q;
h q[2];
ctrl(3) @ x q[0], q[1], q[4], q[3];
)",
          14);
  }
  for (const auto [modifier, entangler] : {
           std::pair{"", "cx c, a;"},
           {"inv @ ", "cx c, a;"},
           {"pow(2) @ ", ""},
           {"pow(-2) @ ", ""},
       }) {
    check(std::string(R"(gate composite a, b, c { gphase(0.17); rx(0.37) c;
)") + entangler +
          R"(
ry(0.61) b; rz(-0.29) a; }
qubit[4] q;
ctrl @ )" +
          modifier + "composite q[0], q[1], q[2], q[3];");
  }
}

TEST_F(CompilerPipelineTest, DefaultPipelinePreservesSymbolicControlBodies) {
  constexpr llvm::StringLiteral source = R"(OPENQASM 3.1;
include "stdgates.inc";
input float[64] theta;
input float[64] phi;
qubit[2] q;
ctrl @ rx(theta) q[0], q[1];
ctrl @ ry(phi) q[0], q[1];
)";
  auto optimized =
      runDefaultPipeline(llvm::cantFail(QCProgram::fromOpenQASMString(source)),
                         ProgramFormat::QCOOptimized);
  MQT_ASSERT_SUCCESS(optimized);
  auto& grouped = std::get<QCOProgram>(*optimized);
  size_t controls = 0;
  grouped.module().walk([&](qco::CtrlOp op) {
    ++controls;
    EXPECT_TRUE(llvm::hasNItems(op.getBody()->getOps<UnitaryOpInterface>(), 2));
  });
  EXPECT_EQ(controls, 1U);
  auto emitted =
      runDefaultPipeline(llvm::cantFail(QCProgram::fromOpenQASMString(source)),
                         ProgramFormat::OpenQASM3);
  MQT_ASSERT_SUCCESS(emitted);
  auto reparsed =
      QCProgram::fromOpenQASMString(std::get<OpenQASMProgram>(*emitted).source);
  MQT_ASSERT_SUCCESS(reparsed);
  auto restored = std::move(*reparsed).intoQCO();
  ASSERT_TRUE(succeeded(restored));
  ASSERT_TRUE(succeeded(restored->runPassPipeline("inline")));
  ASSERT_TRUE(succeeded(restored->cleanup()));
  auto referenceQC = QCProgram::fromOpenQASMString(source.str());
  MQT_ASSERT_SUCCESS(referenceQC);
  auto reference = std::move(*referenceQC).intoQCO();
  ASSERT_TRUE(succeeded(reference));
  for (const double angle : {0.0, 0.73, -2.9}) {
    auto expected = reference->copy();
    auto actual = restored->copy();
    auto combined = grouped.copy();
    for (auto* program : {&expected, &actual, &combined}) {
      ASSERT_TRUE(succeeded(
          program->bindParameters({{"theta", angle}, {"phi", -0.3}})));
    }
    expectFullUnitaryEqual(expected.module(), actual.module(), 2);
    expectFullUnitaryEqual(expected.module(), combined.module(), 2);
  }
}

TEST_F(CompilerPipelineTest, TargetPipelinesSimplifyCombinedControls) {
  using Capability = CompilerTarget::OperationCapability;
  for (const bool equatorial : {false, true}) {
    SCOPED_TRACE(equatorial);
    const auto target = llvm::cantFail(CompilerTarget::create(
        3, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(
                CompilerTarget::OperationCapability::create("measure", 1, 0)),
            llvm::cantFail(Capability::create(equatorial ? "r" : "u", 1,
                                              equatorial ? 2 : 3)),
            llvm::cantFail(Capability::create("cz", 2, 0)),
            llvm::cantFail(Capability::create("gphase", 0, 1)),
        })));
    const TargetEnvironment environment(target, makePayloadSpecification());
    for (const auto* gates : {
             "ctrl @ rx(theta) q[0], q[1]; ctrl @ ry(phi) q[0], q[1];",
             "gate turn(a, b) t { rx(a) t; rz(b) t; } "
             "ctrl @ inv @ turn(theta, phi) q[0], q[1];",
             "ctrl(2) @ rx(theta) q[0], q[1], q[2]; "
             "ctrl(2) @ ry(phi) q[0], q[1], q[2];",
         }) {
      SCOPED_TRACE(gates);
      auto qc = QCProgram::fromOpenQASMString(
          std::string("OPENQASM 3.1; include \"stdgates.inc\"; qubit[3] q; "
                      "input float[64] theta; input float[64] phi; ") +
          gates);
      MQT_ASSERT_SUCCESS(qc);
      auto original = std::move(*qc).intoQCO();
      ASSERT_TRUE(succeeded(original));
      ASSERT_TRUE(succeeded(original->cleanup()));
      auto reference = original->copy();
      ASSERT_TRUE(succeeded(reference.runPassPipeline("inline,symbol-dce")));
      ASSERT_TRUE(
          succeeded(reference.bindParameters({{"theta", 0.2}, {"phi", -0.3}})));
      for (const bool synthesisOnly : {false, true}) {
        auto program = original->copy();
        ASSERT_TRUE(succeeded(synthesisOnly
                                  ? program.synthesizeForTarget(environment)
                                  : program.compileForTarget(environment)));
        EXPECT_TRUE(succeeded(verify(program.module())));
        EXPECT_TRUE(succeeded(qco::verifyLinearity(program.module())));
        ASSERT_TRUE(
            succeeded(program.bindParameters({{"theta", 0.2}, {"phi", -0.3}})));
        expectFullUnitaryEqual(reference.module(), program.module(), 3);
      }
    }
  }
}

TEST_F(CompilerPipelineTest, PreservesNamedNativeThreeQubitControls) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("ccx", 3, 0)),
          llvm::cantFail(Capability::create("cswap", 3, 0)),
      })));
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::OpenQASM3)));
  auto qc = QCProgram::fromOpenQASMString(R"(OPENQASM 3.1;
include "stdgates.inc";
qubit[3] q;
ccx q[0], q[1], q[2];
cswap q[2], q[0], q[1];
)");
  MQT_ASSERT_SUCCESS(qc);
  auto original = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(original));
  auto executable = runDefaultPipeline(original->copy(),
                                       ProgramFormat::OpenQASM3, environment);
  MQT_ASSERT_SUCCESS(executable);
  const auto& source = std::get<OpenQASMProgram>(*executable).source;
  EXPECT_NE(source.find("ccx "), std::string::npos);
  EXPECT_NE(source.find("cswap "), std::string::npos);
}

TEST_F(CompilerPipelineTest, CombiningPreservesFixedAngleNativeControls) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(
              Capability::create("rz", Capability::Arity::variadic(3), 1, {},
                                 std::nullopt, std::nullopt, {0.2})),
      })));
  const TargetEnvironment environment(target, makePayloadSpecification());
  auto qc = QCProgram::fromOpenQASMString(R"(OPENQASM 3.1;
include "stdgates.inc";
qubit[3] q;
ctrl(2) @ rz(0.2) q[0], q[1], q[2];
ctrl(2) @ rz(0.2) q[0], q[1], q[2];
)");
  MQT_ASSERT_SUCCESS(qc);
  auto original = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(original));
  for (const bool synthesisOnly : {false, true}) {
    auto program = original->copy();
    ASSERT_TRUE(succeeded(synthesisOnly
                              ? program.synthesizeForTarget(environment)
                              : program.compileForTarget(environment)));
    size_t controls = 0;
    program.module().walk([&](qco::CtrlOp op) {
      ++controls;
      EXPECT_EQ(op.getNumControls(), 2U);
      EXPECT_TRUE(target.supports(op));
    });
    EXPECT_EQ(controls, 2U);
    expectFullUnitaryEqual(original->module(), program.module(), 3);
  }
}

TEST_F(CompilerPipelineTest, NativePulseOpenQASMPreservesArityAndPhase) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      1, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("gpi", 1, 1)),
          llvm::cantFail(Capability::create("gpi2", 1, 1)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
      })));
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::OpenQASM3)));
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit q; "
      "gphase(0.25); ry(0.73) q; rz(0.37) q; rx(-1.2) q;");
  MQT_ASSERT_SUCCESS(qc);
  auto original = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(original));
  auto executable = runDefaultPipeline(original->copy(),
                                       ProgramFormat::OpenQASM3, environment);
  MQT_ASSERT_SUCCESS(executable);
  const auto& payload = std::get<OpenQASMProgram>(*executable).source;
  EXPECT_NE(payload.find("gpi("), std::string::npos);
  EXPECT_EQ(payload.find("gphase("), std::string::npos);
  // A target that supports gphase keeps the alias phase corrections.
  const TargetEnvironment phased(
      llvm::cantFail(CompilerTarget::create(
          1, CompilerTarget::Connectivity::allToAll(),
          CompilerTarget::NativeOperations::fromOperations({
              llvm::cantFail(Capability::create("gpi", 1, 1)),
              llvm::cantFail(Capability::create("gpi2", 1, 1)),
              llvm::cantFail(Capability::create("gphase", 0, 1)),
              llvm::cantFail(Capability::create("measure", 1, 0)),
          }))),
      llvm::cantFail(
          PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM3)));
  auto native = original->copy();
  ASSERT_TRUE(succeeded(native.compileForTarget(phased)));
  auto lowered = std::move(native).intoQC();
  ASSERT_TRUE(succeeded(lowered));
  auto emitted = std::move(*lowered).intoOpenQASM3();
  ASSERT_TRUE(succeeded(emitted));
  const auto source = emitted->source;
  EXPECT_NE(source.find("gpi("), std::string::npos);
  EXPECT_NE(source.find("gpi2("), std::string::npos);
  // The original circuit is a phase-sensitive oracle for the imported pulses.
  auto restoredQC = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(restoredQC);
  auto restored = std::move(*restoredQC).intoQCO();
  ASSERT_TRUE(succeeded(restored));
  ASSERT_TRUE(succeeded(restored->runPassPipeline("inline")));
  ASSERT_TRUE(succeeded(restored->cleanup()));
  expectFullUnitaryEqual(original->module(), restored->module(), 1);
}

TEST_F(CompilerPipelineTest, TargetOpenQASMRetainsExportableControlledAngles) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(
              Capability::create("u", Capability::Arity::variadic(2), 3)),
      })));
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::create(
                  {.id = "openqasm", .version = "3.1.0", .profile = ""},
                  {{.id = "forward-branching"}})));
  auto qc = QCProgram::fromOpenQASMString(R"(OPENQASM 3.1;
include "stdgates.inc";
input float[64] theta;
input float[64] phi;
qubit[2] q;
ctrl @ rx(theta) q[0], q[1];
ctrl @ ry(phi) q[0], q[1];
)");
  MQT_ASSERT_SUCCESS(qc);
  auto original = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(original));
  for (const bool synthesisOnly : {false, true}) {
    auto program = original->copy();
    ASSERT_TRUE(succeeded(synthesisOnly
                              ? program.synthesizeForTarget(environment)
                              : program.compileForTarget(environment)));
    auto loweredQC = std::move(program).intoQC();
    ASSERT_TRUE(succeeded(loweredQC));
    auto exported = std::move(*loweredQC).intoOpenQASM3();
    ASSERT_TRUE(succeeded(exported));
    auto reparsed = QCProgram::fromOpenQASMString(exported->source);
    MQT_ASSERT_SUCCESS(reparsed);
    auto restored = std::move(*reparsed).intoQCO();
    ASSERT_TRUE(succeeded(restored));
    ASSERT_TRUE(succeeded(restored->runPassPipeline("inline")));
    ASSERT_TRUE(succeeded(restored->cleanup()));
    auto reference = original->copy();
    for (auto* bound : {&reference, &*restored}) {
      ASSERT_TRUE(
          succeeded(bound->bindParameters({{"theta", 0.73}, {"phi", -0.3}})));
      ASSERT_TRUE(succeeded(bound->cleanup()));
    }
    // Reimport also returns the exporter's scratch bits. Only the quantum
    // operator is part of this round-trip check.
    auto entry = mlir::mqt::getEntryPoint(restored->module());
    ASSERT_TRUE(entry && entry.getBody().hasOneBlock());
    ASSERT_TRUE(llvm::all_of(entry.getResultTypes(),
                             [](Type type) { return type.isInteger(1); }));
    cast<func::ReturnOp>(entry.front().getTerminator())->setOperands({});
    ASSERT_TRUE(succeeded(
        entry.eraseResults(llvm::BitVector(entry.getNumResults(), true))));
    expectFullUnitaryEqual(reference.module(), restored->module(), 2);
  }
}

TEST_F(CompilerPipelineTest,
       BraketPhaseBasisPreservesUnitaryAndNativeSpelling) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("v", 1, 0)),
          llvm::cantFail(Capability::create("phaseshift", 1, 1)),
          llvm::cantFail(Capability::create("cnot", 2, 0)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
      })));
  ASSERT_TRUE(target.synthesisBasis());
  EXPECT_TRUE(target.synthesisBasis()->phaseRotation);
  const TargetEnvironment environment(
      target, llvm::cantFail(payloadSpecificationForProgramFormat(
                  QDMI_PROGRAM_FORMAT_QASM3)));
  const std::string source = R"(OPENQASM 3;
include "stdgates.inc";
qubit[2] q;
h q[0];
cx q[0], q[1];
p(0.731) q[1];
)";
  auto input = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(input);
  auto original = input->copy().intoQCO();
  ASSERT_TRUE(succeeded(original));
  std::vector phaseOperations(target.operations().begin(),
                              target.operations().end());
  phaseOperations.push_back(llvm::cantFail(Capability::create("gphase", 0, 1)));
  const auto phaseTarget = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations(phaseOperations)));
  auto compiled = original->copy();
  ASSERT_TRUE(succeeded(compiled.compileForTarget(
      TargetEnvironment(phaseTarget, environment.payloadSpecification()))));
  expectFullUnitaryEqual(original->module(), compiled.module(), 2);

  auto measured =
      QCProgram::fromOpenQASMString(source + "bit[2] c; c = measure q;\n");
  MQT_ASSERT_SUCCESS(measured);
  auto payload = CompiledProgram::compile(std::move(*measured), environment);
  MQT_ASSERT_SUCCESS(payload);
  const auto& text = payload->payload();
  EXPECT_NE(text.find("v "), std::string::npos);
  EXPECT_NE(text.find("cnot "), std::string::npos);
  EXPECT_NE(text.find("phaseshift("), std::string::npos);
  EXPECT_EQ(text.find("gphase("), std::string::npos);
  EXPECT_EQ(text.find("rz("), std::string::npos);
}

TEST_F(CompilerPipelineTest, TargetSynthesisEliminatesLocalRotations) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("rzx", 2, 1)),
          llvm::cantFail(Capability::create("crz", 2, 1)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  const TargetEnvironment environment(target, makePayloadSpecification());
  for (const auto* gate : {"rzx(pi)", "rzx(-2*pi)", "crz(2*pi)"}) {
    SCOPED_TRACE(gate);
    auto input = QCProgram::fromOpenQASMString(
        std::string{"OPENQASM 3.1; include \"stdgates.inc\"; qubit[2] q; "} +
        gate + " q[0], q[1];");
    MQT_ASSERT_SUCCESS(input);
    auto program = std::move(*input).intoQCO();
    ASSERT_TRUE(succeeded(program));
    auto expected = program->copy();
    ASSERT_TRUE(succeeded(program->synthesizeForTarget(environment)));
    program->module().walk(
        [](qco::UnitaryOpInterface op) { EXPECT_FALSE(op.isTwoQubit()); });
    expectFullUnitaryEqual(expected.module(), program->module(), 2);
  }
}

TEST_F(CompilerPipelineTest, PropagateZFramesThroughPauliRotations) {
  using Capability = CompilerTarget::OperationCapability;
  const auto check = [](const Capability& entangler, const char* gates,
                        size_t maxRotations) {
    SCOPED_TRACE(gates);
    const auto target = llvm::cantFail(CompilerTarget::create(
        2, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create("r", 1, 2)),
            entangler,
            llvm::cantFail(Capability::create("gphase", 0, 1)),
        })));
    const TargetEnvironment environment(target, makePayloadSpecification());
    auto input = QCProgram::fromOpenQASMString(
        std::string{R"(OPENQASM 3; include "stdgates.inc"; qubit[2] q; )"} +
        gates);
    MQT_ASSERT_SUCCESS(input);
    auto program = std::move(*input).intoQCO();
    ASSERT_TRUE(succeeded(program));
    auto reference = program->copy();
    ASSERT_TRUE(succeeded(program->compileForTarget(environment)));
    const auto stats = program->inspect();
    EXPECT_LE(stats.numSingleQubitGates, maxRotations);
    EXPECT_EQ(stats.numTwoQubitGates, 1U);
    program->module().walk([&](qco::UnitaryOpInterface unitary) {
      EXPECT_TRUE(target.supports(unitary.getOperation()));
    });
    expectFullUnitaryEqual(reference.module(), program->module(), 2);
  };
  const auto rxx = llvm::cantFail(Capability::create("rxx", 2, 1));
  check(rxx, "cx q[0], q[1];", 4);
  // One Z reverses the angle. A second Z on the other wire restores it.
  check(llvm::cantFail(Capability::create("ryy", 2, 1)),
        "z q[1]; ryy(0.3) q[0], q[1]; z q[1];", 0);
  check(rxx, "z q; rxx(0.3) q[0], q[1]; z q;", 0);
  // Only the X wire of RZX reverses the angle.
  check(llvm::cantFail(Capability::create("rzx", 2, 1)),
        "s q[0]; z q[1]; rzx(0.3) q[0], q[1]; z q[1]; sdg q[0];", 0);
  // A fixed positive angle cannot be negated.
  const auto fixed = llvm::cantFail(Capability::create(
      "rxx", 2, 1, {}, std::nullopt, std::nullopt, {std::numbers::pi / 2.}));
  check(fixed, "z q[1]; rxx(pi/2) q[0], q[1]; z q[1];", 4);
}

TEST_F(CompilerPipelineTest, TargetSynthesisResynthesizesTwoQubitBlocks) {
  auto ownedContext = createCompilerContext();
  auto moduleOp = QCOProgramBuilder::build(
      ownedContext.get(), [](QCOProgramBuilder& builder) {
        auto [q0, q1] =
            builder.rzz(0.3, builder.staticQubit(0), builder.staticQubit(1));
        std::tie(q0, q1) = builder.rxx(0.4, q0, q1);
        return SmallVector<Value>{};
      });
  ASSERT_TRUE(verify(*moduleOp).succeeded());
  auto reference = OwningOpRef<ModuleOp>(moduleOp->clone());
  auto program = QCOProgram::fromModule(ownedContext, std::move(moduleOp));
  ASSERT_TRUE(mlir::succeeded(program));
  using OperationCapability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(OperationCapability::create("measure", 1, 0)),
          llvm::cantFail(OperationCapability::create("u", 1, 3)),
          llvm::cantFail(OperationCapability::create("cz", 2, 0)),
          llvm::cantFail(OperationCapability::create("gphase", 0, 1)),
      })));
  const TargetEnvironment environment(target, makePayloadSpecification());

  for (const bool synthesisOnly : {false, true}) {
    SCOPED_TRACE(synthesisOnly);
    auto compiled = program->copy();
    ASSERT_TRUE(mlir::succeeded(synthesisOnly
                                    ? compiled.synthesizeForTarget(environment)
                                    : compiled.compileForTarget(environment)));
    EXPECT_TRUE(verify(compiled.module()).succeeded());
    EXPECT_TRUE(qco::verifyLinearity(compiled.module()).succeeded());
    expectStaticUnitaryEqual(*reference, compiled.module(), 2);
    size_t numTwoQubitGates = 0;
    compiled.module().walk([&](qco::UnitaryOpInterface unitary) {
      numTwoQubitGates += unitary.isTwoQubit();
    });
    // Individual lowering needs four CZ gates; the whole block needs two.
    EXPECT_EQ(numTwoQubitGates, 2);
  }
  EXPECT_TRUE(mlir::failed(program->synthesizeForTarget(TargetEnvironment(
      makeSparseUCZTarget(true), makePayloadSpecification()))));
}

TEST_F(CompilerPipelineTest, DiagonalizeCommutingPauliRotations) {
  enum class Case : uint8_t {
    Odd,
    Even,
    Sparse,
    Noncommuting,
    Duplicate,
    Annotated,
    Barrier,
  };
  for (const auto scenario : {
           Case::Odd,
           Case::Even,
           Case::Sparse,
           Case::Noncommuting,
           Case::Duplicate,
           Case::Annotated,
           Case::Barrier,
       }) {
    SCOPED_TRACE(testing::PrintToString(scenario));
    auto moduleOp = QCOProgramBuilder::build(
        context.get(), [scenario](QCOProgramBuilder& builder) {
          SmallVector<Value> q;
          const size_t active = scenario == Case::Sparse ? 5 : 4;
          for (size_t j = 0; j <= active; ++j) {
            q.push_back(builder.staticQubit(j));
          }
          constexpr auto halfPi = std::numbers::pi / 2;
          // One common Z factor and distinct rotation angles. Changing
          // only the pivot of the last word breaks commutation.
          SmallVector<unsigned> ys{1, 2, 4, 7, 8, 11, 13, 14};
          if (scenario == Case::Sparse) {
            ys = {1, 16, 2};
          }
          if (scenario == Case::Noncommuting) {
            ys.back() ^= 1U;
          } else if (scenario == Case::Duplicate) {
            ys.back() = ys.front();
          }
          for (auto [i, mask] : llvm::enumerate(ys)) {
            const bool even = scenario == Case::Even;
            if (even) {
              mask ^= 1U;
            }
            const auto basis = [&](double theta) {
              for (size_t j = 0; j < active; ++j) {
                if ((mask & (1U << j)) != 0U) {
                  q[j] = even ? builder.rx(theta, q[j])
                              : builder.u(theta, -halfPi, halfPi, q[j]);
                } else {
                  q[j] = even ? builder.h(q[j])
                              : builder.u2(0., std::numbers::pi, q[j]);
                }
              }
            };
            basis(halfPi);
            for (size_t j = 1; j < q.size(); ++j) {
              std::tie(q[j - 1], q[j]) = builder.cx(q[j - 1], q[j]);
            }
            const auto theta = 0.13 * static_cast<double>(i + 1);
            q.back() =
                even ? builder.rz(theta, q.back()) : builder.p(theta, q.back());
            if (i == 3 && scenario == Case::Annotated) {
              q.back().getDefiningOp()->setAttr(
                  "test.tag", UnitAttr::get(q.back().getContext()));
            }
            for (size_t j = q.size() - 1; j > 0; --j) {
              std::tie(q[j - 1], q[j]) = builder.cx(q[j - 1], q[j]);
            }
            basis(-halfPi);
            if (i == 3 && scenario == Case::Barrier) {
              q[2] = builder.barrier({q[2]}).front();
            }
          }
          return SmallVector<Value>{};
        });
    auto reference = OwningOpRef<ModuleOp>(moduleOp->clone());
    qco::sharePauliRotations(*moduleOp);
    expectStaticUnitaryEqual(*reference, *moduleOp,
                             scenario == Case::Sparse ? 6 : 5);
    if (scenario == Case::Odd || scenario == Case::Even) {
      EXPECT_EQ(qco::countInteractions(*moduleOp), 16U);
    } else if (scenario == Case::Sparse) {
      EXPECT_EQ(qco::countInteractions(*moduleOp), 14U);
    } else {
      EXPECT_LT(qco::countInteractions(*moduleOp), 64U);
    }
    if (scenario == Case::Annotated) {
      size_t tagged = 0;
      moduleOp->walk([&](qco::POp op) { tagged += op->hasAttr("test.tag"); });
      EXPECT_EQ(tagged, 1U);
    }
    if (scenario == Case::Barrier) {
      size_t barriers = 0;
      moduleOp->walk([&](qco::BarrierOp) { ++barriers; });
      EXPECT_EQ(barriers, 1U);
    }
  }
}

TEST_F(CompilerPipelineTest, SharePauliRotationsAcrossAxisChanges) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      4, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("rz", 1, 1)),
          llvm::cantFail(Capability::create("sx", 1, 0)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  const TargetEnvironment environment(target, makePayloadSpecification());
  enum class Case : uint8_t { Share, Interrupt, Uncompute };
  for (const auto scenario : {Case::Share, Case::Interrupt, Case::Uncompute}) {
    SCOPED_TRACE(testing::PrintToString(scenario));
    auto moduleOp = QCOProgramBuilder::build(
        context.get(), [scenario](QCOProgramBuilder& builder) {
          auto a = builder.staticQubit(0);
          auto b = builder.staticQubit(1);
          auto c = builder.staticQubit(2);
          auto d = builder.staticQubit(3);
          // Alternate XYZX and YXZX using both Y basis changes. The two
          // branches can appear in either order around the RZ.
          const auto rotate = [&](double theta, bool alternate) {
            a = alternate ? builder.h(builder.sdg(a)) : builder.h(a);
            b = alternate ? builder.h(b) : builder.sx(b);
            d = builder.h(d);
            std::tie(a, b) = builder.cx(a, b);
            std::tie(c, d) = builder.cx(c, d);
            std::tie(b, d) = builder.cx(b, d);
            d = builder.rz(theta, d);
            std::tie(b, d) = builder.cx(b, d);
            std::tie(a, b) = builder.cx(a, b);
            std::tie(c, d) = builder.cx(c, d);
            a = alternate ? builder.s(builder.h(a)) : builder.h(a);
            b = alternate ? builder.h(b) : builder.sxdg(b);
            d = builder.h(d);
          };
          rotate(0.37, false);
          // X conjugates the Z factor on c to -Z.
          c = builder.x(c);
          rotate(0.61, true);
          c = builder.x(c);
          if (scenario == Case::Interrupt) {
            a = builder.ry(0.28, a);
          }
          if (scenario == Case::Uncompute) {
            // A third word, XYXX, changes which pairs can share a CNOT.
            for (const auto theta : {0.19, -0.19}) {
              c = builder.h(c);
              rotate(theta, false);
              c = builder.h(c);
            }
            rotate(0.61, true);
            rotate(-0.37, false);
          } else {
            rotate(0.19, false);
          }
          return SmallVector<Value>{};
        });
    auto program = QCOProgram::fromModule(context, std::move(moduleOp));
    ASSERT_TRUE(succeeded(program));
    auto reference = program->copy();
    ASSERT_TRUE(succeeded(program->compileForTarget(environment)));
    expectStaticUnitaryEqual(reference.module(), program->module(), 4);
    if (scenario == Case::Share) {
      // Starting at the root shares all three CNOT pairs.
      EXPECT_LE(program->inspect().numTwoQubitGates, 6U);
    } else if (scenario == Case::Uncompute) {
      EXPECT_EQ(program->inspect().numTwoQubitGates, 0U);
    }
  }
}

TEST_F(CompilerPipelineTest, CancelCommutingControlledPaulis) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(4, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const TargetEnvironment environment(target, makePayloadSpecification());
  const auto check = [](const TargetEnvironment& env, const char* gates,
                        size_t expected) {
    SCOPED_TRACE(gates);
    auto qc = QCProgram::fromOpenQASMString(std::string(R"(
      OPENQASM 3.0;
      include "stdgates.inc";
      qubit a; qubit b; qubit c; qubit d;
      ry(0.71) a; ry(0.53) b; ry(0.37) c; ry(0.39) d;
      gphase(0.137);
    )") + gates);
    MQT_ASSERT_SUCCESS(qc);
    auto input = std::move(*qc).intoQCO();
    ASSERT_TRUE(succeeded(input));
    for (const bool synthesisOnly : {false, true}) {
      SCOPED_TRACE(synthesisOnly);
      auto program = input->copy();
      ASSERT_TRUE(succeeded(synthesisOnly ? program.synthesizeForTarget(env)
                                          : program.compileForTarget(env)));
      expectFullUnitaryEqual(input->module(), program.module(), 4);
      EXPECT_EQ(program.inspect().numTwoQubitGates, expected);
    }
  };
  // Both wires change SSA values. Only CZ can reverse their roles.
  check(environment, "cz a,b; cx a,c; rz(0.31) a; cz b,d; cz b,a;", 2);
  check(environment, "cx a,b; cx a,c; cx d,b; sx b; cx a,b;", 2);
  check(environment, "cy a,b; cy a,c; ry(0.79) b; cy d,b; cy a,b;", 2);
  check(environment, "cx a,b; cx a,c; cx d,b; sx b; cx b,a;", 3);
  check(environment, "cx a,b; cx a,c; cx d,b; rz(0.31) b; cx a,b;", 3);
  check(environment, "cz a,b; cz a,c; barrier b; cz b,d; cz b,a;", 4);
  // Cancel both controlled rotations and retain the relative phase.
  check(environment,
        "crz(pi) a,b; rz(0.319) a; cx a,c; cp(0.43) b,d; crz(pi) a,b;", 2);

  using Capability = CompilerTarget::OperationCapability;
  const auto native = [](std::initializer_list<Capability> gates) {
    return TargetEnvironment(
        llvm::cantFail(CompilerTarget::create(
            4, CompilerTarget::Connectivity::allToAll(),
            CompilerTarget::NativeOperations::fromOperations(gates))),
        makePayloadSpecification());
  };
  const auto measure = llvm::cantFail(Capability::create("measure", 1, 0));
  const auto phase = llvm::cantFail(Capability::create("gphase", 0, 1));
  const auto cz = llvm::cantFail(Capability::create("cz", 2, 0));
  const auto pulses = native({
      measure,
      phase,
      cz,
      llvm::cantFail(Capability::create("sx", 1, 0)),
      llvm::cantFail(Capability::create("rz", 1, 1)),
  });
  check(pulses, "cz a,b; cz b,c; rz(0.37) a; sx a; cz b,a;", 2);
  check(pulses, "cz a,b; cz b,c; sx b; cz b,a;", 2);
  check(pulses, "cz a,b; cz b,c; sx a; sx b; cz b,a;", 3);
  check(pulses, "cx a,b; cx c,b; sx a; cx a,b;", 2);
  const auto rotations = native({
      measure,
      phase,
      cz,
      llvm::cantFail(Capability::create("u", 1, 3)),
      llvm::cantFail(Capability::create("cx", 2, 0)),
      llvm::cantFail(Capability::create("cy", 2, 0)),
  });
  check(rotations, "cz a,b; cz b,c; rz(0.37) a; cz b,a;", 1);
  check(rotations, "cz a,b; cz b,c; ry(pi) a; cz b,a;", 1);
  check(rotations, "cx a,b; cx a,c; rz(pi/2) b; cx a,b;", 2);
  check(rotations, "cy a,b; cy c,b; h a; cy a,b;", 2);
  check(rotations, "cz a,b; cz b,c; ry(0.37) a; cz b,a;", 3);
}

TEST_F(CompilerPipelineTest, TargetPipelinesRequireSynthesisBasis) {
  using Capability = CompilerTarget::OperationCapability;
  for (const auto& native : {
           llvm::cantFail(Capability::create("s", 1, 0)),
           llvm::cantFail(Capability::create("rx", 1, 1, {}, std::nullopt,
                                             std::nullopt, {0.37})),
       }) {
    const auto target = llvm::cantFail(CompilerTarget::create(
        1, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({native})));
    EXPECT_FALSE(target.synthesisBasis());
    for (const bool synthesisOnly : {false, true}) {
      auto input = QCProgram::fromOpenQASMString(
          "OPENQASM 3.0; include \"stdgates.inc\"; qubit q; s q;");
      MQT_ASSERT_SUCCESS(input);
      auto program = std::move(*input).intoQCO();
      ASSERT_TRUE(mlir::succeeded(program));
      const TargetEnvironment environment(target, makePayloadSpecification());
      EXPECT_TRUE(mlir::failed(synthesisOnly
                                   ? program->synthesizeForTarget(environment)
                                   : program->compileForTarget(environment)));
    }
  }
}

TEST_F(CompilerPipelineTest, TargetCompilationKeepsFixedAngleRotations) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("rzz", 2, 1, {}, std::nullopt,
                                            std::nullopt, {0.25})),
          llvm::cantFail(Capability::create("rzz", 2, 1, {}, std::nullopt,
                                            std::nullopt, {-0.5})),
      })));
  // Neither adjacent RZZ sum between the RXX gates is native. Cancelling
  // all three RZZ gates exposes the inverse RXX pair.
  auto input = QCProgram::fromOpenQASMString(R"(OPENQASM 3.1;
include "stdgates.inc";
qubit[2] q;
rzz(0.25) q[0], q[1];
rzz(0.25) q[1], q[0];
rxx(0.3) q[0], q[1];
rzz(0.25) q[0], q[1];
rzz(0.25) q[1], q[0];
rzz(-0.5) q[0], q[1];
rxx(-0.3) q[0], q[1];
)");
  MQT_ASSERT_SUCCESS(input);
  auto program = std::move(*input).intoQCO();
  ASSERT_TRUE(succeeded(program));
  auto expected = program->copy();
  const TargetEnvironment environment(target, makePayloadSpecification());
  ASSERT_TRUE(succeeded(program->runPassPipeline("func.func(simplify-quantum)",
                                                 {}, &environment)));
  ASSERT_TRUE(succeeded(program->compileForTarget(environment)));
  expectFullUnitaryEqual(expected.module(), program->module(), 2);
}

TEST_F(CompilerPipelineTest, RotationSumUsesAssignedSites) {
  using Capability = CompilerTarget::OperationCapability;
  using Tuple = CompilerTarget::SiteTuple;
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create(
              "rzz", 2, 1, {llvm::cantFail(Tuple::create({1, 0}))},
              std::nullopt, std::nullopt, {0.5})),
          llvm::cantFail(Capability::create(
              "rzz", 2, 1, {llvm::cantFail(Tuple::create({1, 2}))},
              std::nullopt, std::nullopt, {0.25})),
      })));
  auto input = QCProgram::fromOpenQASMString(R"(OPENQASM 3.1;
include "stdgates.inc";
rzz(0.25) $0, $1;
rzz(0.25) $0, $1;
rzz(0.25) $1, $2;
rzz(0.25) $1, $2;
)");
  MQT_ASSERT_SUCCESS(input);
  auto program = std::move(*input).intoQCO();
  ASSERT_TRUE(succeeded(program));
  auto expected = program->copy();
  ASSERT_TRUE(succeeded(program->compileForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));
  expectStaticUnitaryEqual(expected.module(), program->module(), 3);
}

TEST_F(CompilerPipelineTest, ChecksEachNativeRotationAtItsOwnAxis) {
  // The axes agree within the fusion tolerance, but the device bounds
  // distinguish them. Each input is native only at its own angle and axis.
  constexpr double first = 0.1;
  constexpr double second = 0.1000000000000005;
  using Capability = CompilerTarget::OperationCapability;
  const auto exchange = [](double theta, double beta) {
    return llvm::cantFail(Capability::create(
        "xx_plus_yy", 2, 2, {}, std::nullopt, std::nullopt,
        {theta, std::nullopt}, std::nullopt,
        {std::nullopt, Capability::ParameterBounds{beta, beta}}));
  };
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::fromOperations({
                                 llvm::cantFail(Capability::create("u", 1, 3)),
                                 exchange(0.25, first),
                                 exchange(0.125, second),
                             })));
  auto moduleOp =
      QCOProgramBuilder::build(context.get(), [&](QCOProgramBuilder& builder) {
        auto q0 = builder.staticQubit(0);
        auto q1 = builder.staticQubit(1);
        auto [out0, out1] = builder.xx_plus_yy(0.25, first, q0, q1);
        builder.xx_plus_yy(0.125, second, out0, out1);
        return SmallVector<Value>{};
      });
  ASSERT_TRUE(moduleOp);
  auto program = QCOProgram::fromModule(context, std::move(moduleOp));
  ASSERT_TRUE(succeeded(program));
  auto expected = program->copy();
  ASSERT_TRUE(succeeded(program->compileForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));
  EXPECT_EQ(program->inspect().numTwoQubitGates, 2U);
  expectStaticUnitaryEqual(expected.module(), program->module(), 2);
}

TEST_F(CompilerPipelineTest, NativeRotationsWithRuntimeAxisSurviveCXBasis) {
  using Capability = CompilerTarget::OperationCapability;
  auto input = QCProgram::fromOpenQASMString(R"(OPENQASM 3.1;
include "stdgates.inc";
input float[64] beta;
qubit[2] q;
xx_minus_yy(0.25, beta) q[0], q[1];
xx_minus_yy(0.25, beta) q[1], q[0];
)");
  MQT_ASSERT_SUCCESS(input);
  auto original = std::move(*input).intoQCO();
  ASSERT_TRUE(succeeded(original));
  auto expected = original->copy();
  ASSERT_TRUE(succeeded(expected.bindParameters({{"beta", 0.37}})));
  // CX cannot decompose a runtime axis. One target supports the individual
  // rotations and the other supports only their sum.
  for (const double theta : {0.25, 0.5}) {
    SCOPED_TRACE(theta);
    const auto target = llvm::cantFail(CompilerTarget::forGateSet(
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create("u", 1, 3)),
            llvm::cantFail(Capability::create("cx", 2, 0)),
            llvm::cantFail(Capability::create("xx_minus_yy", 2, 2, {},
                                              std::nullopt, std::nullopt,
                                              {theta, std::nullopt})),
        })));
    auto program = original->copy();
    ASSERT_TRUE(succeeded(program.synthesizeForTarget(
        TargetEnvironment(target, makePayloadSpecification()))));
    ASSERT_TRUE(succeeded(program.bindParameters({{"beta", 0.37}})));
    expectFullUnitaryEqual(expected.module(), program.module(), 2);
  }
}

TEST_F(CompilerPipelineTest, TargetCompilationFusesOnlyWithUsableNativeBasis) {
  using NativeOperations = CompilerTarget::NativeOperations;
  using OperationCapability = CompilerTarget::OperationCapability;
  const auto measure =
      llvm::cantFail(OperationCapability::create("measure", 1, 0));
  const auto x = llvm::cantFail(OperationCapability::create("x", 1, 0));
  const auto cx = llvm::cantFail(OperationCapability::create("cx", 2, 0));
  const auto dcx = llvm::cantFail(OperationCapability::create("dcx", 2, 0));
  const auto u = llvm::cantFail(OperationCapability::create("u", 1, 3));
  const auto gphase =
      llvm::cantFail(OperationCapability::create("gphase", 0, 1));
  const auto makeTarget = [](NativeOperations operations) {
    return llvm::cantFail(CompilerTarget::create(
        2, CompilerTarget::Connectivity::allToAll(), std::move(operations)));
  };
  struct Case {
    const char* name;
    CompilerTarget target;
    bool useDcx;
    bool expectFusion;
  };
  const std::vector cases{
      Case{
          .name = "cx-only",
          .target =
              makeTarget(NativeOperations::fromOperations({x, cx, measure})),
          .useDcx = false,
          .expectFusion = false,
      },
      Case{
          .name = "u-dcx",
          .target =
              makeTarget(NativeOperations::fromOperations({u, dcx, measure})),
          .useDcx = true,
          .expectFusion = false,
      },
      Case{
          .name = "u-cx",
          .target = makeTarget(
              NativeOperations::fromOperations({u, cx, gphase, measure})),
          .useDcx = false,
          .expectFusion = true,
      },
      Case{
          .name = "unrestricted",
          .target = makeTarget(NativeOperations::unrestricted()),
          .useDcx = false,
          .expectFusion = true,
      },
  };

  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    if (!testCase.expectFusion) {
      // Cover both a missing basis and a basis without an entangler.
      const auto basis = testCase.target.synthesisBasis();
      EXPECT_EQ(basis.has_value(), testCase.useDcx);
      EXPECT_FALSE(basis && basis->entangler);
    }
    auto ownedContext = createCompilerContext();
    const size_t inputGateCount = testCase.useDcx ? 4 : 3;
    auto moduleOp = QCOProgramBuilder::build(
        ownedContext.get(), [&](QCOProgramBuilder& builder) {
          auto q0 = builder.staticQubit(0);
          auto q1 = builder.staticQubit(1);
          for (size_t i = 0; i < inputGateCount; ++i) {
            std::tie(q0, q1) =
                testCase.useDcx ? builder.dcx(q0, q1) : builder.cx(q0, q1);
          }
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(verify(*moduleOp).succeeded());
    ASSERT_TRUE(qco::verifyLinearity(*moduleOp).succeeded());
    const TargetEnvironment environment(testCase.target,
                                        makePayloadSpecification());
    attachTargetEnvironment(*moduleOp, environment);
    PassManager inputVerifier(ownedContext.get());
    inputVerifier.addPass(qco::createVerifyTargetConformance());
    ASSERT_TRUE(inputVerifier.run(*moduleOp).succeeded());
    auto reference = OwningOpRef<ModuleOp>(moduleOp->clone());
    auto program = QCOProgram::fromModule(ownedContext, std::move(moduleOp));
    ASSERT_TRUE(mlir::succeeded(program));

    if (!testCase.target.synthesisBasis()) {
      EXPECT_TRUE(mlir::failed(program->compileForTarget(environment)));
      continue;
    }
    ASSERT_TRUE(mlir::succeeded(program->compileForTarget(environment)));
    ASSERT_TRUE(verify(program->module()).succeeded());
    ASSERT_TRUE(qco::verifyLinearity(program->module()).succeeded());
    PassManager outputVerifier(ownedContext.get());
    outputVerifier.addPass(qco::createVerifyTargetConformance());
    ASSERT_TRUE(outputVerifier.run(program->module()).succeeded());
    expectStaticUnitaryEqual(*reference, program->module(), 2);
    if (testCase.expectFusion) {
      size_t numTwoQubitGates = 0;
      program->module().walk([&](qco::UnitaryOpInterface unitary) {
        numTwoQubitGates += unitary.isTwoQubit();
      });
      EXPECT_LT(numTwoQubitGates, inputGateCount);
    }
  }
}

TEST_F(CompilerPipelineTest, ComparesControlGroupingsInsideBranches) {
  auto source = QCProgram::fromOpenQASMString(R"(OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit b;
h q[0];
b = measure q[0];
if (b) { h q[0]; cy q[0],q[1]; ry(0) q[1]; cy q[0],q[1]; ch q[0],q[1]; }
)");
  MQT_ASSERT_SUCCESS(source);
  auto program = std::move(*source).intoQCO();
  ASSERT_TRUE(succeeded(program));
  ASSERT_TRUE(succeeded(program->compileForTarget(TargetEnvironment(
      makeCZTarget({{"u", 3}, {"gphase", 1}}), makePayloadSpecification()))));
  // H and measurement outside the branch, then at most four gates inside.
  EXPECT_EQ(program->inspect().numTwoQubitGates, 1U);
  EXPECT_LE(program->inspect().numGates, 6U);
}

TEST_F(CompilerPipelineTest,
       TargetCompilationCancelsInteractionsBeforeRouting) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      5,
      CompilerTarget::Connectivity::fromCouplings(
          {{0, 1}, {1, 2}, {2, 3}, {3, 4}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  const TargetEnvironment environment(target, makePayloadSpecification());
  const auto check = [&](const std::string& gates, size_t maxEntanglers) {
    SCOPED_TRACE(gates);
    auto source = QCProgram::fromOpenQASMString(
        R"(OPENQASM 3.0; include "stdgates.inc";)" + gates);
    MQT_ASSERT_SUCCESS(source);
    auto program = std::move(*source).intoQCO();
    ASSERT_TRUE(succeeded(program));
    auto reference = program->copy();
    ASSERT_TRUE(succeeded(program->compileForTarget(environment)));
    ASSERT_TRUE(succeeded(verify(program->module())));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    expectStaticUnitaryEqual(reference.module(), program->module(), 5);
    EXPECT_LE(program->inspect().numTwoQubitGates, maxEntanglers);
  };

  // Rotating the control preserves the input parity. Routing should
  // see no interactions even when the CXs span the whole line.
  std::string controls;
  for (size_t round = 0; round < 4; ++round) {
    for (size_t i = 1; i < 5; ++i) {
      const auto cx = "cx $0,$" + std::to_string(i) + ";";
      controls.append(cx).append("rz(0.13) $0;").append(cx);
    }
  }
  check(controls, 0);

  const std::string zzz =
      "cx $0,$1; cx $1,$2; rz(0.375) $2; cx $1,$2; cx $0,$1;";
  const std::string zz = "cx $0,$1; rz(0.625) $1; cx $0,$1;";
  check(zz + "cx $2,$1; rz(0.375) $1; cx $2,$1;" + zz, 4);

  // Y on the third wire reverses the second ZZZ rotation. XX commutes
  // with ZZZ, leaving two entanglers. XZ anticommutes and blocks the merge.
  check(zzz + "h $0; h $1;" + zz + "h $0; h $1; y $2;" + zzz + "y $2;", 2);
  check(zzz + "h $0;" + zz + "h $0; y $2;" + zzz + "y $2;", 10);

  // S-dagger maps XX to -YX. T is independent. Only the earlier rotation
  // is surrounded by a CX pair.
  check("cx $0,$1; rx(0.25) $0; cx $0,$1;"
        "sdg $0; t $2; cx $0,$1; ry(0.25) $0;",
        1);
}

TEST_F(CompilerPipelineTest, MinimizeNativeTwoQubitCount) {
  const auto check = [](const char* gates, size_t width, size_t maxCZs,
                        std::optional<size_t> maxGates = std::nullopt) {
    SCOPED_TRACE(gates);
    auto source = QCProgram::fromOpenQASMString(
        std::string(R"(OPENQASM 3.0; include "stdgates.inc";)") + gates);
    MQT_ASSERT_SUCCESS(source);
    auto program = std::move(*source).intoQCO();
    ASSERT_TRUE(succeeded(program));
    auto reference = program->copy();
    using Capability = CompilerTarget::OperationCapability;
    const auto target = llvm::cantFail(CompilerTarget::create(
        width, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create("u", 1, 3)),
            llvm::cantFail(Capability::create("cz", 2, 0)),
            llvm::cantFail(Capability::create("gphase", 0, 1)),
        })));
    ASSERT_TRUE(succeeded(program->compileForTarget(
        TargetEnvironment(target, makePayloadSpecification()))));
    EXPECT_LE(program->inspect().numTwoQubitGates, maxCZs);
    if (maxGates) {
      EXPECT_LE(program->inspect().numGates, *maxGates);
    }
    expectFullUnitaryEqual(reference.module(), program->module(), width);
  };

  // Exposing the CH lets its two basis changes fuse with the outer H gates.
  check(R"(qubit[2] q;
    h q[0]; cx q[1],q[0]; rz(0) q[0]; cx q[1],q[0]; ch q[1],q[0]; h q[0];
  )",
        2, 1, 3);

  // Direct synthesis wins even when a gate precedes the control.
  check(R"(qubit[2] q;
    h q[0]; cy q[0],q[1]; ry(0) q[1]; cy q[0],q[1]; ch q[0],q[1];
  )",
        2, 1, 4);
  check(R"(qubit[2] q;
    cy q[0],q[1]; rz(0) q[1]; cy q[0],q[1]; cx q[0],q[1]; t q[0];
  )",
        2, 1, 4);

  // Keeping the run lets synthesis absorb the H into the controlled T.
  check(R"(qubit[2] q;
    h q[0]; cx q[1],q[0]; p(0) q[0]; cx q[1],q[0]; ctrl @ t q[1],q[0];
  )",
        2, 2, 7);

  // With shared parities, the same CY pair before CH favors the original run.
  check(R"(qubit[3] q;
    rzz(0.25) q[0],q[1]; rzz(0.25) q[1],q[2]; rzz(0.375) q[0],q[2];
    cy q[2],q[1]; rzz(0) q[2],q[1]; cy q[2],q[1]; ch q[2],q[1];
  )",
        3, 6, 17);

  // The outer CXs commute with the middle one. Resynthesizing the whole
  // phase network hides the pair and costs an extra CZ.
  check(R"(qubit[3] q;
    cx q[0],q[1]; cx q[2],q[1]; cx q[0],q[1];
    rz(0.375) q[2]; cx q[1],q[2];
    rz(0.29) q[1]; rz(0.375) q[2]; cx q[2],q[0];
  )",
        3, 3);

  // The shorter network saves a CZ even though it needs four CZ
  // layers instead of three and seven total layers instead of six.
  check(R"(qubit[4] q;
    cx q[0],q[1]; cx q[2],q[3]; cx q[0],q[3]; cx q[2],q[0]; cx q[3],q[1];
  )",
        4, 4);
}

TEST_F(CompilerPipelineTest, SimplifySeparatedRotations) {
  const auto checkTwoRotations = [](const std::string& sequence) {
    SCOPED_TRACE(sequence);
    auto source = QCProgram::fromOpenQASMString(
        R"(OPENQASM 3.0; include "stdgates.inc";)" + sequence);
    MQT_ASSERT_SUCCESS(source);
    auto program = std::move(*source).intoQCO();
    ASSERT_TRUE(mlir::succeeded(program));
    ASSERT_TRUE(mlir::succeeded(program->runPassPipeline("simplify-quantum")));
    ASSERT_TRUE(succeeded(verify(program->module())));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    size_t rotations = 0;
    program->module().walk([&](qco::RZOp) { ++rotations; });
    EXPECT_EQ(rotations, 2U);
  };

  // A local Z rotation separates two equal ZZZ terms. The final parity
  // is still in use, so the last CX has no matching partner.
  checkTwoRotations("cx $0,$1; cx $1,$2; rz(0.25) $2; cx $1,$2; cx $0,$1;"
                    "rz(0.375) $1; cx $0,$1; cx $1,$2; rz(0.25) $2;");

  // Both rotations must survive a semantic or numerical boundary.
  for (const auto* sequence : {
           "cx $0, $1; rz(0.13) $1; cx $0, $1; barrier $1;",
           "bit b; cx $0, $1; rz(0.13) $1; cx $0, $1; b = measure $1;",
           "input float[64] theta; cx $0, $1; rz(theta) $1; cx $0, $1; x $1;",
           "cx $0, $1; rz(1.0e16) $1; cx $0, $1; x $1;",
       }) {
    checkTwoRotations(std::string(sequence) +
                      "cx $0, $1; rz(0.25) $1; cx $0, $1;");
  }
}

TEST_F(CompilerPipelineTest,
       DynamicReinsertionReconcilesPermutationsBeforeMeasurement) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main(%index: index) -> !cbit.reg<2>
        attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
      %tensor = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
      %rest0, %q0 = qtensor.extract %tensor[%c0] : tensor<2x!qco.qubit>
      %rest1, %q1 = qtensor.extract %rest0[%c1] : tensor<2x!qco.qubit>
      %x = qco.x %q0 : !qco.qubit
      %s0, %s1 = qco.swap %x, %q1 : !qco.qubit, !qco.qubit
      %m0, %b0 = qco.measure %s0 : !qco.qubit
      cbit.store %b0, %bits[%c0] : !cbit.reg<2>
      %inserted0 = qtensor.insert %m0 into %rest1[%index]
          : tensor<2x!qco.qubit>
      %m1, %b1 = qco.measure %s1 : !qco.qubit
      cbit.store %b1, %bits[%c1] : !cbit.reg<2>
      %inserted1 = qtensor.insert %m1 into %inserted0[%c1]
          : tensor<2x!qco.qubit>
      qtensor.dealloc %inserted1 : tensor<2x!qco.qubit>
      return %bits : !cbit.reg<2>
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const auto payload = llvm::cantFail(payloadSpecificationForProgramFormat(
      QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE));
  ASSERT_TRUE(succeeded(
      program->synthesizeForTarget(TargetEnvironment(target, payload))));
  auto entry = mlir::mqt::getEntryPoint(program->module());
  Builder builder(program->module().getContext());
  const qco::DDArgumentBindings bindings{
      {entry.getArgument(0), builder.getIndexAttr(0)},
  };
  auto package = llvm::cantFail(dd::Package::create(2));
  const auto state = qco::simulateStatevector(entry, *package, bindings);
  ASSERT_TRUE(succeeded(state));
  package->decRef(*state);
  const auto counts = qco::sample(entry, 1, 42, bindings);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1U);
  EXPECT_EQ(counts->begin()->first, "10");
}

TEST_F(CompilerPipelineTest, TargetCompilationFusesRoutingSwaps) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  for (size_t basis = 0; basis < 8; ++basis) {
    SCOPED_TRACE(basis);
    auto ownedContext = createCompilerContext();
    auto moduleOp = QCOProgramBuilder::build(
        ownedContext.get(), [&](QCOProgramBuilder& builder) {
          auto bits = builder.allocClassicalBitRegister(3);
          SmallVector<Value> qubits;
          for (size_t i = 0; i < 3; ++i) {
            Value qubit = builder.allocQubit();
            qubits.push_back((basis & (size_t{1} << i)) != 0 ? builder.x(qubit)
                                                             : qubit);
          }
          std::tie(qubits[2], qubits[0]) = builder.cx(qubits[2], qubits[0]);
          std::tie(qubits[0], qubits[1]) = builder.cx(qubits[0], qubits[1]);
          std::tie(qubits[2], qubits[1]) = builder.cx(qubits[2], qubits[1]);
          for (size_t i = 0; i < 3; ++i) {
            std::tie(qubits[i], std::ignore) =
                builder.measure(qubits[i], bits, static_cast<int64_t>(i));
            builder.sink(qubits[i]);
          }
          return bits;
        });
    const auto expected =
        qco::sample(mlir::mqt::getEntryPoint(*moduleOp), 1, 42);
    ASSERT_TRUE(succeeded(expected));
    auto program = QCOProgram::fromModule(ownedContext, std::move(moduleOp));
    ASSERT_TRUE(mlir::succeeded(program));
    ASSERT_TRUE(mlir::succeeded(program->compileForTarget(
        TargetEnvironment(target, makePayloadSpecification()))));
    ASSERT_TRUE(succeeded(verify(program->module())));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    size_t entanglers = 0;
    program->module().walk([&](qco::UnitaryOpInterface unitary) {
      entanglers += unitary.isTwoQubit();
    });
    // Routing a triangle on a line needs a SWAP; fusion saves two CZ gates.
    EXPECT_LE(entanglers, 4);
    const auto actual =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 42);
    ASSERT_TRUE(succeeded(actual));
    EXPECT_EQ(*actual, *expected);
  }
}

TEST_F(CompilerPipelineTest, TargetCompilationInlinesReusableFunctions) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @flip(%q: !qco.qubit) -> !qco.qubit
        attributes {mqt.unitary} {
      %out = qco.x %q : !qco.qubit
      return %out : !qco.qubit
    }
    func.func @main() attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %out = qco.call @flip(%q) : (!qco.qubit) -> !qco.qubit
      qco.sink %out : !qco.qubit
      return
    }
  })mlir";

  DialectRegistry registry;
  registry.insert<mlir::mqt::MQTDialect, QCODialect, arith::ArithDialect,
                  func::FuncDialect>();
  auto ownedContext = std::make_shared<MLIRContext>(registry);
  ownedContext->loadAllAvailableDialects();
  auto moduleOp = parseSourceString<ModuleOp>(source, ownedContext.get());
  ASSERT_TRUE(moduleOp);
  auto program = QCOProgram::fromModule(ownedContext, std::move(moduleOp));
  ASSERT_TRUE(mlir::succeeded(program));

  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(TargetEnvironment(
      makeSparseUCZTarget(true), makePayloadSpecification()))));
  EXPECT_FALSE(program->module().lookupSymbol<func::FuncOp>("flip"));
  size_t calls = 0;
  program->module().walk([&](qco::CallOp) { ++calls; });
  EXPECT_EQ(calls, 0U);
  EXPECT_TRUE(verify(program->module()).succeeded());
}

TEST_F(CompilerPipelineTest, PreservePhasesExposedByInlining) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  const TargetEnvironment environment(target, makePayloadSpecification());
  // Check both the single-use path and a gate shared by two calls.
  for (const bool repeat : {false, true}) {
    SCOPED_TRACE(repeat);
    std::string source = R"(OPENQASM 3.0;
      include "stdgates.inc";
      gate pair a, b { gphase(0.17); h a; cx a, b; rz(0.3) b; }
      qubit[2] q;
      pair q[0], q[1];
    )";
    if (repeat) {
      source += "pair q[1], q[0];";
    }
    auto qc = QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(qc);
    auto input = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(input));
    auto reference = input->copy();
    ASSERT_TRUE(succeeded(reference.runPassPipeline("inline,symbol-dce")));
    for (const bool synthesisOnly : {false, true}) {
      SCOPED_TRACE(synthesisOnly);
      auto program = input->copy();
      ASSERT_TRUE(succeeded(synthesisOnly
                                ? program.synthesizeForTarget(environment)
                                : program.compileForTarget(environment)));
      expectFullUnitaryEqual(reference.module(), program.module(), 2);
    }
  }
}

TEST_F(CompilerPipelineTest, TargetCompilationInlinesBorrowedRegisters) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func private @flip(%q: memref<2x!qc.qubit>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      scf.for %i = %c0 to %c2 step %c1 {
        %element = memref.load %q[%i] : memref<2x!qc.qubit>
        qc.x %element : !qc.qubit
      }
      return
    }
    func.func @main() attributes {mqt.entry_point} {
      %q = memref.alloc() : memref<2x!qc.qubit>
      func.call @flip(%q) : (memref<2x!qc.qubit>) -> ()
      memref.dealloc %q : memref<2x!qc.qubit>
      return
    }
  })mlir";
  auto qcProgram = QCProgram::fromMLIRString(source.str());
  MQT_ASSERT_SUCCESS(qcProgram);
  auto adaptive = qcProgram->copy().intoQIR(QIRProfile::Adaptive);
  ASSERT_TRUE(succeeded(adaptive));
  EXPECT_TRUE(succeeded(verify(adaptive->module())));
  {
    std::string diagnostic;
    ScopedDiagnosticHandler handler(qcProgram->module().getContext(),
                                    [&](Diagnostic& error) {
                                      diagnostic += error.str();
                                      return success();
                                    });
    EXPECT_TRUE(failed(qcProgram->copy().intoQIR(QIRProfile::Base)));
    EXPECT_NE(diagnostic.find("quantum-register calls"), std::string::npos);
  }
  auto program = std::move(*qcProgram).intoQCO();
  ASSERT_TRUE(mlir::succeeded(program));
  ASSERT_TRUE(program->module().lookupSymbol<func::FuncOp>("flip"));
  auto reference = OwningOpRef<ModuleOp>(program->module().clone());
  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(TargetEnvironment(
      makeSparseUCZTarget(true), makePayloadSpecification()))));
  EXPECT_FALSE(program->module().lookupSymbol<func::FuncOp>("flip"));
  EXPECT_TRUE(verify(program->module()).succeeded());
  EXPECT_TRUE(qco::verifyLinearity(program->module()).succeeded());
  auto layout = mlir::mqt::QubitLayout::fromAttr(
      program->module()->getAttr("mqt.layout"),
      [&] { return program->module().emitError(); });
  ASSERT_TRUE(succeeded(layout));
  ASSERT_EQ(layout->inputCount, 2);
  ASSERT_TRUE(layout->sites);
  auto package = llvm::cantFail(dd::Package::create(0));
  const auto expectedDD =
      qco::buildFunctionality(mlir::mqt::getEntryPoint(*reference), *package);
  const auto actualDD = qco::buildFunctionality(
      mlir::mqt::getEntryPoint(program->module()), *package);
  ASSERT_TRUE(succeeded(expectedDD));
  ASSERT_TRUE(succeeded(actualDD));
  const auto expected = llvm::cantFail(dd::getMatrixEntries(*expectedDD, 2));
  const auto physicalIndex = [&](size_t basis, bool output) {
    size_t physical = 0;
    for (size_t qubit = 0; qubit < 2; ++qubit) {
      const auto initial = layout->initial[qubit];
      const auto position =
          output && layout->routing ? (*layout->routing)[initial] : initial;
      const auto site = (*layout->sites)[position];
      physical |= ((basis >> qubit) & 1U) << static_cast<size_t>(site);
    }
    return physical;
  };
  for (size_t row = 0; row < 4; ++row) {
    for (size_t column = 0; column < 4; ++column) {
      EXPECT_LE(
          std::abs(llvm::cantFail(dd::getValueByIndex(
                       *actualDD, package->qubits(), physicalIndex(row, true),
                       physicalIndex(column, false))) -
                   expected[(row * 4) + column]),
          1e-12);
    }
  }
  package->decRef(*expectedDD);
  package->decRef(*actualDD);
}

TEST_F(CompilerPipelineTest, TargetCompilationReusesUnchangedMeasurementRead) {
  // A partially written register keeps both conditions dependent on a read.
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c0[2];
creg c1[1];
h q[0];
measure q[0] -> c0[0];
if(c0==1) u1(pi/2) q[1];
h q[1];
measure q[1] -> c1[0];
if(c0==1) u1(pi/4) q[2];
)qasm";
  auto qc = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(program));
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("sx", 1, 0)),
          llvm::cantFail(Capability::create("x", 1, 0)),
          llvm::cantFail(Capability::create("rz", 1, 1)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));
  auto entry = mlir::mqt::getEntryPoint(program->module());
  auto branches = llvm::to_vector(entry.getOps<qco::IfOp>());
  ASSERT_EQ(branches.size(), 2);
  // Measuring c1 does not change c0, so both branches can share its read.
  EXPECT_EQ(branches[0].getCondition(), branches[1].getCondition());
}

TEST_F(CompilerPipelineTest, QCOProgramPreservesDDSIMControlledOperations) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.0;
include "stdgates.inc";
qubit[5] q;
x q[0];
x q[1];
ctrl(2) @ h q[0], q[1], q[2];
ctrl(2) @ rx(0.2) q[0], q[1], q[2];
ctrl @ rxx(0.3) q[0], q[3], q[4];
ctrl @ swap q[0], q[3], q[4];
ctrl @ rccx q[0], q[1], q[2], q[3];
ctrl(2) @ x q[0], q[1], q[4];
ctrl(2) @ p(0.4) q[0], q[1], q[4];
rccx q[0], q[1], q[2];
gphase(0.5);
)qasm";
  auto qc = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(qc);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));

  const auto device = llvm::cantFail(qdmi::openDDSIMDevice(5));
  const auto target = llvm::cantFail(compilerTargetFromDevice(device));
  ASSERT_TRUE(mlir::succeeded(qco->compileForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));

  auto compiled = qco->module();
  EXPECT_TRUE(verify(compiled).succeeded());

  llvm::StringMap<size_t> controlledOperations;
  size_t rccxOperations = 0;
  size_t globalPhases = 0;
  compiled.walk([&](Operation* operation) {
    if (auto controlled = dyn_cast<CtrlOp>(operation)) {
      auto body = mlir::mqt::getSoleBodyUnitary<UnitaryOpInterface>(
          *controlled.getBody());
      ASSERT_TRUE(body);
      ++controlledOperations[body.getBaseSymbol()];
    }
    rccxOperations += isa<RCCXOp>(operation);
    globalPhases += isa<GPhaseOp>(operation);
  });

  for (const auto* const name : {"h", "rx", "rxx", "swap", "rccx", "x", "p"}) {
    EXPECT_EQ(controlledOperations.lookup(name), 1U) << name;
  }
  EXPECT_EQ(controlledOperations.size(), 7U);
  EXPECT_EQ(rccxOperations, 2U);
  EXPECT_EQ(globalPhases, 1U);
}

TEST_F(CompilerPipelineTest, QCOProgramCompilesForOneWayEntangler) {
  constexpr llvm::StringLiteral source = R"qasm(OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
cx q[0], q[1];
cx q[1], q[0];
)qasm";
  auto qc = QCProgram::fromOpenQASMString(source.str());
  MQT_ASSERT_SUCCESS(qc);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));

  using OperationCapability = CompilerTarget::OperationCapability;
  using SiteId = CompilerTarget::SiteId;
  std::vector operations{
      llvm::cantFail(OperationCapability::create("measure", 1, 0)),
      llvm::cantFail(OperationCapability::create("u", 1, 3)),
      llvm::cantFail(OperationCapability::create(
          "cx", 2, 0,
          {llvm::cantFail(CompilerTarget::SiteTuple::create({0, 1}))})),
  };
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::fromCouplings({{0, 1}}),
      CompilerTarget::NativeOperations::fromOperations(operations)));

  ASSERT_TRUE(mlir::succeeded(qco->compileForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));
  auto compiled = qco->module();
  EXPECT_TRUE(verify(compiled).succeeded());

  llvm::DenseMap<Value, SiteId> sites;
  size_t numTwoQubitOperations = 0;
  for (Operation& operation :
       ::mlir::mqt::getEntryPoint(compiled).getFunctionBody().getOps()) {
    if (auto staticOp = dyn_cast<qco::StaticOp>(operation)) {
      sites.try_emplace(staticOp.getQubit(), staticOp.getIndex());
      continue;
    }
    auto unitary = dyn_cast<qco::UnitaryOpInterface>(operation);
    if (!unitary) {
      continue;
    }
    if (unitary.getNumQubits() == 2) {
      ++numTwoQubitOperations;
      const llvm::SmallVector<SiteId, 2> orderedSites{
          sites.at(unitary.getInputQubit(0)),
          sites.at(unitary.getInputQubit(1)),
      };
      EXPECT_TRUE(target.supports(&operation, orderedSites));
    }
    for (const auto [input, output] :
         llvm::zip_equal(unitary.getInputQubits(), unitary.getOutputQubits())) {
      sites.try_emplace(output, sites.at(input));
    }
  }
  EXPECT_GT(numTwoQubitOperations, 0U);
}

TEST_F(CompilerPipelineTest, QCOProgramCompilesDynamicRunForSupportedTargets) {
  constexpr llvm::StringLiteral source = R"mlir(module {
    func.func @main(%theta: f64 {mqt.input_name = "theta"}) attributes {mqt.entry_point} {
      %q0 = qco.alloc : !qco.qubit
      %q1 = qco.h %q0 : !qco.qubit
      %q2 = qco.rz(%theta) %q1 : !qco.qubit
      qco.sink %q2 : !qco.qubit
      return
    }
  })mlir";
  struct Case {
    const char* name;
    std::vector<NameAndCount> nativeGates;
    CompilerTarget::SingleQubitBasis resolvedBasis;
  };
  const std::vector cases{
      Case{
          .name = "u",
          .nativeGates = {{"u", 3}},
          .resolvedBasis = CompilerTarget::SingleQubitBasis::U,
      },
      Case{
          .name = "zsxx",
          .nativeGates = {{"x", 0}, {"sx", 0}, {"rz", 1}},
          .resolvedBasis = CompilerTarget::SingleQubitBasis::ZSXX,
      },
      Case{
          .name = "rx-rz",
          .nativeGates = {{"rx", 1}, {"rz", 1}},
          .resolvedBasis = CompilerTarget::SingleQubitBasis::ZXZ,
      },
      Case{
          .name = "rx-ry",
          .nativeGates = {{"rx", 1}, {"ry", 1}},
          .resolvedBasis = CompilerTarget::SingleQubitBasis::XYX,
      },
      Case{
          .name = "ry-rz",
          .nativeGates = {{"ry", 1}, {"rz", 1}},
          .resolvedBasis = CompilerTarget::SingleQubitBasis::ZYZ,
      },
      Case{
          .name = "rx-p",
          .nativeGates = {{"rx", 1}, {"phaseshift", 1}},
          .resolvedBasis = CompilerTarget::SingleQubitBasis::ZXZ,
      },
      Case{
          .name = "ry-p",
          .nativeGates = {{"ry", 1}, {"phaseshift", 1}},
          .resolvedBasis = CompilerTarget::SingleQubitBasis::ZYZ,
      },
      Case{
          .name = "v-p",
          .nativeGates = {{"v", 0}, {"phaseshift", 1}},
          .resolvedBasis = CompilerTarget::SingleQubitBasis::ZSXX,
      },
      Case{
          .name = "r",
          .nativeGates = {{"r", 2}},
          .resolvedBasis = CompilerTarget::SingleQubitBasis::R,
      },
  };

  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.name);
    using OperationCapability = CompilerTarget::OperationCapability;
    std::vector operations{
        llvm::cantFail(OperationCapability::create("measure", 1, 0)),
        llvm::cantFail(OperationCapability::create("gphase", 0, 1)),
    };
    for (const auto& [name, parameters] : testCase.nativeGates) {
      operations.emplace_back(llvm::cantFail(
          OperationCapability::create(name.str(), 1, parameters)));
    }
    const auto target = llvm::cantFail(CompilerTarget::create(
        1, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations(operations)));
    auto program = QCOProgram::fromMLIRString(source);
    MQT_ASSERT_SUCCESS(program);
    ASSERT_TRUE(target.synthesisBasis());
    ASSERT_EQ(target.synthesisBasis()->singleQubit, testCase.resolvedBasis);
    ASSERT_TRUE(mlir::succeeded(program->compileForTarget(
        TargetEnvironment(target, makePayloadSpecification()))));

    auto compiled = program->module();
    EXPECT_TRUE(verify(compiled).succeeded());

    size_t gateCount = 0;
    compiled.walk([&](UnitaryOpInterface unitary) {
      EXPECT_TRUE(target.supports(unitary.getOperation()));
      gateCount += unitary.isSingleQubit();
    });
    EXPECT_GT(gateCount, 0U);
    EXPECT_LE(gateCount,
              testCase.resolvedBasis == CompilerTarget::SingleQubitBasis::U ? 1U
              : target.synthesisBasis()->phaseRotation &&
                      testCase.resolvedBasis ==
                          CompilerTarget::SingleQubitBasis::ZSXX
                  ? 5U
                  : 3U);

    auto main = compiled.lookupSymbol<func::FuncOp>("main");
    ASSERT_TRUE(main);
    ASSERT_EQ(main.getNumArguments(), 1U);
    EXPECT_FALSE(main.getArgument(0).use_empty());
    for (const double angle : {0.0, 0.37, -2.0 * std::numbers::pi, 1.0e5}) {
      SCOPED_TRACE(angle);
      auto bound = OwningOpRef<ModuleOp>(compiled.clone());
      auto function = bound->lookupSymbol<func::FuncOp>("main");
      OpBuilder builder(function);
      builder.setInsertionPointToStart(&function.getBody().front());
      function.getArgument(0).replaceAllUsesWith(arith::ConstantOp::create(
          builder, function.getLoc(), builder.getF64FloatAttr(angle)));
      PassManager folding(context.get());
      folding.addPass(createCanonicalizerPass());
      ASSERT_TRUE(succeeded(folding.run(*bound)));
      auto reference = QCOProgramBuilder::build(
          context.get(), [angle](QCOProgramBuilder& b) {
            auto qubit = b.rz(angle, b.h(b.staticQubit(0)));
            b.sink(qubit);
            return SmallVector<Value>{};
          });
      expectFullUnitaryEqual(*reference, *bound, 1);
    }
  }
}

TEST_F(CompilerPipelineTest, QCOProgramMergesDynamicRunInNativeCtrlBody) {
  for (const auto* body : {
           R"mlir(%h = qco.h %arg : !qco.qubit
                  %rz = qco.rz(%theta) %h : !qco.qubit)mlir",
           R"mlir(%u = qco.u(%theta, %theta, %theta) %arg : !qco.qubit
                  %rz = qco.u(%theta, %theta, %theta) %u : !qco.qubit)mlir",
       }) {
    SCOPED_TRACE(body);
    const auto source = std::string(R"mlir(module {
    func.func @main(%theta: f64 {mqt.input_name = "theta"}) attributes {mqt.entry_point} {
      %q0 = qco.alloc : !qco.qubit
      %q1 = qco.alloc : !qco.qubit
      %control, %target = qco.ctrl(%q0) targets(%arg = %q1) {
  )mlir") + body + R"mlir(
        qco.yield %rz : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      qco.sink %control : !qco.qubit
      qco.sink %target : !qco.qubit
      return
    }
  })mlir";
    using OperationCapability = CompilerTarget::OperationCapability;
    std::vector operations{
        llvm::cantFail(OperationCapability::create("measure", 1, 0)),
        llvm::cantFail(OperationCapability::create("x", 1, 0)),
        llvm::cantFail(OperationCapability::create("sx", 1, 0)),
        llvm::cantFail(OperationCapability::create("rz", 1, 1)),
        llvm::cantFail(OperationCapability::create("cz", 2, 0)),
        llvm::cantFail(OperationCapability::create(
            "u", OperationCapability::Arity::variadic(1), 3)),
    };
    const auto target = llvm::cantFail(CompilerTarget::create(
        2, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations(operations)));
    ASSERT_TRUE(target.synthesisBasis());
    ASSERT_EQ(target.synthesisBasis()->singleQubit,
              CompilerTarget::SingleQubitBasis::U);

    auto program = QCOProgram::fromMLIRString(source);
    MQT_ASSERT_SUCCESS(program);
    ASSERT_TRUE(mlir::succeeded(program->compileForTarget(
        TargetEnvironment(target, makePayloadSpecification()))));

    auto compiled = program->module();
    EXPECT_TRUE(verify(compiled).succeeded());

    CtrlOp ctrl;
    compiled.walk([&](CtrlOp op) { ctrl = op; });
    ASSERT_TRUE(ctrl);
    EXPECT_TRUE(isa_and_nonnull<UOp>(
        mlir::mqt::getSoleBodyUnitary<UnitaryOpInterface>(*ctrl.getBody())
            .getOperation()));

    auto main = compiled.lookupSymbol<func::FuncOp>("main");
    ASSERT_TRUE(main);
    ASSERT_EQ(main.getNumArguments(), 1U);
    EXPECT_FALSE(main.getArgument(0).use_empty());
  }
}

TEST_F(CompilerPipelineTest,
       SqrtISwapCompilationDoesNotIncreaseNativeGateCount) {
  auto moduleOp =
      QCOProgramBuilder::build(context.get(), [](QCOProgramBuilder& builder) {
        auto q0 = builder.staticQubit(0);
        auto q1 = builder.staticQubit(1);
        for (int k = 1; k <= 4; ++k) {
          std::tie(q0, q1) =
              builder.xx_plus_yy(-std::numbers::pi / 2., 0., q0, q1);
          q0 = builder.rx(.41 * k, q0);
          q1 = builder.ry(.17 * k, q1);
          q0 = builder.rz(.32 * k, q0);
          q1 = builder.rz(.23 * k, q1);
        }
        return SmallVector<Value>{};
      });
  ASSERT_TRUE(moduleOp);
  auto program = QCOProgram::fromModule(context, std::move(moduleOp));
  ASSERT_TRUE(mlir::succeeded(program));
  using OperationCapability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(OperationCapability::create("measure", 1, 0)),
          llvm::cantFail(OperationCapability::create("u", 1, 3)),
          llvm::cantFail(OperationCapability::create("gphase", 0, 1)),
          llvm::cantFail(OperationCapability::create("sqrt_iswap", 2, 0)),
      })));
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::OpenQASM3)));
  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(environment)));
  ASSERT_TRUE(succeeded(verify(program->module())));
  size_t count = 0;
  program->module().walk([&](mlir::qco::XXPlusYYOp) { ++count; });
  EXPECT_GT(count, 0U);
  EXPECT_LE(count, 4U);
  auto qc = std::move(*program).intoQC();
  MQT_ASSERT_SUCCESS(qc);
  attachTargetEnvironment(qc->module(), environment);
  auto output = std::move(*qc).intoOpenQASM3();
  MQT_ASSERT_SUCCESS(output);
  EXPECT_EQ(StringRef(output->source).count("sqrt_iswap "), count);
}

// Test: target compilation retains unobserved quantum operations.
TEST_F(CompilerPipelineTest, QCOProgramPreservesUnobservedQuantumOperations) {
  constexpr llvm::StringLiteral source = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
h q[0];
reset q[0];
h q[1];
)";
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));

  auto qc = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(program));
  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));
  auto moduleOp = program->module();
  EXPECT_TRUE(verify(moduleOp).succeeded());

  size_t unitaryOperations = 0;
  size_t resets = 0;
  size_t staticQubits = 0;
  moduleOp->walk([&](Operation* operation) {
    unitaryOperations += isa<UnitaryOpInterface>(operation);
    resets += isa<ResetOp>(operation);
    staticQubits += isa<StaticOp>(operation);
  });
  EXPECT_EQ(unitaryOperations, 2U);
  EXPECT_EQ(resets, 1U);
  EXPECT_EQ(staticQubits, 2U);
}

TEST_F(CompilerPipelineTest, GateSetSynthesisPreservesOwnedWireOrder) {
  const auto gates = CompilerTarget::NativeOperations::unrestricted();
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM3));
  const TargetEnvironment environment(
      llvm::cantFail(CompilerTarget::forGateSet(gates)), payload);
  auto source = QCProgram::fromOpenQASMString(
      "OPENQASM 3.1; include \"stdgates.inc\"; qubit[4] q; "
      "x q[2]; h q[0]; swap q[0], q[2];");
  MQT_ASSERT_SUCCESS(source);
  auto expected = source->copy().intoQCO();
  ASSERT_TRUE(succeeded(expected));
  auto compiled = runDefaultPipeline(std::move(*source),
                                     ProgramFormat::QCOOptimized, environment);
  MQT_ASSERT_SUCCESS(compiled);
  auto& actual = std::get<QCOProgram>(*compiled);
  EXPECT_EQ(actual.inspect().numQubits, 4);
  EXPECT_TRUE(actual.inspect().staticQubits.empty());
  EXPECT_FALSE(actual.module()->hasAttr("mqt.layout"));
  EXPECT_TRUE(succeeded(verify(actual.module())));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(actual.module())));
  expectFullUnitaryEqual(expected->module(), actual.module(), 4);
  auto repeated = runDefaultPipeline(std::move(actual),
                                     ProgramFormat::QCOOptimized, environment);
  MQT_ASSERT_SUCCESS(repeated);
  auto& again = std::get<QCOProgram>(*repeated);
  EXPECT_TRUE(succeeded(again.cleanup()));
  EXPECT_EQ(again.inspect().numQubits, 4);
  expectFullUnitaryEqual(expected->module(), again.module(), 4);

  auto fresh = QCOProgram::fromMLIRString(R"mlir(module {
    func.func private @prepare() -> !qco.qubit
    func.func @main() attributes {mqt.entry_point} {
      %q = func.call @prepare() : () -> !qco.qubit
      %idle = func.call @prepare() : () -> !qco.qubit
      qco.sink %idle : !qco.qubit
      %prepared = qco.x %q : !qco.qubit
      %reg = qtensor.from_elements %prepared : tensor<1x!qco.qubit>
      qtensor.dealloc %reg : tensor<1x!qco.qubit>
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(fresh);
  attachTargetEnvironment(fresh->module(), environment);
  auto qc = std::move(*fresh).intoQC();
  ASSERT_TRUE(succeeded(qc));
  EXPECT_EQ(qc->operationCounts().at("qc.dealloc"), 2U);
  auto restored = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(restored));
  EXPECT_TRUE(succeeded(qco::verifyLinearity(restored->module())));
}

} // namespace mqt::test::compiler::gate_compilation
