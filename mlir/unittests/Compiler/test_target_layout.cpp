/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Compiler/CompilationOptions.h"
#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetCompilation.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Compiler/Verification.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QCO/Utils/Verification.h"
#include "mqt/Dialect/QCO/Utils/VerificationTypes.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/Passes.h"
#include "mqt/Support/RandomSeed.h"

#include "CompilerPipelineTest.h"
#include "QCOProgramBuilder.h"
#include "VerificationTest.h"
#include "qasm_programs.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mqt::test::compiler::target_layout {

using namespace mlir;
using namespace mlir::qco;

[[nodiscard]] static std::string makeAdjacentSwapChain(const size_t qubits) {
  std::string gates;
  llvm::raw_string_ostream stream(gates);
  for (size_t qubit = 0; qubit < qubits; ++qubit) {
    const auto wire = "q[" + std::to_string(qubit) + "]";
    stream << "h " << wire << "; rz("
           << std::to_string(0.017 * static_cast<double>(qubit + 1)) << ") "
           << wire << ";";
  }
  for (size_t round = 0; round < 8; ++round) {
    for (size_t qubit = 0; qubit + 1 < qubits; ++qubit) {
      const auto first = "q[" + std::to_string(qubit) + "]";
      const auto pair = first + ", q[" + std::to_string(qubit + 1) + "]";
      stream << "swap " << pair << "; cx " << pair << "; rz("
             << std::to_string(0.11 + 0.013 * static_cast<double>(round))
             << ") " << first << ";";
    }
  }
  return gates;
}

TEST_F(CompilerPipelineTest, TargetPipelineForwardsMappingControls) {
  EXPECT_EQ(MappingOptions{}.iterations, 2U);
  const TargetEnvironment environment(makeSparseUCZTarget(true),
                                      makePayloadSpecification());
  for (const auto& options : {
           MappingOptions{},
           MappingOptions{
               .trials = 3,
               .iterations = 1,
               .lookahead = 0,
           },
       }) {
    auto qc = QCProgram::fromOpenQASMString(
        R"(OPENQASM 3; include "stdgates.inc"; qubit[2] q; cx q[0], q[1];)");
    MQT_ASSERT_SUCCESS(qc);
    auto input = std::move(*qc).intoQCO();
    ASSERT_TRUE(succeeded(input));
    auto moduleOp = input->module();
    attachTargetEnvironment(moduleOp, environment);
    struct ObserveMapping final : PassInstrumentation {
      std::string pipeline;
      void runBeforePass(Pass* pass, Operation*) override {
        if (pass->getArgument() == "place-and-route") {
          llvm::raw_string_ostream stream(pipeline);
          pass->printAsTextualPipeline(stream);
        }
      }
    };
    PassManager pm(moduleOp.getContext());
    auto observer = std::make_unique<ObserveMapping>();
    const auto& pipeline = observer->pipeline;
    pm.addInstrumentation(std::move(observer));
    pm.addPass(createCompileForTargetPass(options));
    ASSERT_TRUE(succeeded(pm.run(moduleOp)));
    EXPECT_NE(
        pipeline.find("ntrials=" + std::to_string(options.trials.value_or(
                                       qco::MappingPassOptions{}.ntrials))),
        std::string::npos);
    EXPECT_NE(
        pipeline.find("niterations=" + std::to_string(options.iterations)),
        std::string::npos);
    EXPECT_NE(pipeline.find("nlookahead=" + std::to_string(options.lookahead)),
              std::string::npos);
  }
}

TEST_F(CompilerPipelineTest, TargetPipelineOverridesStoredSeed) {
  auto qc = QCProgram::fromOpenQASMString(R"(OPENQASM 3.0;
include "stdgates.inc";
qubit[6] q;
bit[6] c;
h q;
cx q[4], q[0];
cx q[2], q[0];
cx q[3], q[4];
cx q[1], q[3];
cx q[1], q[3];
cx q[4], q[3];
cx q[1], q[3];
cx q[3], q[1];
cx q[0], q[1];
cx q[4], q[3];
cx q[5], q[2];
cx q[3], q[5];
cx q[3], q[2];
cx q[0], q[2];
cx q[0], q[1];
cx q[5], q[3];
cx q[3], q[5];
cx q[3], q[5];
cx q[4], q[5];
cx q[1], q[0];
cx q[1], q[5];
cx q[0], q[4];
cx q[2], q[1];
cx q[1], q[5];
c = measure q;
)");
  MQT_ASSERT_SUCCESS(qc);
  auto input = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(input));
  const auto target = llvm::cantFail(
      CompilerTarget::create(6,
                             CompilerTarget::Connectivity::fromCouplings(
                                 {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}),
                             CompilerTarget::NativeOperations::unrestricted()));
  const TargetEnvironment environment(target, makePayloadSpecification());
  for (const auto seed : {7ULL, 99ULL}) {
    SCOPED_TRACE(seed);
    const CompilationOptions options{.seed = seed, .mapping = {.trials = 2}};
    auto expected = input->copy();
    ASSERT_TRUE(succeeded(expected.compileForTarget(environment, options)));
    auto program = input->copy();
    auto moduleOp = program.module();
    const auto previousSeed =
        Builder(moduleOp.getContext()).getI64IntegerAttr(99);
    moduleOp->setAttr(COMPILATION_SEED_ATTR, previousSeed);
    attachTargetEnvironment(moduleOp, environment);
    PassManager pm(moduleOp.getContext());
    pm.addPass(createCompileForTargetPass(options.mapping));
    ASSERT_TRUE(succeeded(runWithCompilationOptions(pm, moduleOp, options)));
    EXPECT_EQ(moduleOp->getAttr(COMPILATION_SEED_ATTR), previousSeed);
    moduleOp->removeAttr(COMPILATION_SEED_ATTR);
    EXPECT_EQ(program.str(), expected.str());
  }
}

TEST_F(CompilerPipelineTest, ElidesTensorBackedSwapsBeforeFusionAndRouting) {
  for (const auto& [gates, expectedTwoQubitGates, expectedBits] : {
           std::tuple{R"qasm(x q[0];
             swap q[0], q[1]; swap q[1], q[2]; swap q[0], q[1];)qasm",
                      0U, "100"},
           std::tuple{R"qasm(x q[0];
             cx q[0], q[1]; cx q[1], q[0]; cx q[0], q[1];
             cx q[1], q[2]; cx q[2], q[1]; cx q[1], q[2];)qasm",
                      0U, "100"},
           // A three-cycle followed by a CY. Only the CY must remain.
           // The inverse cycle would move the marked input to q[1].
           std::tuple{R"qasm(x q[0];
             cx q[0], q[1]; cx q[1], q[0]; cx q[2], q[1];
             cx q[0], q[1]; cx q[1], q[2]; cx q[2], q[1]; cy q[0], q[2];)qasm",
                      1U, "100"},
           std::tuple{R"qasm(x q[1];
             cx q[0], q[1]; rz(0.13) q[0];
             cx q[0], q[1]; rz(0.27) q[0];
             cx q[0], q[1]; swap q[0], q[1];)qasm",
                      1U, "001"},
       }) {
    SCOPED_TRACE(gates);
    auto qc = QCProgram::fromOpenQASMString(
        std::string(R"qasm(OPENQASM 3.0; include "stdgates.inc";
          qubit[3] q; bit[3] c;)qasm") +
        gates + "c = measure q;");
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(program));
    ASSERT_TRUE(mlir::succeeded(program->compileForTarget(TargetEnvironment(
        makeSparseUCZTarget(true), makePayloadSpecification()))));
    EXPECT_EQ(program->inspect().numTwoQubitGates, expectedTwoQubitGates);
    const auto counts =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 42);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 1U);
    EXPECT_EQ(counts->begin()->first, expectedBits);
  }
}

TEST_F(CompilerPipelineTest, FoldsRepeatedTensorAccessBeforePlacement) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %size = arith.constant 2 : index
      %t = qtensor.alloc(%size) : tensor<2x!qco.qubit>
      %r, %a = qtensor.extract %t[%zero] : tensor<2x!qco.qubit>
      %b = qco.h %a : !qco.qubit
      %u = qtensor.insert %b into %r[%zero] : tensor<2x!qco.qubit>
      %s, %c = qtensor.extract %u[%zero] : tensor<2x!qco.qubit>
      %d = qco.h %c : !qco.qubit
      %v = qtensor.insert %d into %s[%zero] : tensor<2x!qco.qubit>
      qtensor.dealloc %v : tensor<2x!qco.qubit>
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  ASSERT_TRUE(succeeded(program->compileForTarget(TargetEnvironment(
      makeSparseUCZTarget(false), makePayloadSpecification()))));
  EXPECT_EQ(program->inspect().numGates, 0U);
}

TEST_F(CompilerPipelineTest, ElidesDecomposedSwapsAroundAnInteraction) {
  const auto target = llvm::cantFail(
      CompilerTarget::create(3, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::fromOperations(
                                 makeSparseUCZTarget(true).operations())));
  for (const auto* middle :
       {"cx q[1], q[0];", "h q[1]; h q[0]; cx q[0], q[1]; h q[0]; h q[1];"}) {
    SCOPED_TRACE(middle);
    const auto swap =
        (llvm::Twine("cx q[0], q[1];") + middle + "cx q[0], q[1];").str();
    auto qc = QCProgram::fromOpenQASMString(
        (llvm::Twine("OPENQASM 3.0; include \"stdgates.inc\"; qubit[3] q; "
                     "bit[3] c; x q[2];") +
         swap + "cx q[2], q[1];" + swap + "c = measure q;")
            .str());
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    ASSERT_TRUE(succeeded(program));
    // Check the boundary before later passes can resynthesize the network.
    auto sparse = program->copy();
    const TargetEnvironment line(makeSparseUCZTarget(true),
                                 makePayloadSpecification());
    ASSERT_TRUE(succeeded(sparse.runPassPipeline(
        "mqt-target-prepare,elide-permutations{terminal-only=true}", {}, &line,
        true)));
    EXPECT_EQ(sparse.inspect().numTwoQubitGates, 4U);

    ASSERT_TRUE(succeeded(program->compileForTarget(
        TargetEnvironment(target, makePayloadSpecification()))));
    EXPECT_EQ(program->inspect().numTwoQubitGates, 1U);
    const auto counts =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 42);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 1U);
    EXPECT_EQ(counts->begin()->first, "101");
  }
}

TEST_F(CompilerPipelineTest, ElidesSwapsOnCalibratedPairs) {
  using Capability = CompilerTarget::OperationCapability;
  using Tuple = CompilerTarget::SiteTuple;
  // All sites support local gates. Only two of the three links have a CZ,
  // each reported in one operand order. The intermediate SWAP leaves a
  // path on the three wires. The final CX triple exchanges two outputs.
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}, {0, 2}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(
              Capability::create("cz", 2, 0,
                                 {
                                     llvm::cantFail(Tuple::create({1, 0})),
                                     llvm::cantFail(Tuple::create({1, 2})),
                                 })),
          llvm::cantFail(Capability::create("measure", 1, 0)),
      })));
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit[3] q; bit[3] c; "
      "h q[0]; cx q[0], q[2]; swap q[0], q[1]; x q[0]; cx q[0], q[2]; "
      "cx q[1], q[2]; cx q[2], q[1]; cx q[1], q[2]; barrier q; c = measure q;");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(program));
  ASSERT_TRUE(succeeded(program->compileForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));
  EXPECT_EQ(program->inspect().numTwoQubitGates, 2U);
  const auto counts =
      qco::sample(mlir::mqt::getEntryPoint(program->module()), 64, 42);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->size(), 2U);
  EXPECT_TRUE(counts->contains("011"));
  EXPECT_TRUE(counts->contains("101"));
}

TEST_F(CompilerPipelineTest, KeepsDecomposedSwapBeforeSiteSpecificReset) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create(
              "reset", 1, 0,
              {llvm::cantFail(CompilerTarget::SiteTuple::create({0}))})),
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3.0; include \"stdgates.inc\"; qubit[2] q; bit c; "
      "x q[0]; cx q[0], q[1]; cx q[1], q[0]; cx q[0], q[1]; "
      "reset q[0]; c = measure q[1];");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(program));
  const TargetEnvironment environment(target, makePayloadSpecification());
  // Eliding the exchange would move the reset to an unsupported site.
  auto prepared = program->copy();
  ASSERT_TRUE(succeeded(prepared.runPassPipeline(
      "mqt-target-prepare,elide-permutations", {}, &environment, true)));
  EXPECT_EQ(prepared.inspect().numTwoQubitGates, 3U);

  ASSERT_TRUE(succeeded(program->compileForTarget(environment)));
  const auto counts =
      qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 42);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1U);
  EXPECT_EQ(counts->begin()->first, "1");
}

static void checkPlacedUnitary(ModuleOp before, ModuleOp after,
                               const mlir::mqt::QubitLayout& layout);

TEST_F(CompilerPipelineTest, ChoosesCNOTPhaseNetworkAfterNativeLowering) {
  using Capability = CompilerTarget::OperationCapability;
  const TargetEnvironment environment(
      llvm::cantFail(CompilerTarget::create(
          3, CompilerTarget::Connectivity::fromCouplings({{0, 2}, {1, 2}}),
          CompilerTarget::NativeOperations::fromOperations({
              llvm::cantFail(Capability::create("u", 1, 3)),
              llvm::cantFail(Capability::create("cz", 2, 0)),
              llvm::cantFail(Capability::create("gphase", 0, 1)),
          }))),
      makePayloadSpecification());
  const CompilationOptions options{.seed = 11, .mapping = {.trials = 1}};
  for (const auto& [gates, takeCandidate] : {
           // Shared parity computations save four CZs on the line.
           std::pair{R"qasm(
             cx q[0], q[2]; rz(0.1) q[2]; cx q[0], q[2];
             cx q[1], q[2]; rz(0.2) q[2]; cx q[1], q[2];
             cx q[0], q[2]; cx q[1], q[2]; rz(0.3) q[2];
             cx q[1], q[2]; cx q[0], q[2];)qasm",
                     true},
           // Fewer logical CNOTs need more CZs after routing.
           std::pair{R"qasm(
             cx q[2], q[1]; rz(0.1) q[1]; cx q[0], q[2]; rz(0.2) q[2];
             cx q[1], q[2]; rz(0.3) q[2]; cx q[0], q[2]; rz(0.4) q[2];
             cx q[2], q[0]; rz(0.5) q[0]; cx q[2], q[0]; rz(0.6) q[0];
             cx q[1], q[2]; rz(0.7) q[2]; cx q[0], q[2]; rz(0.8) q[2];
             cx q[0], q[2]; rz(0.9) q[2];)qasm",
                     false},
           // One fewer CZ costs three extra single-qubit gates.
           std::pair{R"qasm(
             cx q[2], q[0]; rz(0.1) q[0]; cx q[1], q[2]; rz(0.2) q[2];
             cx q[2], q[0]; rz(0.3) q[0]; cx q[2], q[1]; rz(0.4) q[1];
             cx q[2], q[1]; rz(0.5) q[1]; cx q[2], q[0]; rz(0.6) q[0];
             cx q[1], q[2]; rz(0.7) q[2]; cx q[2], q[0]; rz(0.8) q[0];)qasm",
                     true},
       }) {
    SCOPED_TRACE(gates);
    auto qc = QCProgram::fromOpenQASMString(
        std::string(
            R"qasm(OPENQASM 3.0; include "stdgates.inc"; qubit[3] q;)qasm") +
        gates);
    MQT_ASSERT_SUCCESS(qc);
    auto input = std::move(*qc).intoQCO();
    ASSERT_TRUE(succeeded(input));
    auto ordinary = input->copy();
    auto candidate = input->copy();
    ASSERT_TRUE(succeeded(candidate.runPassPipeline("mqt-qco-default")));
    ASSERT_LT(candidate.inspect().numTwoQubitGates,
              ordinary.inspect().numTwoQubitGates);
    if (takeCandidate) {
      auto unplaced = input->copy();
      const TargetEnvironment gateSet(
          llvm::cantFail(CompilerTarget::forGateSet(
              CompilerTarget::NativeOperations::fromOperations(
                  environment.target().operations()))),
          makePayloadSpecification());
      ASSERT_TRUE(succeeded(unplaced.compileForTarget(gateSet, options)));
      EXPECT_EQ(unplaced.inspect().numTwoQubitGates,
                candidate.inspect().numTwoQubitGates);
      EXPECT_FALSE(unplaced.module()->hasAttr("mqt.layout"));
    }
    // Force both alternatives through the single-path lowering recipe.
    for (auto* program : {&ordinary, &candidate}) {
      PassManager pm(program->module().getContext());
      attachTargetEnvironment(program->module(), environment);
      pm.addPass(createLowerForTargetPass(options.mapping));
      ASSERT_TRUE(
          succeeded(runWithCompilationOptions(pm, program->module(), options)));
    }
    const auto& better = takeCandidate ? candidate : ordinary;
    const auto& worse = takeCandidate ? ordinary : candidate;
    ASSERT_LT(better.inspect().numTwoQubitGates,
              worse.inspect().numTwoQubitGates);
    auto compiled = input->copy();
    ASSERT_TRUE(succeeded(compiled.compileForTarget(environment, options)));
    EXPECT_LE(compiled.inspect().numTwoQubitGates,
              better.inspect().numTwoQubitGates);
    auto layout = mlir::mqt::QubitLayout::fromAttr(
        compiled.module()->getAttr("mqt.layout"),
        [&] { return compiled.module().emitError(); });
    ASSERT_TRUE(succeeded(layout));
    checkPlacedUnitary(input->module(), compiled.module(), *layout);
  }
}

// Follow the native gates on each wire, counting controlled gates once.
static size_t nativeDepth(ModuleOp moduleOp, bool twoQubitOnly) {
  llvm::DenseMap<Value, size_t> levels;
  size_t depth = 0;
  for (auto& op : mlir::mqt::getEntryPoint(moduleOp).front()) {
    if (!isa<UnitaryOpInterface, BarrierOp>(op)) {
      continue;
    }
    auto gate = cast<WireOpInterface>(op);
    auto inputs = gate.getInputQubits();
    size_t level = 0;
    for (auto input : inputs) {
      level = std::max(level, levels.lookup(input));
    }
    if (!isa<BarrierOp>(op) && !inputs.empty() &&
        (!twoQubitOnly || inputs.size() == 2)) {
      depth = std::max(depth, ++level);
    }
    for (auto output : gate.getOutputQubits()) {
      levels[output] = level;
    }
  }
  return depth;
}

TEST_F(CompilerPipelineTest, PrepareStateBeforeBranch) {
  auto input = QCProgram::fromOpenQASMString(R"(
    OPENQASM 3; include "stdgates.inc";
    qubit a; qubit b; bit flag; bit out;
    h b; flag = measure b;
    U(pi/2, 0, 0.7) a;
    U(pi/2, 0, 0.7) b;
    if (flag) { ry(pi/2) a; ry(pi/2) b; }
    else { ry(-pi/2) a; ry(-pi/2) b; }
    out = measure a; flag = measure b;
  )");
  MQT_ASSERT_SUCCESS(input);
  const auto check = [&](const CompilerTarget& target, size_t maxGates) {
    const TargetEnvironment environment(
        target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                    ProgramFormat::QIRAdaptive)));
    auto compiled = runDefaultPipeline(
        input->copy(), ProgramFormat::QCOOptimized, environment);
    MQT_ASSERT_SUCCESS(compiled);
    auto& program = std::get<QCOProgram>(*compiled);
    EXPECT_LE(program.inspect().numGates, maxGates);
    // The branch copies the original measurement to a and returns b to zero.
    auto counts =
        qco::sample(mlir::mqt::getEntryPoint(program.module()), 64, 42);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(counts->size(), 2U);
    EXPECT_TRUE(counts->contains("00"));
    EXPECT_TRUE(counts->contains("10"));
  };
  check(makeCZTarget({{"prx", 2}}), 10);
  check(makeCZTarget({{"sx", 0}, {"rz", 1}}), 20);
}

TEST_F(CompilerPipelineTest, FuseControlPhaseBeforeReadout) {
  const TargetEnvironment environment(makeCZTarget({{"sx", 0}, {"rz", 1}}),
                                      makePayloadSpecification());
  // The target still changes basis after the second CX. The control phase
  // can participate in synthesis without adding a layer at readout.
  auto qc = QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0;
    include "stdgates.inc";
    qubit[2] q;
    bit[2] c;
    cx q[1], q[0]; h q[1]; cx q[0], q[1];
    t q[0]; ry(0.2) q[1];
    c = measure q;
  )");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  MQT_ASSERT_SUCCESS(program);
  ASSERT_TRUE(
      succeeded(program->compileForTarget(environment, {.verify = true})));
  EXPECT_LE(program->inspect().numTwoQubitGates, 1U);
  EXPECT_LE(nativeDepth(program->module(), /*twoQubitOnly=*/false), 6U);
}

static void checkNativeCircuit(StringRef source,
                               const TargetEnvironment& environment,
                               const CompilationOptions& options,
                               size_t maxGates, size_t maxDepth,
                               bool twoQubitOnly = true) {
  auto qc = QCProgram::fromOpenQASMString(source);
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  MQT_ASSERT_SUCCESS(program);
  auto expected = program->copy();
  ASSERT_TRUE(succeeded(program->compileForTarget(environment, options)));
  EXPECT_LE(program->inspect().numTwoQubitGates, maxGates);
  EXPECT_LE(nativeDepth(program->module(), twoQubitOnly), maxDepth);
  auto layout = mlir::mqt::QubitLayout::fromAttr(
      program->module()->getAttr("mqt.layout"),
      [&] { return program->module().emitError(); });
  ASSERT_TRUE(succeeded(layout));
  ASSERT_EQ(layout->initial.size(), environment.target().numSites());
  for (const auto& name : expected.parameters()) {
    ASSERT_TRUE(succeeded(expected.bindParameters({{name, -0.37}})));
    ASSERT_TRUE(succeeded(program->bindParameters({{name, -0.37}})));
  }
  checkPlacedUnitary(expected.module(), program->module(), *layout);
}

TEST_F(CompilerPipelineTest, ReusesHelperScratchAcrossIterations) {
  // Eleven calls must fit on two sites. A dirty scratch would flip the
  // target only six times if it were reused without resetting.
  auto qc = QCProgram::fromMLIRString(R"mlir(module {
    func.func private @flip(%target: !qc.qubit) {
      %q = qc.alloc : !qc.qubit
      qc.x %q : !qc.qubit
      qc.ctrl(%q) targets(%t = %target) {
        qc.x %t : !qc.qubit
        qc.yield
      } : {!qc.qubit}, {!qc.qubit}
      qc.dealloc %q : !qc.qubit
      return
    }
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %three = arith.constant 3 : index
      %q = qc.alloc : !qc.qubit
      func.call @flip(%q) : (!qc.qubit) -> ()
      scf.for %i = %zero to %three step %one {
        scf.for %j = %zero to %three step %one {
          func.call @flip(%q) : (!qc.qubit) -> ()
        }
        %first = arith.cmpi eq, %i, %zero : index
        scf.if %first {
          func.call @flip(%q) : (!qc.qubit) -> ()
        }
      }
      %bit = qc.measure %q : !qc.qubit -> i1
      qc.dealloc %q : !qc.qubit
      return %bit : i1
    }
  })mlir");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  MQT_ASSERT_SUCCESS(program);
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  ASSERT_TRUE(
      succeeded(program->compileForTarget(TargetEnvironment(target, payload))));
  auto moduleOp = program->module();
  auto layout = mlir::mqt::QubitLayout::fromAttr(
      moduleOp->getAttr("mqt.layout"), [&] { return moduleOp.emitError(); });
  ASSERT_TRUE(succeeded(layout));
  EXPECT_EQ(layout->inputCount, 1);
  const auto counts = qco::sample(mlir::mqt::getEntryPoint(moduleOp), 1, 42);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1U);
  EXPECT_EQ(counts->begin()->first, "1");
}

TEST_F(CompilerPipelineTest, RestoresCleanAncillasAcrossIterations) {
  using Capability = CompilerTarget::OperationCapability;
  const auto environment = [](size_t count) {
    SmallVector<CompilerTarget::Coupling> edges;
    for (size_t i = 1; i < count; ++i) {
      edges.push_back({i - 1, i});
    }
    return TargetEnvironment(
        llvm::cantFail(CompilerTarget::create(
            count, CompilerTarget::Connectivity::fromCouplings(edges),
            CompilerTarget::NativeOperations::fromOperations({
                llvm::cantFail(Capability::create("u", 1, 3)),
                llvm::cantFail(Capability::create("cz", 2, 0)),
                llvm::cantFail(Capability::create("gphase", 0, 1)),
            }))),
        llvm::cantFail(PayloadSpecification::forProgramFormat(
            ProgramFormat::QIRAdaptive)));
  };
  auto input = QCProgram::fromOpenQASMString(R"(
    OPENQASM 3; include "stdgates.inc";
    qubit[5] q;
    for int i in [0:2] {
      ctrl(4) @ x q[0], q[1], q[2], q[3], q[4];
      ry(0.13) q[0];
    }
    h q[1];
    for int i in [0:2] {
      ctrl(4) @ x q[0], q[1], q[2], q[3], q[4];
      ry(0.13) q[0];
    }
  )");
  MQT_ASSERT_SUCCESS(input);
  auto source = std::move(*input).intoQCO();
  MQT_ASSERT_SUCCESS(source);
  for (size_t width : {5U, 6U, 7U}) {
    SCOPED_TRACE(width);
    auto program = source->copy();
    auto moduleOp = program.module();
    ASSERT_TRUE(succeeded(program.compileForTarget(
        environment(width),
        {.seed = 17, .mapping = {.trials = 4}, .verify = true})));
    auto layout = mlir::mqt::QubitLayout::fromAttr(
        moduleOp->getAttr("mqt.layout"), [&] { return moduleOp.emitError(); });
    ASSERT_TRUE(succeeded(layout));
    EXPECT_EQ(layout->inputCount, 5);
    EXPECT_EQ(layout->initial.size(), width);
    checkPlacedUnitary(source->module(), moduleOp, *layout);
    if (width > 5) {
      // Both loops can reuse the same clean qubit.
      EXPECT_LE(program.inspect().numTwoQubitGates, 96U);
    }
    EXPECT_TRUE(StringRef(program.str()).contains("scf.for"));
  }
}

TEST_F(CompilerPipelineTest, RouteRepeatedToffoliFans) {
  using Capability = CompilerTarget::OperationCapability;
  const auto device = [](ArrayRef<CompilerTarget::Coupling> edges) {
    return TargetEnvironment(
        llvm::cantFail(CompilerTarget::create(
            5, CompilerTarget::Connectivity::fromCouplings(edges),
            CompilerTarget::NativeOperations::fromOperations({
                llvm::cantFail(Capability::create("u", 1, 3)),
                llvm::cantFail(Capability::create("cz", 2, 0)),
                llvm::cantFail(Capability::create("gphase", 0, 1)),
            }))),
        makePayloadSpecification());
  };
  const auto environment = device({{0, 1}, {1, 2}, {2, 3}, {3, 4}});
  const CompilationOptions options{
      .seed = 11,
      .mapping = {.trials = 4, .iterations = 1},
  };
  const std::string prefix =
      R"qasm(OPENQASM 3.0; include "stdgates.inc"; qubit[5] q;)qasm";
  // Traversing the controls in reverse avoids retracing the full line.
  for (const auto& [fan, gates, depth] : {
           std::tuple{"ccx q[0],q[1],q[2]; ccx q[0],q[3],q[4];", 26U, 21U},
           std::tuple{"ccx q[1],q[0],q[2]; ccx q[3],q[0],q[4];", 25U, 23U},
       }) {
    SCOPED_TRACE(fan);
    checkNativeCircuit(prefix + fan + "h q[2]; cz q[4],q[2];" + fan,
                       environment, options, gates, depth);
  }

  // The shared control can change operand index across a disjoint gate.
  checkNativeCircuit(prefix + "ccx q[0],q[1],q[2]; ccx q[3],q[0],q[4];"
                              "h q[2]; cz q[4],q[2];"
                              "ccx q[1],q[0],q[2]; z q[2]; ccx q[0],q[3],q[4];",
                     environment, options, 32, 28);

  // The 25-CZ flip tree is two layers deeper than the best ordinary route.
  checkNativeCircuit(
      prefix + "cx q[0],q[4]; cx q[3],q[4]; cx q[2],q[1];"
               "ccx q[1],q[4],q[3]; ccx q[1],q[2],q[3]; ccx q[1],q[0],q[3];"
               "cx q[1],q[4]; cx q[3],q[4]; cx q[0],q[1];",
      environment, {.seed = 11, .mapping = {.trials = 4}}, 27, 39,
      /*twoQubitOnly=*/false);

  // With independent Hadamards, saving a CZ would increase depth.
  const std::string fan = "ccx q[0],q[1],q[2]; ccx q[0],q[3],q[4];";
  checkNativeCircuit(prefix + fan + "h q[2]; h q[4];" + fan, environment,
                     options, 34, 29);

  // A branching device can route the return traversal even when the
  // group exceeds lookahead. Check the resulting placement and unitary.
  const auto branching = device({{0, 1}, {1, 2}, {1, 3}, {3, 4}});
  auto shortWindow = options;
  shortWindow.mapping.lookahead = 1;
  checkNativeCircuit(prefix + fan + "h q[2]; cz q[4],q[2];" + fan, branching,
                     shortWindow, 34, 29);

  // The repeated controls alone cannot justify moving a gate before
  // the definition of its target.
  checkNativeCircuit(prefix + fan +
                         "h q[2]; ccx q[0],q[1],q[2]; ccx q[0],q[3],q[2];",
                     environment, options, 32, 28);

  // Reversing a longer group changes the order seen by the next group.
  const std::string group = "ccx q[0],q[1],q[4]; ccx q[2],q[0],q[5]; "
                            "ccx q[0],q[3],q[6];";
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3.0; include \"stdgates.inc\"; qubit[7] q;" + group + group +
      "h q[4];" + group + group);
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  MQT_ASSERT_SUCCESS(program);
  auto candidate = reverseControls(program->module());
  ASSERT_TRUE(candidate);
  ASSERT_TRUE(succeeded(verify(*candidate)));
  ASSERT_TRUE(succeeded(verifyLinearity(*candidate)));
  expectFullUnitaryEqual(program->module(), *candidate, 7);
}

TEST_F(CompilerPipelineTest, BalanceCleanPhaseLadders) {
  using Capability = CompilerTarget::OperationCapability;
  for (const bool line : {false, true}) {
    SCOPED_TRACE(line);
    const TargetEnvironment environment(
        llvm::cantFail(CompilerTarget::create(
            7,
            line ? CompilerTarget::Connectivity::fromCouplings(
                       {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}})
                 : CompilerTarget::Connectivity::allToAll(),
            CompilerTarget::NativeOperations::fromOperations({
                llvm::cantFail(Capability::create("u", 1, 3)),
                llvm::cantFail(Capability::create("cz", 2, 0)),
                llvm::cantFail(Capability::create("gphase", 0, 1)),
            }))),
        makePayloadSpecification());
    for (const auto& [dirty, mismatch] : {
             std::pair{false, false},
             std::pair{true, false},
             std::pair{false, true},
         }) {
      SCOPED_TRACE(dirty);
      SCOPED_TRACE(mismatch);
      // The carry alternates between the first and second control.
      auto qc = QCProgram::fromOpenQASMString(
          std::string(R"qasm(OPENQASM 3.0; include "stdgates.inc";
            qubit[7] q;
            h q[0]; h q[1]; h q[2]; h q[3];
            reset q[4]; reset q[5]; reset q[6];
          )qasm") +
          (dirty ? "x q[5];" : "") + R"qasm(
            ccx q[1],q[0],q[4]; ccx q[2],q[4],q[5]; ccx q[5],q[3],q[6];
            z q[6];
            ccx q[5],q[3],q[6]; ccx q[2],q[4],q[5];
          )qasm" +
          (mismatch ? "ccx q[1],q[3],q[4];" : "ccx q[1],q[0],q[4];"));
      MQT_ASSERT_SUCCESS(qc);
      auto program = std::move(*qc).intoQCO();
      MQT_ASSERT_SUCCESS(program);
      // Fold the initial resets before checking the clean-input subspace.
      ASSERT_TRUE(succeeded(program->runPassPipeline("canonicalize")));
      auto expected = program->copy();
      ASSERT_TRUE(
          succeeded(program->compileForTarget(environment, {.seed = 42})));
      if (!line && !dirty && !mismatch) {
        // Two independent pairs of relative-phase Toffolis around one CZ.
        EXPECT_LE(program->inspect().numTwoQubitGates, 13U);
        EXPECT_LE(nativeDepth(program->module(), true), 7U);
      }
      auto result = verify(expected, *program,
                           {
                               .zeroInputs = {4, 5, 6},
                               .method = qco::VerificationMethod::Construction,
                           });
      ASSERT_TRUE(succeeded(result));
      EXPECT_EQ(result->verdict, qco::VerificationVerdict::Equivalent);
    }
  }
}

TEST_F(CompilerPipelineTest, ShareDiagonalParities) {
  using Capability = CompilerTarget::OperationCapability;
  const TargetEnvironment environment(
      llvm::cantFail(CompilerTarget::create(
          8, CompilerTarget::Connectivity::allToAll(),
          CompilerTarget::NativeOperations::fromOperations({
              llvm::cantFail(Capability::create("rz", 1, 1)),
              llvm::cantFail(Capability::create("sx", 1, 0)),
              llvm::cantFail(Capability::create("cz", 2, 0)),
              llvm::cantFail(Capability::create("gphase", 0, 1)),
          }))),
      makePayloadSpecification());
  // The second set of rotations visits the targets in reverse order.
  // This serializes the original network, so sharing saves count and depth.
  // One pair has no phase. A Hadamard ends the commuting block.
  // Four CXs for the control path and four per target, then one RZZ.
  checkNativeCircuit(R"(OPENQASM 3.1; include "stdgates.inc";
input float[64] theta; qubit[8] q;
rzz(0.17) q[0], q[3]; rzz(-0.25) q[4], q[0]; rzz(-0.36) q[0], q[5];
rzz(0.43) q[6], q[0]; rzz(0.87) q[7], q[0]; rz(0.29) q[3];
rzz(-0.74) q[1], q[7];
cx q[1], q[6]; p(0.81 * theta) q[6]; cx q[1], q[6];
rzz(-0.75) q[1], q[5];
rzz(0.64) q[1], q[4]; rzz(0.55) q[1], q[3];
rzz(0.93) q[2], q[3]; rzz(-1.04) q[2], q[5];
rzz(-1.15) q[2], q[6]; rzz(-0.89) q[2], q[7];
h q[3]; rzz(0.27) q[3], q[4];
)",
                     environment, {}, 26, 20);

  const std::string header =
      R"(OPENQASM 3.0; include "stdgates.inc"; qubit[8] q;)";
  auto source = header;
  const auto rotate = [&](bool y0, bool y7, const char* phase) {
    source += y0 ? "rx(pi/2) q[0];" : "h q[0];";
    source += y7 ? "rx(pi/2) q[7];" : "h q[7];";
    source += "cx q[0],q[1]; cx q[1],q[2]; cx q[2],q[3]; cx q[3],q[4];"
              "cx q[4],q[5]; cx q[5],q[6]; cx q[6],q[7];";
    source += phase;
    source += "cx q[6],q[7]; cx q[5],q[6]; cx q[4],q[5]; cx q[3],q[4];"
              "cx q[2],q[3]; cx q[1],q[2]; cx q[0],q[1];";
    source += y0 ? "rx(-pi/2) q[0];" : "h q[0];";
    source += y7 ? "rx(-pi/2) q[7];" : "h q[7];";
  };
  // The two products share six Z factors. Three layers reduce these
  // factors and a fourth joins the pivot. Reverse the tree after two
  // CXs that change and restore the active parity.
  rotate(false, false, "p(0.13) q[7];");
  rotate(true, true, "rz(-0.31) q[7];");
  checkNativeCircuit(source, environment, {}, 16, 10);

  // Equal products can merge before computing the parity.
  source = header;
  rotate(true, true, "p(0.13) q[7];");
  rotate(true, true, "p(-0.31) q[7];");
  checkNativeCircuit(source, environment, {}, 14, 14);

  // The RZ products form two commuting pairs, XX/YY and XY/YX. Keeping
  // their order lets all four share the six Z factors. Compute and undo
  // those factors once and allow two further CXs per rotation.
  source = header;
  rotate(false, false, "rz(0.13) q[7];");
  rotate(true, true, "rz(-0.31) q[7];");
  rotate(false, true, "rz(0.19) q[7];");
  rotate(true, false, "rz(-0.25) q[7];");
  checkNativeCircuit(source, environment, {}, 20, 20);
}

TEST_F(CompilerPipelineTest, FoldOnlyInvariantPhaseTargets) {
  const TargetEnvironment environment(
      makeSparseUCZTarget(true),
      llvm::cantFail(
          PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive)));
  for (bool changes : {false, true}) {
    const std::string source = R"(
      OPENQASM 3; include "stdgates.inc";
      qubit a; qubit b; qubit c; bit flag; bit out;
      x b; h c; flag = measure c;
      for int i in [0:4] {
        h a; if (flag) { cz a, b; } else { )" +
                               std::string(changes ? "h b;" : "") + R"( }
        h a;
      }
      out = measure a;
    )";
    auto input = QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(input);
    auto result = runDefaultPipeline(std::move(*input),
                                     ProgramFormat::QCOOptimized, environment);
    MQT_ASSERT_SUCCESS(result);
    auto& program = std::get<QCOProgram>(*result);
    EXPECT_EQ(program.inspect().numTwoQubitGates != 0, changes);
    if (!changes) {
      auto counts =
          qco::sample(mlir::mqt::getEntryPoint(program.module()), 64, 42);
      ASSERT_TRUE(succeeded(counts));
      EXPECT_EQ(counts->size(), 2U);
      EXPECT_TRUE(counts->contains("00"));
      EXPECT_TRUE(counts->contains("11"));
    }
    EXPECT_TRUE(StringRef(program.str()).contains("scf.for"));
  }
}

TEST_F(CompilerPipelineTest, PreserveCoherentLoopInputs) {
  const TargetEnvironment environment(
      makeSparseUCZTarget(true),
      llvm::cantFail(
          PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive)));
  for (bool verify : {false, true}) {
    auto input = QCProgram::fromOpenQASMString(R"(
      OPENQASM 3; include "stdgates.inc";
      qubit a; qubit b; qubit plus; bit[3] c;
      h plus;
      for int i in [0:2] { ry(0.13) b; cx a,b; cx b,plus; }
      c[0] = measure a;
      c[1] = measure b;
      c[2] = measure plus;
    )");
    MQT_ASSERT_SUCCESS(input);
    auto result =
        runDefaultPipeline(std::move(*input), ProgramFormat::QCOOptimized,
                           environment, {.verify = verify});
    MQT_ASSERT_SUCCESS(result);
    auto& program = std::get<QCOProgram>(*result);
    EXPECT_EQ(program.inspect().numTwoQubitGates != 0, verify);
  }
}

TEST_F(CompilerPipelineTest, SharePauliRotationsInsideLoopAndBranch) {
  const std::string block = R"(
    h q[0]; cx q[0], q[1]; cx q[1], q[2]; rz(0.3) q[2];
    cx q[1], q[2]; cx q[0], q[1]; h q[0];
    sx q[0]; cx q[0], q[1]; cx q[1], q[2]; rz(0.7) q[2];
    cx q[1], q[2]; cx q[0], q[1]; inv @ sx q[0];
  )";
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit[3] q; bit m; "
      "for int i in [0:3] {" +
      block + "} m = measure q[0]; if (m) {" + block + "} else {" + block +
      "barrier q; cx q[0], q[1]; rz(0.9) q[1]; cx q[0], q[1]; }");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  MQT_ASSERT_SUCCESS(program);
  const auto line = makeSparseUCZTarget(true);
  auto candidate = qco::prepareRotations(program->module(), &line).pauli;
  ASSERT_TRUE(candidate);
  EXPECT_EQ(program->inspect().numTwoQubitGates, 26U);
  EXPECT_TRUE(succeeded(qco::verifyLinearity(*candidate)));
  size_t controls = 0;
  candidate->walk([&](CtrlOp) { ++controls; });
  // The loop and then arm share ZZ. In the else arm most pairs are unshared.
  EXPECT_EQ(controls, 22U);
}

TEST_F(CompilerPipelineTest, PlanDiagonalComponents) {
  const auto line = makeSparseUCZTarget(true);
  const auto check = [&](StringRef source, const CompilerTarget* target,
                         size_t budget, size_t minimumPlans = 1) {
    SCOPED_TRACE(source.str());
    auto qc = QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    MQT_ASSERT_SUCCESS(program);
    auto expected = program->copy();
    auto circuits = qco::prepareRotations(program->module(), target).diagonal;
    if (budget == 0) {
      EXPECT_TRUE(circuits.empty());
      return;
    }
    ASSERT_GE(circuits.size(), minimumPlans);
    for (auto& candidate : circuits) {
      ASSERT_TRUE(succeeded(verify(*candidate)));
      ASSERT_TRUE(succeeded(qco::verifyLinearity(*candidate)));
      size_t controls = 0;
      candidate->walk([&](CtrlOp) { ++controls; });
      candidate->walk([&](RZZOp) { controls += 2; });
      EXPECT_LE(controls, budget);
      expectFullUnitaryEqual(expected.module(), *candidate,
                             *expected.inspect().numQubits);
    }
  };

  // The incomplete four-wire sweep costs 9 CXs or 12 along a path. Two
  // wires feed the next triangle directly across a Hadamard on a third.
  constexpr auto dense = R"(OPENQASM 3.1; include "stdgates.inc"; qubit[4] q;
rzz(0.13) q[0], q[1]; rzz(-0.27) q[0], q[2];
cx q[3], q[0]; p(0.35) q[0]; cx q[3], q[0]; rz(-0.21) q[1];
rzz(0.46) q[1], q[3]; rzz(-0.54) q[2], q[3]; h q[0];
rzz(0.57) q[0], q[1]; h q[3];
cx q[1], q[2]; rz(-0.68) q[2]; cx q[1], q[2];
rzz(0.19) q[1], q[0]; rzz(0.71) q[2], q[0];
)";
  check(dense, nullptr, 9 + 5);
  check(dense, &line, 12 + 5);

  // A parity sweep must preserve annotations inside either CX.
  for (const bool undo : {false, true}) {
    auto qc = QCProgram::fromOpenQASMString(dense);
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    MQT_ASSERT_SUCCESS(program);
    unsigned index = 0;
    program->module().walk([&](CtrlOp cx) {
      if (index++ == (undo ? 1U : 0U)) {
        auto& body = *cx.getBody();
        (undo ? body.back() : body.front())
            .setAttr("test.tag", UnitAttr::get(cx.getContext()));
      }
    });
    auto plans = qco::prepareRotations(program->module()).diagonal;
    ASSERT_FALSE(plans.empty());
    for (auto& plan : plans) {
      unsigned tags = 0;
      plan->walk([&](Operation* op) { tags += op->hasAttr("test.tag"); });
      EXPECT_EQ(tags, 1U);
    }
  }

  // The second block shares controls after the first sweeps a triangle.
  check(R"(OPENQASM 3.1; include "stdgates.inc"; qubit[5] q;
rzz(0.17) q[0], q[1]; rzz(-0.25) q[0], q[2]; rzz(0.36) q[1], q[2];
h q[0];
rzz(0.41) q[0], q[2]; rzz(0.43) q[0], q[3]; rzz(0.47) q[0], q[4];
rzz(-0.51) q[1], q[4]; rzz(-0.53) q[1], q[3]; rzz(-0.57) q[1], q[2];
)",
        &line, 5 + 11);

  // The two controls each miss a different target. Sweeping all seven
  // targets still saves one CX over twelve independent rotations.
  check(R"(OPENQASM 3.1; include "stdgates.inc"; qubit[9] q;
rzz(0.13) q[0], q[2]; rzz(-0.17) q[0], q[3]; rzz(0.19) q[0], q[4];
rzz(0.23) q[0], q[5]; rzz(-0.29) q[0], q[6]; rzz(0.31) q[0], q[7];
rzz(0.37) q[1], q[3]; rzz(-0.41) q[1], q[4]; rzz(0.43) q[1], q[5];
rzz(0.47) q[1], q[6]; rzz(-0.53) q[1], q[7]; rzz(0.59) q[1], q[8];
)",
        nullptr, 23);

  // The first two controls can share five targets. Preserve this
  // narrower plan when trying all three controls over six targets.
  check(R"(OPENQASM 3.1; include "stdgates.inc"; qubit[9] q;
rzz(0.13) q[0], q[3]; rzz(-0.17) q[0], q[4]; rzz(0.19) q[0], q[5];
rzz(0.23) q[0], q[6]; rzz(-0.29) q[0], q[7];
rzz(0.31) q[1], q[3]; rzz(0.37) q[1], q[4]; rzz(-0.41) q[1], q[5];
rzz(0.43) q[1], q[6]; rzz(0.47) q[1], q[7];
rzz(-0.53) q[2], q[4]; rzz(0.59) q[2], q[5]; rzz(0.61) q[2], q[6];
rzz(-0.67) q[2], q[7]; rzz(0.71) q[2], q[8];
)",
        nullptr, 28, 2);

  // A sparse cycle benefits from reordering only for routing.
  constexpr auto cycle = R"(OPENQASM 3.1; include "stdgates.inc"; qubit[6] q;
rzz(0.13) q[0], q[1]; rzz(-0.27) q[3], q[4];
rzz(0.35) q[2], q[3]; rz(-0.21) q[1]; rzz(0.46) q[5], q[0];
rzz(-0.54) q[1], q[2]; rzz(-0.63) q[4], q[5];
h q[1]; rzz(0.83) q[1], q[5];
)";
  check(cycle, nullptr, 0);
  check(cycle, &line, 14);
}

TEST_F(CompilerPipelineTest, ChoosePauliRotationsAfterRouting) {
  using Capability = CompilerTarget::OperationCapability;
  const TargetEnvironment environment(
      llvm::cantFail(CompilerTarget::create(
          4,
          CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}}),
          CompilerTarget::NativeOperations::fromOperations({
              llvm::cantFail(Capability::create("rz", 1, 1)),
              llvm::cantFail(Capability::create("sx", 1, 0)),
              llvm::cantFail(Capability::create("cz", 2, 0)),
              llvm::cantFail(Capability::create("gphase", 0, 1)),
          }))),
      makePayloadSpecification());
  // The parity trees span calls. Inlining makes the rotations visible
  // together before simplification cancels the intervening basis changes.
  constexpr auto prefix = R"qasm(OPENQASM 3; include "stdgates.inc";
    gate parity(t) a, b, c, d {
      cx a,b; cx b,c; cx c,d; rz(t) d; cx c,d; cx b,c; cx a,b;
    }
    qubit[4] q;
  )qasm";
  for (const auto& [rotations, limit] : {
           // RX and RY expose Y and -X. Share the two unchanged Z factors.
           std::pair{R"qasm(
             rx(pi/2) q[0]; ry(pi/2) q[3];
             parity(-0.61) q[0],q[1],q[2],q[3];
             rx(-pi/2) q[0]; ry(-pi/2) q[3];
           )qasm",
                     6U},
           // Sharing saves six CZs on the line.
           std::pair{R"qasm(
             h q[1]; h q[3]; parity(0.37) q[0],q[1],q[2],q[3]; h q[1]; h q[3];
             h q[2]; h q[3]; parity(-0.61) q[0],q[1],q[2],q[3]; h q[2]; h q[3];
           )qasm",
                     10U},
           // Routing the shared circuit costs more than the ordinary route.
           std::pair{R"qasm(
             h q[0]; h q[3]; parity(0.37) q[0],q[1],q[2],q[3]; h q[0]; h q[3];
             h q[1]; h q[2]; parity(-0.61) q[0],q[1],q[2],q[3]; h q[1]; h q[2];
           )qasm",
                     12U},
       }) {
    SCOPED_TRACE(rotations);
    checkNativeCircuit(
        std::string(prefix) + rotations +
            "h q[0]; h q[3]; parity(0.19) q[0],q[1],q[2],q[3]; h q[0]; h q[3];",
        environment, {}, limit, limit);
  }
}

TEST_F(CompilerPipelineTest, SwapElisionFollowsTargetTopology) {
  constexpr llvm::StringLiteral qft = R"qasm(
h q[0]; cp(pi/2) q[1], q[0]; cp(pi/4) q[2], q[0];
h q[1]; cp(pi/2) q[2], q[1]; h q[2];)qasm";
  for (const bool line : {false, true}) {
    SCOPED_TRACE(line);
    const auto countTwoQubitGates = [&](const std::string& gates, size_t qubits,
                                        size_t& count) {
      std::vector<CompilerTarget::Coupling> couplings;
      for (size_t site = 0; site + 1 < qubits; ++site) {
        couplings.emplace_back(site, site + 1);
      }
      const auto target = llvm::cantFail(CompilerTarget::create(
          qubits,
          line ? CompilerTarget::Connectivity::fromCouplings(couplings)
               : CompilerTarget::Connectivity::allToAll(),
          CompilerTarget::NativeOperations::fromOperations(
              makeSparseUCZTarget(true).operations())));
      auto qc = QCProgram::fromOpenQASMString(
          "OPENQASM 3.0; include \"stdgates.inc\"; qubit[" +
          std::to_string(qubits) + "] q;" + gates);
      MQT_ASSERT_SUCCESS(qc);
      auto program = std::move(*qc).intoQCO();
      ASSERT_TRUE(succeeded(program));
      ASSERT_TRUE(succeeded(program->compileForTarget(
          TargetEnvironment(target, makePayloadSpecification()),
          {.seed = 42, .mapping = {.trials = 4, .iterations = 1}})));
      count = program->inspect().numTwoQubitGates;
    };
    // Normalizing global phases before SWAP elision exposes the same
    // cancellations as the gate-only circuit.
    std::array<size_t, 2> counts{};
    for (size_t i = 0; i < counts.size(); ++i) {
      const auto* phase = i == 0 ? "" : "gphase(0.3);";
      std::string gates = "swap q[1],q[2]; cx q[0],q[3]; cx q[2],q[1];";
      gates.append(phase).append("cx q[3],q[2]; cx q[0],q[3];").append(phase);
      ASSERT_NO_FATAL_FAILURE(countTwoQubitGates(gates, 4, counts[i]));
    }
    EXPECT_EQ(counts[0], counts[1]);
    // Relabeling the middle SWAP leaves a path on three wires. Keeping it
    // would require a third interaction even on a line.
    size_t pathGates = 0;
    ASSERT_NO_FATAL_FAILURE(countTwoQubitGates(
        "cx q[0],q[2]; swap q[0],q[1]; rz(0.3) q[0]; cx q[0],q[2];", 3,
        pathGates));
    EXPECT_EQ(pathGates, 2U);
    // A terminal SWAP only relabels outputs on every topology.
    std::array<size_t, 2> qftGates{};
    ASSERT_NO_FATAL_FAILURE(countTwoQubitGates(qft.str(), 3, qftGates[0]));
    ASSERT_NO_FATAL_FAILURE(
        countTwoQubitGates(qft.str() + "swap q[0], q[2];", 3, qftGates[1]));
    EXPECT_EQ(qftGates[0], qftGates[1]);
    // Independent CX triples may be interleaved in a terminal permutation.
    size_t reversalGates = 0;
    ASSERT_NO_FATAL_FAILURE(countTwoQubitGates(R"qasm(
      cx q[0],q[3]; cx q[1],q[2];
      cx q[2],q[1]; cx q[1],q[2];
      cx q[3],q[0]; cx q[0],q[3];)qasm",
                                               4, reversalGates));
    EXPECT_EQ(reversalGates, 0U);
    // A fermionic reversal leaves a CZ on every pair. A parity tree
    // implements these phases with two CX gates per edge.
    constexpr size_t width = 16;
    std::string network;
    llvm::raw_string_ostream stream(network);
    for (size_t layer = 0; layer < width; ++layer) {
      for (size_t i = layer % 2; i + 1 < width; i += 2) {
        stream << "cx q[" << i << "],q[" << i + 1 << "]; cx q[" << i + 1
               << "],q[" << i << "]; cx q[" << i << "],q[" << i + 1
               << "]; cz q[" << i << "],q[" << i + 1 << "];";
      }
    }
    ASSERT_NO_FATAL_FAILURE(countTwoQubitGates(network, width, reversalGates));
    EXPECT_LE(reversalGates, 2 * (width - 1));
    // Each adjacent SWAP+CX needs two CZ gates when executed. All-to-all
    // targets elide the SWAPs; lines keep source SWAPs that already route.
    size_t chainGates = 0;
    ASSERT_NO_FATAL_FAILURE(
        countTwoQubitGates(makeAdjacentSwapChain(8), 8, chainGates));
    EXPECT_LE(chainGates, (line ? 2U : 1U) * 7U * 8U);
  }
}

TEST_F(CompilerPipelineTest, TerminalSwapElisionLeavesStructuredPackingIntact) {
  for (const auto* tail : {
           R"mlir(
             %a, %b = scf.for %i = %c0 to %index step %c1
                 iter_args(%a = %s0, %b = %s1) -> (!qco.qubit, !qco.qubit) {
               %x, %y = qco.swap %a, %b : !qco.qubit, !qco.qubit
               scf.yield %x, %y : !qco.qubit, !qco.qubit
             }
             %packed0 = qtensor.insert %a into %rest1[%c0] : tensor<2x!qco.qubit>
             %packed1 = qtensor.insert %b into %packed0[%c1] : tensor<2x!qco.qubit>
           )mlir",
           R"mlir(
             %other = arith.subi %c1, %index : index
             %packed0 = qtensor.insert %s0 into %rest1[%index] : tensor<2x!qco.qubit>
             %packed1 = qtensor.insert %s1 into %packed0[%other] : tensor<2x!qco.qubit>
           )mlir",
       }) {
    SCOPED_TRACE(tail);
    auto program = QCOProgram::fromMLIRString(
        std::string(
            R"mlir(module attributes {mqt.source_qubit_count = 2 : i64} {
          func.func @main(%index: index) attributes {mqt.entry_point} {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %c2 = arith.constant 2 : index
            %tensor = qtensor.alloc(%c2) {mqt.source_qubit_indices = array<i64: 0, 1>}
                : tensor<2x!qco.qubit>
            %rest0, %q0 = qtensor.extract %tensor[%c0] : tensor<2x!qco.qubit>
            %rest1, %q1 = qtensor.extract %rest0[%c1] : tensor<2x!qco.qubit>
            %s0, %s1 = qco.swap %q0, %q1 : !qco.qubit, !qco.qubit
        )mlir") +
        tail + R"mlir(
            qtensor.dealloc %packed1 : tensor<2x!qco.qubit>
            return
          }
        })mlir");
    MQT_ASSERT_SUCCESS(program);
    const auto before = program->str();
    PassManager pm(program->module().getContext());
    pm.addPass(qco::createElidePermutations({.terminalOnly = true}));
    ASSERT_TRUE(succeeded(pm.run(program->module())));
    EXPECT_EQ(program->str(), before);
  }
}

TEST_F(CompilerPipelineTest, TerminalSwapElisionAcrossRegisters) {
  constexpr llvm::StringLiteral source = R"mlir(
    module attributes {mqt.source_qubit_count = 2 : i64} {
      func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %bits = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        %a = qtensor.alloc(%c1) {mqt.source_qubit_indices = array<i64: 0>}
            : tensor<1x!qco.qubit>
        %b = qtensor.alloc(%c1) {mqt.source_qubit_indices = array<i64: 1>}
            : tensor<1x!qco.qubit>
        %ar, %x = qtensor.extract %a[%c0] : tensor<1x!qco.qubit>
        %br, %y = qtensor.extract %b[%c0] : tensor<1x!qco.qubit>
        %xp = qco.x %x : !qco.qubit
        %s0, %s1 = qco.swap %xp, %y : !qco.qubit, !qco.qubit
        %ap = qtensor.insert %s0 into %ar[%c0] : tensor<1x!qco.qubit>
        %bp = qtensor.insert %s1 into %br[%c0] : tensor<1x!qco.qubit>
        qtensor.dealloc %ap : tensor<1x!qco.qubit>
        %bt, %q = qtensor.extract %bp[%c0] : tensor<1x!qco.qubit>
        %qm, %m = qco.measure %q : !qco.qubit
        cbit.store %m, %bits[%c0] : !cbit.reg<1>
        %bf = qtensor.insert %qm into %bt[%c0] : tensor<1x!qco.qubit>
        qtensor.dealloc %bf : tensor<1x!qco.qubit>
        return %bits : !cbit.reg<1>
      }
    })mlir";
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const TargetEnvironment environment(target, makePayloadSpecification());
  for (const bool terminalOnly : {false, true}) {
    SCOPED_TRACE(terminalOnly);
    auto program = QCOProgram::fromMLIRString(source);
    MQT_ASSERT_SUCCESS(program);
    PassManager pm(program->module().getContext());
    pm.addPass(qco::createElidePermutations({.terminalOnly = terminalOnly}));
    ASSERT_TRUE(succeeded(pm.run(program->module())));
    ASSERT_TRUE(succeeded(qco::verifyLinearity(program->module())));
    for (const llvm::StringRef boundary :
         {"qtensor.dealloc %ap", "%bt, %q", "return %bits"}) {
      SCOPED_TRACE(boundary.str());
      auto withCall = source.str();
      withCall.insert(withCall.find(boundary.str()),
                      "func.call @opaque() : () -> ()\n        ");
      withCall.insert(withCall.find("func.func @main"),
                      "func.func private @opaque()\n      ");
      auto fenced = QCOProgram::fromMLIRString(withCall);
      MQT_ASSERT_SUCCESS(fenced);
      ASSERT_TRUE(succeeded(pm.run(fenced->module())));
      ASSERT_TRUE(succeeded(qco::verifyLinearity(fenced->module())));
      EXPECT_EQ(fenced->module()
                    .walk([](qco::SWAPOp) { return WalkResult::interrupt(); })
                    .wasInterrupted(),
                boundary == "%bt, %q");
    }
    ASSERT_TRUE(succeeded(program->runPassPipeline("canonicalize,place-qubits",
                                                   {}, &environment, true)));
    EXPECT_FALSE(program->module()
                     .walk([](qco::SWAPOp) { return WalkResult::interrupt(); })
                     .wasInterrupted());
    auto layout = mlir::mqt::QubitLayout::fromAttr(
        program->module()->getAttr("mqt.layout"),
        [&] { return program->module()->emitError(); });
    ASSERT_TRUE(succeeded(layout));
    ASSERT_TRUE(layout->routing);
    EXPECT_EQ(*layout->routing, (std::vector<int64_t>{1, 0}));
    auto outcomes =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 42);
    ASSERT_TRUE(succeeded(outcomes));
    ASSERT_EQ(outcomes->size(), 1);
    EXPECT_EQ(outcomes->begin()->first, "1");
  }
}

static void checkPlacedUnitary(ModuleOp before, ModuleOp after,
                               const mlir::mqt::QubitLayout& layout) {
  const auto width = layout.initial.size();
  auto package = llvm::cantFail(dd::Package::create(width));
  auto input =
      qco::buildFunctionality(mlir::mqt::getEntryPoint(before), *package);
  auto output =
      qco::buildFunctionality(mlir::mqt::getEntryPoint(after), *package);
  ASSERT_TRUE(succeeded(input));
  ASSERT_TRUE(succeeded(output));
  const auto expected = llvm::cantFail(dd::getMatrixEntries(*input, width));
  const auto actual = llvm::cantFail(dd::getMatrixEntries(*output, width));
  package->decRef(*input);
  package->decRef(*output);
  const auto physicalIndex = [](size_t basis,
                                const std::vector<int64_t>& sites) {
    size_t physical = 0;
    for (auto [qubit, site] : llvm::enumerate(sites)) {
      physical |= ((basis >> qubit) & 1U) << static_cast<size_t>(site);
    }
    return physical;
  };
  auto final = layout.initial;
  if (layout.routing) {
    for (auto& site : final) {
      site = (*layout.routing)[site];
    }
  }
  const size_t dim = size_t{1} << width;
  // Ancillas start in zero. Include every output row to catch leakage.
  const size_t inputs = size_t{1} << static_cast<size_t>(layout.inputCount);
  for (size_t row = 0; row < dim; ++row) {
    for (size_t column = 0; column < inputs; ++column) {
      const auto index = (physicalIndex(row, final) * dim) +
                         physicalIndex(column, layout.initial);
      EXPECT_LE(std::abs(actual[index] - expected[(row * dim) + column]),
                1e-12);
    }
  }
}

static std::string cliffordCycle() {
  // Nine rounds act as -i I. A signed tableau alone cannot see this phase.
  std::string source;
  for (size_t i = 0; i < 9; ++i) {
    source += "h q[0]; s q[1]; cx q[0], q[1]; cx q[1], q[2]; "
              "h q[2]; cx q[2], q[0];";
  }
  return source;
}

TEST_F(CompilerPipelineTest, CliffordSynthesisInsideLoopAndBranch) {
  // Fusing H and S into U2 first would hide these Clifford blocks.
  std::string block;
  for (unsigned i = 0; i < 9; ++i) {
    block += "h q[0]; s q[0]; s q[1]; cx q[0], q[1]; cx q[1], q[2]; "
             "h q[2]; cx q[2], q[0];";
  }
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit[4] q; bit m; "
      "for int i in [0:3] {" +
      block + "cx q[1], q[2]; } h q[3]; m = measure q[3]; if (m) {" + block +
      "cx q[1], q[2]; }");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  MQT_ASSERT_SUCCESS(program);
  ASSERT_TRUE(succeeded(program->runPassPipeline("mqt-qco-default")));
  size_t loops = 0;
  size_t branches = 0;
  size_t controls = 0;
  program->module().walk([&](scf::ForOp) { ++loops; });
  program->module().walk([&](qco::IfOp) { ++branches; });
  program->module().walk([&](CtrlOp) { ++controls; });
  EXPECT_EQ(loops, 1U);
  EXPECT_EQ(branches, 1U);
  EXPECT_GE(controls, 2U);
  EXPECT_LE(controls, 10U);
}

static CompilerTarget cliffordTarget(StringRef mode) {
  using SiteTuple = CompilerTarget::SiteTuple;
  using Capability = CompilerTarget::OperationCapability;
  const bool all = mode == "all-to-all";
  std::vector<SiteTuple> pairs;
  if (!all) {
    const auto fidelity =
        mode == "calibrated" ? std::optional(0.99) : std::nullopt;
    pairs.push_back(llvm::cantFail(SiteTuple::create({0, 1}, {}, fidelity)));
    pairs.push_back(llvm::cantFail(SiteTuple::create({1, 2})));
  }
  std::vector<SiteTuple> readout;
  if (mode == "restricted") {
    readout.push_back(llvm::cantFail(SiteTuple::create({2})));
  }
  return llvm::cantFail(CompilerTarget::create(
      3,
      all ? CompilerTarget::Connectivity::allToAll()
          : CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cx", 2, 0, std::move(pairs))),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
          llvm::cantFail(
              Capability::create("measure", 1, 0, std::move(readout))),
      })));
}

static TargetEnvironment
cliffordEnvironment(size_t width, ArrayRef<CompilerTarget::Coupling> edges) {
  return {llvm::cantFail(CompilerTarget::create(
              width, CompilerTarget::Connectivity::fromCouplings(edges),
              CompilerTarget::NativeOperations::fromOperations(
                  cliffordTarget("all-to-all").operations()))),
          makePayloadSpecification()};
}

TEST_F(CompilerPipelineTest, CompareRoutesAcrossFeedback) {
  // The fixed window on a refined layout wins only after native synthesis.
  auto qc = QCProgram::fromOpenQASMString(R"(OPENQASM 3.1;
    include "stdgates.inc";
    qubit[4] q; output bit flag; output bit[4] m;
    x q[1]; h q[0]; flag = measure q[0];
    if (flag) {
      cx q[1], q[3]; cx q[1], q[0]; cx q[1], q[2];
    } else {
      cx q[0], q[2]; cx q[2], q[1]; cx q[0], q[3];
    }
    cx q[1], q[3]; cx q[1], q[2]; cx q[2], q[0];
    cx q[1], q[0]; cx q[2], q[3]; m = measure q;
  )");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  MQT_ASSERT_SUCCESS(program);
  ASSERT_TRUE(succeeded(program->compileForTarget(
      cliffordEnvironment(4, {{0, 1}, {1, 2}, {2, 3}}),
      {.seed = 42, .mapping = {.trials = 8}})));
  EXPECT_LE(program->inspect().numTwoQubitGates, 19U);
  auto counts =
      qco::sample(mlir::mqt::getEntryPoint(program->module()), 64, 42);
  ASSERT_TRUE(succeeded(counts));
  EXPECT_EQ(counts->size(), 2U);
  EXPECT_TRUE(counts->contains("01100"));
  EXPECT_TRUE(counts->contains("00111"));
}

TEST_F(CompilerPipelineTest, SelectNativeCircuitAfterRouting) {
  constexpr auto separated =
      "cx q[0], q[2]; cp(0.31) q[1], q[0]; cx q[1], q[3]; cz q[2], q[1];";
  struct Example {
    const char* gates;
    size_t budget;
    size_t trials = 1;
    const char* entangler = "cz";
  };
  for (const auto& [gates, budget, trials, entangler] : {
           // The second sweep must follow the first sweep's output order to
           // stay on the same path. Each pair needs at most two CZs per sweep.
           Example{
               R"qasm(
             rzz(0.12) q[0],q[1]; rzz(0.13) q[0],q[2]; rzz(0.14) q[0],q[3];
             rzz(0.15) q[1],q[2]; rzz(0.16) q[1],q[3]; rzz(0.17) q[2],q[3];
             rx(0.35) q;
             rzz(0.12) q[0],q[1]; rzz(0.13) q[0],q[2]; rzz(0.14) q[0],q[3];
             rzz(0.15) q[1],q[2]; rzz(0.16) q[1],q[3]; rzz(0.17) q[2],q[3];)qasm",
               24U,
           },
           // Preserve the local gates by deleting two CXs directly.
           Example{separated, 6U, 1U, "cx"},
           // A changed run unlocks a second saving on its predecessor.
           Example{
               "rzz(0.41) q[0], q[2]; cz q[2], q[3]; cx q[0], q[3]; "
               "cx q[3], q[1]; cx q[3], q[2];",
               6U,
               1U,
               "cx",
           },
           // Keep the symbolic rotation and prefer fewer CXs even if the
           // native circuit needs more local gates.
           Example{
               "input float[64] theta; rz(theta) q[2]; cz q[3], q[1]; "
               "cz q[0], q[3]; cx q[2], q[3];",
               5U,
               1U,
               "cx",
           },
           // Resynthesize the same circuit in a different Weyl class.
           Example{separated, 7U, 1U, "iswap"},
           // Resynthesizing the two separated runs together saves two CZs.
           Example{
               "cz q[0], q[1]; cz q[3], q[0]; cx q[2], q[0]; cx q[0], q[1];",
               4U,
           },
           // Four logical CXs need a SWAP. The original five already fit.
           Example{
               R"qasm(
             cx q[1], q[2]; h q[1]; cx q[0], q[1]; cx q[2], q[1];
             cx q[3], q[2]; cx q[2], q[1];)qasm",
               5U,
           },
           // Folding the repeated controls before using their product
           // destroys the cheaper pairing across the middle Toffoli.
           Example{
               "ccx q[0], q[1], q[2]; x q[1]; ccx q[0], q[1], q[2]; x q[1]; "
               "ccx q[0], q[2], q[3]; x q[1]; ccx q[0], q[1], q[2];",
               16U,
           },
           // Clifford followed by phase synthesis exposes a two-edge path.
           Example{
               R"qasm(
             cx q[0], q[1]; cx q[1], q[2]; cx q[0], q[1]; cx q[1], q[2];
             cx q[2], q[3];)qasm",
               2U,
           },
           // Cancel on the original wires before the tableau changes them.
           Example{
               R"qasm(
             cx q[0], q[1]; cx q[2], q[1]; cx q[0], q[1]; cx q[0], q[2];
             rz(0.29) q[1];)qasm",
               2U,
           },
           // The controlled phase separates two Clifford regions. Rewriting
           // just one of them saves two CZs over rewriting both or neither.
           Example{
               R"qasm(
             cx q[1], q[3]; cx q[3], q[2]; cx q[0], q[2]; rz(0.4) q[2];
             cx q[0], q[2]; cx q[3], q[2]; cx q[3], q[0]; cx q[2], q[0];
             cp(0.56) q[3], q[0];
             cx q[1], q[3]; cx q[0], q[1]; cx q[2], q[1]; rz(0.4) q[1];
             cx q[2], q[1]; cx q[0], q[1]; cx q[1], q[2]; cx q[1], q[3];)qasm",
               14U,
           },
           // Only the Clifford candidate can absorb this CZ-basis SWAP.
           // Its output permutation must accompany the selected circuit.
           Example{
               R"qasm(
             x q[0]; h q[3]; h q[2]; cz q[1], q[2]; h q[2];
             h q[1]; cz q[2], q[1]; h q[1];
             h q[2]; cz q[1], q[2]; h q[2];)qasm",
               0U,
           },
           // The first layout wins on whole layers after losing on pairs.
           Example{
               R"qasm(
             cx q[0], q[1]; cp(0.3) q[2], q[3]; cx q[0], q[3]; cx q[2], q[0];
             cx q[0], q[2]; cp(0.3) q[3], q[2]; cz q[1], q[0]; cx q[1], q[2];)qasm",
               11U,
               2U,
           },
           // Layouts tied on pairs can differ by a CZ after synthesis.
           Example{
               "cp(0.3) q[2], q[0]; cp(0.3) q[2], q[1]; cx q[3], q[0]; "
               "cp(0.3) q[2], q[0]; cx q[1], q[3];",
               10U,
               8U,
           },
           // Native cleanup reverses the order of two close routes.
           Example{
               R"qasm(
             cz q[2], q[1]; cx q[3], q[2]; cx q[2], q[1]; cz q[1], q[3];
             cp(0.3) q[0], q[1]; cx q[0], q[1]; cz q[0], q[3]; cz q[1], q[2];
             cx q[1], q[2]; cz q[1], q[2]; cx q[1], q[3]; cp(0.3) q[0], q[2];)qasm",
               15U,
               4U,
           },
       }) {
    SCOPED_TRACE(entangler);
    using Capability = CompilerTarget::OperationCapability;
    const auto target = llvm::cantFail(CompilerTarget::create(
        4,
        CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}}),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create("u", 1, 3)),
            llvm::cantFail(Capability::create(entangler, 2, 0)),
            llvm::cantFail(Capability::create("gphase", 0, 1)),
        })));
    const TargetEnvironment environment(target, makePayloadSpecification());
    SCOPED_TRACE(gates);
    const CompilationOptions options{.seed = 11, .mapping = {.trials = trials}};
    checkNativeCircuit(
        std::string(
            R"qasm(OPENQASM 3.0; include "stdgates.inc"; qubit[4] q;)qasm") +
            gates,
        environment, options, budget, budget);
  }
}

TEST_F(CompilerPipelineTest, RouteCNOTFanInAndFanOutOnLine) {
  const auto environment =
      cliffordEnvironment(6, {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}});
  const CompilationOptions options{
      .seed = 11,
      .mapping = {.trials = 1, .iterations = 0},
  };
  // Two arms of length two and three need three and five CX gates.
  for (const auto& [gates, budget] : {
           std::pair{"cx q[0], q[5]; cx q[1], q[5]; cx q[2], q[5]; "
                     "cx q[3], q[5]; cx q[4], q[5];",
                     8U},
           std::pair{"cx q[5], q[0]; cx q[5], q[1]; cx q[5], q[2]; "
                     "cx q[5], q[3]; cx q[5], q[4];",
                     8U},
           // A preceding interaction shares two wires with the fan.
           std::pair{"cx q[0], q[1]; h q[1]; cx q[0], q[5]; cx q[1], q[5]; "
                     "cx q[2], q[5]; cx q[3], q[5]; cx q[4], q[5];",
                     9U},
           // The innermost two edges fix the end of the line.
           std::pair{"cx q[0], q[5]; cx q[1], q[5]; cx q[2], q[5]; "
                     "rz(0.61) q[5]; cx q[5], q[4]; cx q[4], q[3]; "
                     "cx q[2], q[5]; cx q[1], q[5]; cx q[0], q[5];",
                     8U},
           // Reverse the CNOTs and leave the angle unbound.
           std::pair{
               "input float[64] theta; cx q[5], q[0]; cx q[5], q[1]; "
               "cx q[5], q[2]; cx q[5], q[3]; cx q[5], q[4]; rx(theta) q[5]; "
               "cx q[5], q[4]; cx q[5], q[3]; cx q[5], q[2]; "
               "cx q[5], q[1]; cx q[5], q[0];",
               10U},
       }) {
    SCOPED_TRACE(gates);
    checkNativeCircuit(
        std::string(
            R"qasm(OPENQASM 3.0; include "stdgates.inc"; qubit[6] q;)qasm") +
            gates,
        environment, options, budget, budget);
  }
}

TEST_F(CompilerPipelineTest, BalanceDiagonalDepthOnRing) {
  const auto environment =
      cliffordEnvironment(5, {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 0}});
  const CompilationOptions options{.seed = 95, .mapping = {.trials = 8}};
  const auto check = [&](StringRef gates, size_t maxGates, size_t maxDepth) {
    checkNativeCircuit(
        R"(OPENQASM 3.0; include "stdgates.inc"; qubit[5] q; h q;)" +
            gates.str(),
        environment, options, maxGates, maxDepth);
  };
  // Each pair depends on the previous one. A sweep fits in 14 layers.
  constexpr auto serial = R"(
cx q[0],q[1]; p(0.13) q[1]; cx q[0],q[1];
rzz(0.29) q[1],q[2]; rzz(0.31) q[2],q[3]; rzz(0.35) q[3],q[4];
rzz(0.37) q[4],q[0]; rzz(0.41) q[0],q[2]; rzz(0.43) q[2],q[4];
rzz(0.47) q[4],q[1]; rzz(0.51) q[1],q[3]; rzz(0.53) q[3],q[0];
)";
  check(serial, 20, 14);
  // The final Z belongs to the first sweep. Reuse its path across the H gates.
  check(std::string(serial) + "z q[1]; h q;" + serial, 40, 28);
  // The parallel ordering saves two layers but uses three more CZs.
  check(R"(
rzz(0.348) q[1],q[4]; rzz(0.348) q[2],q[3];
rzz(0.348) q[0],q[1]; rzz(0.348) q[3],q[4];
rzz(0.348) q[0],q[2]; rzz(0.348) q[3],q[1];
rzz(0.348) q[0],q[3]; rzz(0.348) q[4],q[2];
rzz(0.348) q[0],q[4]; rzz(0.348) q[1],q[2];
)",
        20, 14);
}

TEST_F(CompilerPipelineTest, RoutePairLayersOnLine) {
  // The program uses only eight of the nine sites.
  const auto environment = cliffordEnvironment(
      9, {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 7}, {7, 8}});
  const CompilationOptions options{.seed = 42, .mapping = {.trials = 8}};
  std::string source;
  llvm::raw_string_ostream stream(source);
  stream << "OPENQASM 3.0; include \"stdgates.inc\"; qubit[8] q;";
  const auto layer = [&](ArrayRef<std::pair<size_t, size_t>> pairs) {
    stream << "ry(0.13) q;";
    for (const auto& [a, b] : pairs) {
      stream << "cx q[" << a << "],q[" << b << "]; ry(0.23) q[" << a
             << "]; rz(0.27) q[" << b << "]; cx q[" << a << "],q[" << b << "];";
    }
  };
  layer({{0, 6}, {1, 3}, {2, 7}, {4, 5}});
  layer({{0, 4}, {1, 7}, {2, 6}, {3, 5}});
  layer({{0, 5}, {1, 2}, {3, 4}, {6, 7}});
  layer({{0, 2}, {1, 4}, {3, 7}, {5, 6}});

  // Four layers of eight CX gates. Fourteen SWAPs add at most eighteen
  // levels when disjoint edges run in parallel.
  checkNativeCircuit(source, environment, options, 32 + 3 * 14, 8 + 3 * 6);

  // The layer plan leads by more than two SWAPs before synthesis. Fusion
  // along the previous route saves one more CX than the plan.
  const auto line =
      cliffordEnvironment(6, {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}});
  checkNativeCircuit(R"(OPENQASM 3.0; include "stdgates.inc"; qubit[6] q;
    rzz(0.3) q[1],q[3]; rzz(0.3) q[0],q[5]; cz q[2],q[4];
    cz q[5],q[1]; cx q[0],q[4]; rz(0.3) q[2]; cx q[3],q[2];
    cx q[1],q[4]; cx q[5],q[0]; rz(0.3) q[0]; cx q[5],q[0];
    cz q[0],q[2]; rz(0.3) q[1]; cx q[3],q[1]; cx q[4],q[5];
    cz q[2],q[5]; cx q[0],q[1]; cz q[4],q[3];
    rz(0.3) q[1]; cx q[2],q[1]; cz q[4],q[3]; cx q[2],q[4];
    rzz(0.3) q[1],q[3]; cx q[0],q[1]; rz(0.3) q[1]; cx q[0],q[1];
    cx q[3],q[2];)",
                     line, options, 42, 25);

  // The runner-up starts after the winner. Refining it saves one CX.
  checkNativeCircuit(R"(OPENQASM 3.0; include "stdgates.inc"; qubit[6] q;
    cp(0.3) q[2],q[1]; cz q[2],q[4]; cz q[0],q[4]; cp(0.3) q[3],q[5];
    cz q[4],q[3]; cz q[0],q[1]; cx q[1],q[5];)",
                     line, options, 15, 15);
}

TEST_F(CompilerPipelineTest, CompactRepeatedInteractionsOnLine) {
  const auto check = [&](ArrayRef<size_t> cycle, size_t maxGates,
                         size_t maxDepth) {
    const auto width = cycle.size();
    SCOPED_TRACE(width);
    std::vector<CompilerTarget::Coupling> couplings;
    for (size_t site = 1; site < width; ++site) {
      couplings.emplace_back(site - 1, site);
    }
    using Capability = CompilerTarget::OperationCapability;
    const TargetEnvironment environment(
        llvm::cantFail(CompilerTarget::create(
            width, CompilerTarget::Connectivity::fromCouplings(couplings),
            CompilerTarget::NativeOperations::fromOperations({
                llvm::cantFail(Capability::create("rz", 1, 1)),
                llvm::cantFail(Capability::create("sx", 1, 0)),
                llvm::cantFail(Capability::create("cz", 2, 0)),
                llvm::cantFail(Capability::create("gphase", 0, 1)),
            }))),
        makePayloadSpecification());

    std::string source;
    llvm::raw_string_ostream stream(source);
    stream << "OPENQASM 3.1; include \"stdgates.inc\"; qubit[" << width
           << "] q;";
    stream << "ry(0.13) q;";
    stream << "swap q[0], q[1];";
    for (size_t round = 0; round < 2; ++round) {
      for (auto [index, a] : llvm::enumerate(cycle)) {
        const auto b = cycle[(index + 1) % width];
        stream << "cx q[" << a << "], q[" << b << "]; ry(0.23) q[" << b << "];";
      }
    }

    const CompilationOptions options{
        .seed = 42,
        .mapping = {.trials = 2, .iterations = 1},
    };
    checkNativeCircuit(source, environment, options, maxGates, maxDepth,
                       /*twoQubitOnly=*/true);
  };
  // Compact placement shortens the route around the eight-qubit cycle.
  check({1, 0, 2, 4, 5, 6, 3, 7}, 49, 46);
  // On the shorter cycle, saving two CZ gates serializes more of them.
  check({4, 0, 1, 3, 5, 2, 6}, 42, 42);
}

TEST_F(CompilerPipelineTest, PreferCalibratedNativeLayout) {
  using Capability = CompilerTarget::OperationCapability;
  using Tuple = CompilerTarget::SiteTuple;
  for (const bool right : {false, true}) {
    SCOPED_TRACE(right);
    // Either edge fits. Flipping only the calibration must flip the choice.
    const auto target = llvm::cantFail(CompilerTarget::create(
        3, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}}),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create("sx", 1, 0)),
            llvm::cantFail(Capability::create("rz", 1, 1)),
            llvm::cantFail(Capability::create("x", 1, 0)),
            llvm::cantFail(Capability::create(
                "cz", 2, 0,
                {
                    llvm::cantFail(
                        Tuple::create({0, 1}, {}, right ? 0.9 : 0.99)),
                    llvm::cantFail(
                        Tuple::create({2, 1}, {}, right ? 0.99 : 0.9)),
                })),
            llvm::cantFail(Capability::create("gphase", 0, 1)),
        })));
    auto qc = QCProgram::fromOpenQASMString(
        R"(OPENQASM 3; include "stdgates.inc"; qubit[2] q; ry(0.7) q[0]; cz q[0], q[1]; swap q[0], q[1];)");
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    MQT_ASSERT_SUCCESS(program);
    auto input = program->copy();
    ASSERT_TRUE(succeeded(program->compileForTarget(
        TargetEnvironment(target, makePayloadSpecification()), {.seed = 42})));
    auto layout = mlir::mqt::QubitLayout::fromAttr(
        program->module()->getAttr("mqt.layout"),
        [&] { return program->module()->emitError(); });
    ASSERT_TRUE(succeeded(layout));
    ASSERT_EQ(layout->initial.size(), 3U);
    EXPECT_EQ(layout->initial[2], right ? 0 : 2);
    checkPlacedUnitary(input.module(), program->module(), *layout);
  }
}

TEST_F(CompilerPipelineTest, CombineGateAndReadoutCalibrations) {
  using Capability = CompilerTarget::OperationCapability;
  using Tuple = CompilerTarget::SiteTuple;
  const auto check = [&](std::optional<double> fidelity, bool overlap,
                         int64_t expected) {
    std::vector<Capability> operations;
    if (overlap) {
      // The exporter picks this capability first on site 1.
      operations.push_back(llvm::cantFail(Capability::create(
          "x", 1, 0, {llvm::cantFail(Tuple::create({1}, {}, 0.1))})));
    }
    operations.push_back(llvm::cantFail(
        Capability::create("x", 1, 0,
                           {
                               llvm::cantFail(Tuple::create({0}, {}, 0.95)),
                               llvm::cantFail(Tuple::create({1}, {}, fidelity)),
                           })));
    operations.push_back(llvm::cantFail(
        Capability::create("measure", 1, 0,
                           {
                               llvm::cantFail(Tuple::create({0}, {}, 0.9)),
                               llvm::cantFail(Tuple::create({1}, {}, 0.99)),
                           })));
    const auto target = llvm::cantFail(CompilerTarget::create(
        2, CompilerTarget::Connectivity::fromCouplings({{0, 1}}),
        CompilerTarget::NativeOperations::fromOperations(operations)));
    auto qc = QCProgram::fromOpenQASMString(
        R"(OPENQASM 3; include "stdgates.inc"; qubit q; bit c; x q; c=measure q;)");
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    MQT_ASSERT_SUCCESS(program);
    ASSERT_TRUE(succeeded(program->compileForTarget(
        TargetEnvironment(target, makePayloadSpecification()), {.seed = 42})));
    auto layout = mlir::mqt::QubitLayout::fromAttr(
        program->module()->getAttr("mqt.layout"),
        [&] { return program->module()->emitError(); });
    ASSERT_TRUE(succeeded(layout));
    EXPECT_EQ(layout->initial.front(), expected);
  };
  // Site 1 wins on readout, unless its gate is worse or unknown.
  check(0.90, false, 1);
  check(0.80, false, 0);
  check(std::nullopt, false, 0);
  check(0.99, true, 0);
}

TEST_F(CompilerPipelineTest, MapDenseCliffordOnCalibratedGraph) {
  const auto check = [&](size_t width, ArrayRef<CompilerTarget::Coupling> edges,
                         size_t maxGates, size_t maxDepth, bool split = false) {
    SCOPED_TRACE(width);
    using Capability = CompilerTarget::OperationCapability;
    using SiteTuple = CompilerTarget::SiteTuple;
    std::vector<SiteTuple> placements;
    for (auto [i, edge] : llvm::enumerate(edges)) {
      const auto [a, b] = edge;
      const auto fidelity = 0.985 + 0.001 * static_cast<double>(i);
      placements.push_back(
          llvm::cantFail(SiteTuple::create({a, b}, {}, fidelity)));
      placements.push_back(
          llvm::cantFail(SiteTuple::create({b, a}, {}, fidelity)));
    }
    const TargetEnvironment environment(
        llvm::cantFail(CompilerTarget::create(
            width, CompilerTarget::Connectivity::fromCouplings(edges),
            CompilerTarget::NativeOperations::fromOperations({
                llvm::cantFail(Capability::create("sx", 1, 0)),
                llvm::cantFail(Capability::create("rz", 1, 1)),
                llvm::cantFail(Capability::create("x", 1, 0)),
                llvm::cantFail(
                    Capability::create("cz", 2, 0, std::move(placements))),
                llvm::cantFail(Capability::create("gphase", 0, 1)),
            }))),
        makePayloadSpecification());
    std::string source;
    llvm::raw_string_ostream stream(source);
    stream << "OPENQASM 3.0; include \"stdgates.inc\"; qubit[" << width
           << "] q; gphase(0.37);";
    stream << "ry(0.13) q;";
    for (size_t round = 0; round < (split ? 6U : 3U); ++round) {
      if (round == 3) {
        stream << "barrier q;";
      }
      for (size_t a = 0; a < width; ++a) {
        for (size_t b = a + 1; b < width; ++b) {
          stream << "cx q[" << a << "], q[" << b << "]; h q[" << b << "]; s q["
                 << a << "];";
        }
      }
    }

    // A non-Clifford rotation still fits the tableau planner's budget.
    if (!split && width == 4) {
      stream << "rz(0.37) q[0];";
    }
    const CompilationOptions options{
        .seed = 42,
        .mapping = {.trials = 4, .iterations = 1},
    };
    checkNativeCircuit(source, environment, options, maxGates, maxDepth,
                       /*twoQubitOnly=*/false);
  };
  // Reducing the entanglers leaves more local rotations on the line.
  check(4, {{0, 1}, {1, 2}, {2, 3}}, 11, 33);
  // Neither block alone covers the full circuit.
  check(4, {{0, 1}, {1, 2}, {2, 3}}, 22, 65, /*split=*/true);
  // On a grid the rewrite saves a CZ at equal two-qubit depth, but its
  // extra single-qubit gates increase the full depth from 61 to 64.
  check(6, {{0, 1}, {1, 2}, {3, 4}, {4, 5}, {0, 3}, {1, 4}, {2, 5}}, 29, 64);
}

TEST_F(CompilerPipelineTest, CliffordRegionPreservesCoherentPhase) {
  const auto source =
      R"(OPENQASM 3.0; include "stdgates.inc"; qubit[3] q;)" + cliffordCycle();
  for (StringRef mode : {"directed", "calibrated", "all-to-all"}) {
    SCOPED_TRACE(mode.str());
    const auto target = cliffordTarget(mode);
    const bool mixed = mode == "directed";
    // Conjugating RX through the triangle makes a three-site rotation.
    const auto* const rotations =
        mixed ? "rx(0.037) q[0]; rz(-0.23) q[0];" : "";
    auto qc = QCProgram::fromOpenQASMString(
        source + rotations +
        "cz q[0], q[1]; cz q[1], q[2]; cz q[2], q[0]; x q;");
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    ASSERT_TRUE(succeeded(program));
    auto expected = program->copy();
    ASSERT_TRUE(succeeded(program->compileForTarget(
        TargetEnvironment(target, makePayloadSpecification()))));
    // Three entanglers suffice for the triangle and four for parity.
    EXPECT_LE(program->inspect().numTwoQubitGates, mixed                  ? 7U
                                                   : mode == "all-to-all" ? 3U
                                                                          : 9U);
    auto layout = mlir::mqt::QubitLayout::fromAttr(
        program->module()->getAttr("mqt.layout"),
        [&] { return program->module().emitError(); });
    ASSERT_TRUE(succeeded(layout));
    ASSERT_EQ(layout->initial.size(), 3U);
    checkPlacedUnitary(expected.module(), program->module(), *layout);
  }
}

TEST_F(CompilerPipelineTest, CliffordPermutationPreservesPhaseAndLayout) {
  // The CX exchange is recovered first. A second exchange in the CZ basis
  // completes a three-cycle. (HS)^3 contributes a scalar phase of pi/4.
  for (const bool perturbed : {false, true}) {
    SCOPED_TRACE(perturbed);
    auto qc = QCProgram::fromOpenQASMString(
        std::string(R"qasm(OPENQASM 3; include "stdgates.inc"; qubit[3] q;
          cx q[0], q[1]; cx q[1], q[0]; cx q[0], q[1];
          h q[2]; cz q[1], q[2]; h q[2];
          h q[1]; s q[1]; h q[1]; s q[1]; h q[1]; s q[1];)qasm") +
        (perturbed ? "ry(1e-7) q[1];" : "") +
        "h q[1]; cz q[2], q[1]; h q[1]; h q[2]; cz q[1], q[2]; h q[2]; "
        "rx(0.37) q[2];");
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    MQT_ASSERT_SUCCESS(program);
    auto expected = program->copy();
    ASSERT_TRUE(succeeded(program->compileForTarget(TargetEnvironment(
        cliffordTarget("all-to-all"), makePayloadSpecification()))));
    EXPECT_EQ(program->inspect().numTwoQubitGates != 0, perturbed);
    auto layout = mlir::mqt::QubitLayout::fromAttr(
        program->module()->getAttr("mqt.layout"),
        [&] { return program->module()->emitError(); });
    ASSERT_TRUE(succeeded(layout));
    ASSERT_EQ(layout->initial.size(), 3U);
    checkPlacedUnitary(expected.module(), program->module(), *layout);
  }
}

TEST_F(CompilerPipelineTest, CliffordSynthesisRespectsTerminalReadout) {
  for (bool restricted : {false, true}) {
    SCOPED_TRACE(restricted);
    const auto target = cliffordTarget(restricted ? "restricted" : "directed");
    auto qc = QCProgram::fromOpenQASMString(
        R"(OPENQASM 3; include "stdgates.inc"; qubit[3] q; bit c;)" +
        cliffordCycle() +
        "cz q[0], q[1]; cz q[1], q[2]; cz q[2], q[0]; x q; "
        "c = measure q[0]; gphase(0.23);");
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    MQT_ASSERT_SUCCESS(program);
    auto moduleOp = program->module();
    const TargetEnvironment environment(target, makePayloadSpecification());
    const CompilationOptions options{.seed = 42, .mapping = {.trials = 8}};
    attachTargetEnvironment(moduleOp, environment);
    PassManager pm(moduleOp.getContext());
    pm.addPass(createLowerForTargetPass(options.mapping));
    ASSERT_TRUE(succeeded(runWithCompilationOptions(pm, moduleOp, options)));
    if (!restricted) {
      EXPECT_LE(program->inspect().numTwoQubitGates, 3U);
      continue;
    }
    auto layout = mlir::mqt::QubitLayout::fromAttr(
        moduleOp->getAttr("mqt.layout"), [&] { return moduleOp.emitError(); });
    ASSERT_TRUE(succeeded(layout));
    ASSERT_EQ(layout->initial.size(), 3U);
    const auto site = layout->initial.front();
    EXPECT_EQ(layout->routing ? (*layout->routing)[site] : site, 2);
  }
}

TEST_F(CompilerPipelineTest, TargetLayoutRecoversRoutedUnitary) {
  for (const llvm::StringRef mode :
       {"routed", "placed", "indexed", "synthesis"}) {
    SCOPED_TRACE(mode.str());
    for (const auto* gates : {
             "h q[0]; rx(0.3) q[1]; rz(0.7) q[3]; "
             "cx q[0], q[3]; cx q[1], q[3];",
             "h q[0]; rx(0.3) q[1]; rz(0.7) q[3]; "
             "swap q[0], q[2]; cx q[0], q[3]; cx q[1], q[3];",
             "h q[0]; rx(0.3) q[2]; rz(0.7) q[3]; "
             "cx q[0], q[3]; cx q[2], q[3]; cx q[0], q[2]; "
             "swap q[0], q[2]; ry(0.41) q[0]; "
             "swap q[2], q[3]; h q[2];",
         }) {
      SCOPED_TRACE(gates);
      const auto source =
          std::string("OPENQASM 3.1; include \"stdgates.inc\"; qubit[4] q; ") +
          gates;
      const auto target = llvm::cantFail(CompilerTarget::create(
          4,
          mode == "routed" ? CompilerTarget::Connectivity::fromCouplings(
                                 {{0, 1}, {1, 2}, {2, 3}})
                           : CompilerTarget::Connectivity::allToAll(),
          CompilerTarget::NativeOperations::unrestricted()));
      auto qc = QCProgram::fromOpenQASMString(source);
      MQT_ASSERT_SUCCESS(qc);
      auto program = std::move(*qc).intoQCO();
      ASSERT_TRUE(mlir::succeeded(program));
      auto expected = program->copy();
      const auto payload = llvm::cantFail(PayloadSpecification::create(
          {
              .id = "qir",
              .version = "2.1.0",
              .profile = mode == "indexed" ? "adaptive" : "base",
              .encoding = PayloadEncoding::Binary,
          },
          {}, true));
      const TargetEnvironment environment(target, payload);
      ASSERT_TRUE(mlir::succeeded(
          mode == "synthesis" ? program->synthesizeForTarget(environment)
                              : program->compileForTarget(environment)));
      auto layout = mlir::mqt::QubitLayout::fromAttr(
          program->module()->getAttr("mqt.layout"),
          [&] { return program->module().emitError(); });
      ASSERT_TRUE(succeeded(layout));
      EXPECT_EQ(layout->initial.size(), 4);
      // Explicit graphs may route with the source SWAPs instead.
      if (mode != "routed" && llvm::StringRef(gates).contains("swap")) {
        ASSERT_TRUE(layout->routing);
      }
      checkPlacedUnitary(expected.module(), program->module(), *layout);
      EXPECT_EQ(program->str().find("source_qubit_"), std::string::npos);
    }
  }
}

TEST_F(CompilerPipelineTest, TargetCompilationComposesCircuitLayout) {
  // Program qubit i starts on circuit wire initial[i]; the circuit leaves it on
  // wire routing[initial[i]], as for an imported Qiskit layout.
  const mlir::mqt::QubitLayout circuit{
      .initial = {1, 2, 0},
      .routing = std::vector<int64_t>{2, 0, 1},
      .inputCount = 3,
  };
  const auto finalPosition = [](const mlir::mqt::QubitLayout& layout,
                                size_t qubit) {
    const auto position = layout.initial[qubit];
    return layout.routing ? (*layout.routing)[position] : position;
  };
  for (const bool line : {false, true}) {
    SCOPED_TRACE(line);
    // The fourth site stays idle, so placement chooses among free sites.
    const auto target = llvm::cantFail(CompilerTarget::create(
        4,
        line ? CompilerTarget::Connectivity::fromCouplings(
                   {{0, 1}, {1, 2}, {2, 3}})
             : CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::unrestricted()));
    std::array<mlir::mqt::QubitLayout, 2> layouts;
    for (const bool imported : {false, true}) {
      auto qc = QCProgram::fromOpenQASMString(
          R"qasm(OPENQASM 3.1; include "stdgates.inc"; qubit[3] q;
          h q[0]; swap q[0], q[1]; cx q[1], q[2]; swap q[0], q[2];)qasm");
      MQT_ASSERT_SUCCESS(qc);
      auto program = std::move(*qc).intoQCO();
      ASSERT_TRUE(succeeded(program));
      if (imported) {
        program->module()->setAttr(
            "mqt.layout", circuit.toAttr(program->module().getContext()));
      }
      const TargetEnvironment environment(target, makePayloadSpecification());
      if (imported) {
        auto encoded = std::move(*program).intoJeff();
        ASSERT_TRUE(succeeded(encoded));
        auto input = JeffProgram::fromBytes(encoded->toBytes());
        MQT_ASSERT_SUCCESS(input);
        auto compiled = runDefaultPipeline(
            std::move(*input), ProgramFormat::Jeff, environment, {.seed = 42});
        MQT_ASSERT_SUCCESS(compiled);
        auto received =
            JeffProgram::fromBytes(std::get<JeffProgram>(*compiled).toBytes());
        MQT_ASSERT_SUCCESS(received);
        program = std::move(*received).intoQCO();
        ASSERT_TRUE(succeeded(program));
      } else {
        ASSERT_TRUE(
            succeeded(program->compileForTarget(environment, {.seed = 42})));
      }
      auto layout = mlir::mqt::QubitLayout::fromAttr(
          program->module()->getAttr("mqt.layout"),
          [&] { return program->module().emitError(); });
      ASSERT_TRUE(succeeded(layout));
      layouts[imported ? 1 : 0] = std::move(*layout);
    }
    // Compilation is identical; only the published layout composes the input.
    const auto& [plain, composed] = layouts;
    EXPECT_EQ(composed.inputCount, circuit.inputCount);
    for (size_t qubit = 0; qubit < 3; ++qubit) {
      const auto wire = static_cast<size_t>(circuit.initial[qubit]);
      EXPECT_EQ(composed.initial[qubit], plain.initial[wire]);
      EXPECT_EQ(
          finalPosition(composed, qubit),
          finalPosition(plain, static_cast<size_t>((*circuit.routing)[wire])));
    }
  }
}

TEST_F(CompilerPipelineTest, JeffExchangePreservesLayoutUntilOptimization) {
  auto program = QCOProgram::fromMLIRString(R"mlir(
    module attributes {mqt.layout = {
      initial = array<i64: 1, 2, 0>, routing = array<i64: 1, 0, 2>,
      sites = array<i64: 7, 19, 9007199254740993>, input_count = 2 : i64
    }} {
      func.func @main() attributes {mqt.entry_point} {
        %q = qco.static 19 : !qco.qubit
        %x = qco.x %q : !qco.qubit
        %r = qco.reset %x : !qco.qubit
        qco.sink %r : !qco.qubit
        return
      }
    })mlir");
  MQT_ASSERT_SUCCESS(program);
  auto exchange = std::move(*program).intoJeff();
  ASSERT_TRUE(succeeded(exchange));
  ASSERT_TRUE(succeeded(exchange->cleanup()));
  auto received = JeffProgram::fromBytes(exchange->toBytes());
  MQT_ASSERT_SUCCESS(received);
  auto restored = received->copy().intoQCO();
  ASSERT_TRUE(succeeded(restored));
  auto layout = mlir::mqt::QubitLayout::fromAttr(
      restored->module()->getAttr("mqt.layout"),
      [&] { return restored->module().emitError(); });
  ASSERT_TRUE(succeeded(layout));
  EXPECT_EQ(layout->inputCount, 2);
  ASSERT_TRUE(layout->sites && layout->routing);
  EXPECT_EQ(layout->sites->at(layout->initial.at(0)), 19);
  EXPECT_EQ(layout->sites->at(layout->routing->at(layout->initial.at(0))), 7);
  EXPECT_EQ(layout->sites->at(layout->routing->at(layout->initial.at(1))),
            9007199254740993LL);

  // A second exchange after untargeted optimization must not revive the layout.
  auto optimized =
      runDefaultPipeline(std::move(*received), ProgramFormat::Jeff);
  MQT_ASSERT_SUCCESS(optimized);
  auto after = std::move(std::get<JeffProgram>(*optimized)).intoQCO();
  ASSERT_TRUE(succeeded(after));
  EXPECT_FALSE(after->module()->hasAttr("mqt.layout"));
}

TEST_F(CompilerPipelineTest, TargetLayoutRejectsInvalidInputRoots) {
  for (const auto& [body, expected] : {
           std::pair{R"mlir(
             %q = qco.alloc {mqt.source_qubit_indices = array<i64: 0>} : !qco.qubit
             qco.sink %q : !qco.qubit
           )mlir",
                     "layout preparation requires input without source tags"},
           std::pair{R"mlir(
             %q = qco.static 1 : !qco.qubit
             qco.sink %q : !qco.qubit
           )mlir",
                     "target does not contain static site 1"},
       }) {
    SCOPED_TRACE(body);
    auto program = QCOProgram::fromMLIRString(
        std::string(
            "module { func.func @main() attributes {mqt.entry_point} {") +
        body + "return } }");
    MQT_ASSERT_SUCCESS(program);
    std::string diagnostics;
    EXPECT_FALSE(compileForTargetWithDiagnostics(
        *program, makePayloadSpecification(), diagnostics));
    EXPECT_TRUE(StringRef(diagnostics).contains(expected)) << diagnostics;
    EXPECT_FALSE(program->module()->hasAttr("mqt.layout"));
  }
}

TEST_F(CompilerPipelineTest, TargetCompilationRejectsExistingLayout) {
  auto qc = QCProgram::fromOpenQASMString("OPENQASM 3.1; qubit q;");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(program));
  program->module()->setAttr("mqt.layout",
                             mlir::mqt::QubitLayout{
                                 .initial = {1, 0},
                                 .inputCount = 1,
                             }
                                 .toAttr(program->module().getContext()));
  const auto target = llvm::cantFail(
      CompilerTarget::create(1, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const TargetEnvironment environment(target, makePayloadSpecification());
  EXPECT_TRUE(mlir::failed(program->compileForTarget(environment)));
  EXPECT_TRUE(mlir::failed(program->synthesizeForTarget(environment)));
  EXPECT_TRUE(program->module()->hasAttr("mqt.layout"));
}

TEST_F(CompilerPipelineTest, TargetSynthesisRecordsInitialLayout) {
  auto qc = QCProgram::fromOpenQASMString("OPENQASM 3.1; qubit q; x q;");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(program));
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  ASSERT_TRUE(mlir::succeeded(program->synthesizeForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));
  auto layout = mlir::mqt::QubitLayout::fromAttr(
      program->module()->getAttr("mqt.layout"),
      [&] { return program->module().emitError(); });
  ASSERT_TRUE(succeeded(layout));
  EXPECT_EQ(layout->initial, (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(layout->inputCount, 1);
}

TEST_F(CompilerPipelineTest, QCOProgramCompilesForTarget) {
  auto qc = QCProgram::fromOpenQASMString(qasm::multipleControlledX);
  MQT_ASSERT_SUCCESS(qc);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));

  const auto target = makeSparseUCZTarget(true);
  const auto payload = makePayloadSpecification();
  const TargetEnvironment targetEnvironment(target, payload);
  // The supplied environment must replace stale metadata before all passes.
  attachTargetEnvironment(
      qco->module(), TargetEnvironment(makeSparseUCZTarget(false), payload));
  ASSERT_TRUE(mlir::succeeded(qco->compileForTarget(targetEnvironment)));

  auto compiled = qco->module();
  const auto environment = compiled->getAttrOfType<mlir::mqt::TargetEnvAttr>(
      mlir::mqt::TargetEnvAttr::name);
  ASSERT_TRUE(environment);
  EXPECT_EQ(environment.getPayloadSpecification(),
            payload.materialize(*compiled.getContext()));

  size_t numStatic = 0;
  size_t numDynamic = 0;
  size_t numSwaps = 0;
  size_t numHigherArity = 0;
  compiled.walk([&](Operation* operation) {
    if (auto staticOp = dyn_cast<qco::StaticOp>(operation)) {
      ++numStatic;
      EXPECT_TRUE(llvm::is_contained(
          target.siteIds(),
          static_cast<CompilerTarget::SiteId>(staticOp.getIndex())));
    }
    numDynamic += isa<qco::AllocOp, qtensor::AllocOp>(operation);
    numSwaps += isa<qco::SWAPOp>(operation);
    if (auto unitary = dyn_cast<qco::UnitaryOpInterface>(operation);
        unitary && unitary.getNumQubits() > 2) {
      ++numHigherArity;
    }
  });
  EXPECT_EQ(numStatic, 3);
  EXPECT_EQ(numDynamic, 0);
  EXPECT_EQ(numSwaps, 0);
  EXPECT_EQ(numHigherArity, 0);
}

TEST_F(CompilerPipelineTest, TargetCompilationShrinksTensorAfterUnrolling) {
  constexpr llvm::StringLiteral source = R"qasm(
OPENQASM 3.0;
include "stdgates.inc";
qubit[8] q;
bit[2] c;
for int i in [2:3] { x q[i]; }
c[0] = measure q[2];
c[1] = measure q[3];
)qasm";
  for (const bool routing : {false, true}) {
    SCOPED_TRACE(routing);
    auto qc = QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(program));
    const auto target = llvm::cantFail(CompilerTarget::create(
        2,
        routing ? CompilerTarget::Connectivity::fromCouplings({{0, 1}})
                : CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::unrestricted()));
    ASSERT_TRUE(mlir::succeeded(program->compileForTarget(
        TargetEnvironment(target, makeControlPayloadSpecification({})))));
    size_t qubits = 0;
    program->module().walk([&](qco::StaticOp) { ++qubits; });
    EXPECT_EQ(qubits, 2);
    const auto outcomes =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 42);
    ASSERT_TRUE(succeeded(outcomes));
    ASSERT_EQ(outcomes->size(), 1);
    EXPECT_EQ(outcomes->begin()->first, "11");
  }
}

TEST_F(CompilerPipelineTest, OverCapacityInputsCompileWithoutLayout) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %tensor = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
      %rest, %q = qtensor.extract %tensor[%c0] : tensor<2x!qco.qubit>
      %out = qco.x %q : !qco.qubit
      qco.sink %out : !qco.qubit
      qtensor.dealloc %rest : tensor<2x!qco.qubit>
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  const auto target = llvm::cantFail(
      CompilerTarget::create(1, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  ASSERT_TRUE(mlir::succeeded(
      program->compileForTarget(TargetEnvironment(target, payload))));
  EXPECT_FALSE(program->module()->hasAttr("mqt.layout"));
}

TEST_F(CompilerPipelineTest, PreplacedQubitWithoutIndexedPlacementHasNoLayout) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %q = qco.static 1 : !qco.qubit
      %out = qco.x %q : !qco.qubit
      qco.sink %out : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  const auto target = llvm::cantFail(
      CompilerTarget::create(2, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(
      TargetEnvironment(target, makePayloadSpecification()))));
  EXPECT_FALSE(program->module()->hasAttr("mqt.layout"));
  EXPECT_EQ(program->str().find("source_qubit_"), std::string::npos);
}

TEST_F(CompilerPipelineTest, StaticQubitsKeepTheirSitesOnExplicitTopology) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}}),
      CompilerTarget::NativeOperations::unrestricted()));
  for (const bool synthesisOnly : {false, true}) {
    for (const int secondSite : {1, 2}) {
      SCOPED_TRACE(synthesisOnly);
      SCOPED_TRACE(secondSite);
      auto program = QCOProgram::fromMLIRString(
          "module { func.func @main() attributes {mqt.entry_point} { "
          "%a = qco.static 0 : !qco.qubit "
          "%b = qco.static " +
          std::to_string(secondSite) +
          " : !qco.qubit "
          "%x, %y = qco.swap %a, %b : !qco.qubit, !qco.qubit "
          "qco.sink %x : !qco.qubit "
          "qco.sink %y : !qco.qubit return } }");
      MQT_ASSERT_SUCCESS(program);
      const TargetEnvironment environment(target, makePayloadSpecification());
      EXPECT_EQ(succeeded(synthesisOnly
                              ? program->synthesizeForTarget(environment)
                              : program->compileForTarget(environment)),
                secondSite == 1);
      if (secondSite == 1) {
        EXPECT_FALSE(program->module()->hasAttr("mqt.layout"));
        size_t sites = 0;
        program->module().walk([&](qco::StaticOp) { ++sites; });
        EXPECT_EQ(sites, 2);
      }
    }
  }
}

TEST_F(CompilerPipelineTest, BorrowingPreservesPreplacedExplicitTopology) {
  std::vector<CompilerTarget::Coupling> couplings{{0, 6}};
  for (size_t first = 0; first < 6; ++first) {
    for (size_t second = first + 1; second < 6; ++second) {
      couplings.emplace_back(first, second);
    }
  }
  const auto target = llvm::cantFail(CompilerTarget::create(
      7, CompilerTarget::Connectivity::fromCouplings(couplings),
      CompilerTarget::NativeOperations::fromOperations(
          makeSparseUCZTarget(true).operations())));
  const TargetEnvironment environment(target, makePayloadSpecification());
  auto moduleOp =
      QCOProgramBuilder::build(context.get(), [](QCOProgramBuilder& builder) {
        SmallVector<Value> data;
        for (size_t site = 0; site < 6; ++site) {
          data.push_back(builder.staticQubit(site));
        }
        auto ancilla = builder.h(builder.staticQubit(6));
        builder.mcx(ValueRange(data).drop_back(), data.back());
        // Keep the leaf-site ancilla live across the controlled gate.
        return SmallVector<Value>{builder.measure(ancilla).second};
      });
  auto input = QCOProgram::fromModule(context, std::move(moduleOp));
  ASSERT_TRUE(succeeded(input));
  EXPECT_TRUE(succeeded(input->compileForTarget(environment)));
}

TEST_F(CompilerPipelineTest, StaticNativeThreeQubitGateSurvives) {
  const auto native =
      llvm::cantFail(CompilerTarget::OperationCapability::create(
          "rccx", 3, 0,
          {llvm::cantFail(CompilerTarget::SiteTuple::create({0, 1, 2}))}));
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 2}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("measure", 1, 0)),
          native,
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("u", 1, 3)),
      })));
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main(%limit: index) attributes {mqt.entry_point} {
      %a = qco.static 0 : !qco.qubit
      %b = qco.static 1 : !qco.qubit
      %c = qco.static 2 : !qco.qubit
      %h = qco.h %a : !qco.qubit
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %loop:3 = scf.for %i = %zero to %limit step %one
          iter_args(%u = %h, %v = %b, %w = %c)
          -> (!qco.qubit, !qco.qubit, !qco.qubit) {
        %x, %y, %z = qco.rccx %u, %v, %w : !qco.qubit, !qco.qubit, !qco.qubit
        scf.yield %x, %y, %z : !qco.qubit, !qco.qubit, !qco.qubit
      }
      qco.sink %loop#0 : !qco.qubit
      qco.sink %loop#1 : !qco.qubit
      qco.sink %loop#2 : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  ASSERT_TRUE(mlir::succeeded(program->compileForTarget(TargetEnvironment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::QIRAdaptive))))));
  EXPECT_TRUE(program->str().find("qco.rccx") != std::string::npos);
  EXPECT_TRUE(StringRef(program->str()).contains("scf.for"));
  EXPECT_FALSE(program->module()->hasAttr("mqt.layout"));

  auto whileProgram = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main(%continue: i1) attributes {mqt.entry_point} {
      %a = qco.static 0 : !qco.qubit
      %b = qco.static 1 : !qco.qubit
      %c = qco.static 2 : !qco.qubit
      %result:3 = scf.while (%u = %a, %v = %b, %w = %c)
          : (!qco.qubit, !qco.qubit, !qco.qubit)
          -> (!qco.qubit, !qco.qubit, !qco.qubit) {
        %x, %y, %z = qco.rccx %u, %v, %w : !qco.qubit, !qco.qubit, !qco.qubit
        scf.condition(%continue) %x, %y, %z
            : !qco.qubit, !qco.qubit, !qco.qubit
      } do {
      ^bb0(%u: !qco.qubit, %v: !qco.qubit, %w: !qco.qubit):
        %x, %y, %z = qco.rccx %u, %v, %w : !qco.qubit, !qco.qubit, !qco.qubit
        scf.yield %x, %y, %z : !qco.qubit, !qco.qubit, !qco.qubit
      }
      qco.sink %result#0 : !qco.qubit
      qco.sink %result#1 : !qco.qubit
      qco.sink %result#2 : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(whileProgram);
  ASSERT_TRUE(mlir::succeeded(whileProgram->compileForTarget(TargetEnvironment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::QIRAdaptive))))));
  EXPECT_TRUE(StringRef(whileProgram->str()).contains("scf.while"));
  EXPECT_NE(StringRef(whileProgram->str()).count("qco.rccx"), 0U);

  const auto allocatedTarget = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("measure", 1, 0)),
          llvm::cantFail(CompilerTarget::OperationCapability::create(
              "rccx", 3, 0,
              {
                  llvm::cantFail(CompilerTarget::SiteTuple::create({0, 1, 2})),
                  llvm::cantFail(CompilerTarget::SiteTuple::create({1, 0, 2})),
              })),
          llvm::cantFail(
              CompilerTarget::OperationCapability::create("u", 1, 3)),
      })));
  const TargetEnvironment allocatedEnvironment(
      allocatedTarget, llvm::cantFail(PayloadSpecification::forProgramFormat(
                           ProgramFormat::QIRAdaptive)));
  EXPECT_FALSE(allocatedEnvironment.supportsIndexedQubits());
  auto allocated = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit[3] q; "
      "h q[0]; for int i in [0:1] { rccx q[i], q[1-i], q[2]; h q[2]; }");
  MQT_ASSERT_SUCCESS(allocated);
  auto allocatedQCO = std::move(*allocated).intoQCO();
  ASSERT_TRUE(succeeded(allocatedQCO));
  ASSERT_TRUE(succeeded(allocatedQCO->compileForTarget(allocatedEnvironment)));
  size_t nativeGates = 0;
  allocatedQCO->module().walk([&](qco::RCCXOp) { ++nativeGates; });
  EXPECT_EQ(nativeGates, 2U);
  EXPECT_FALSE(StringRef(allocatedQCO->str()).contains("scf.for"));
}

TEST_F(CompilerPipelineTest, RestrictedNativeExtraDoesNotBlockDecomposition) {
  using Capability = CompilerTarget::OperationCapability;
  using Connectivity = CompilerTarget::Connectivity;
  const auto native = llvm::cantFail(Capability::create(
      "rccx", 3, 0,
      {llvm::cantFail(CompilerTarget::SiteTuple::create({0, 1, 2}))}));
  for (const auto& connectivity : {
           Connectivity::allToAll(),
           Connectivity::fromCouplings({{0, 1}, {1, 2}}),
       }) {
    const auto target = llvm::cantFail(CompilerTarget::create(
        3, connectivity,
        CompilerTarget::NativeOperations::fromOperations({
            native,
            llvm::cantFail(Capability::create("u", 1, 3)),
            llvm::cantFail(Capability::create("cz", 2, 0)),
            llvm::cantFail(Capability::create("measure", 1, 0)),
        })));
    auto result = runDefaultPipeline(
        llvm::cantFail(QCProgram::fromOpenQASMString(
            "OPENQASM 3; include \"stdgates.inc\"; qubit[3] q; bit[3] c; "
            "h q[0]; rccx q[2], q[1], q[0]; c = measure q;")),
        TargetEnvironment(target,
                          llvm::cantFail(PayloadSpecification::forProgramFormat(
                              ProgramFormat::OpenQASM3))));
    MQT_ASSERT_SUCCESS(result);
    EXPECT_FALSE(
        StringRef(std::get<OpenQASMProgram>(*result).source).contains("rccx"));
  }
}

TEST_F(CompilerPipelineTest, IndexedPlacementDecomposesRestrictedNativeExtras) {
  using Capability = CompilerTarget::OperationCapability;
  std::vector<CompilerTarget::SiteTuple> allSites;
  std::vector<CompilerTarget::SiteTuple> allPairs;
  std::vector<CompilerTarget::SiteTuple> forwardPairs;
  for (CompilerTarget::SiteId first = 0; first < 4; ++first) {
    allSites.push_back(
        llvm::cantFail(CompilerTarget::SiteTuple::create({first})));
    for (CompilerTarget::SiteId second = 0; second < 4; ++second) {
      if (first != second) {
        allPairs.push_back(
            llvm::cantFail(CompilerTarget::SiteTuple::create({first, second})));
        if (first < second) {
          forwardPairs.push_back(allPairs.back());
        }
      }
    }
  }
  const auto target = llvm::cantFail(CompilerTarget::create(
      4, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3, allSites)),
          llvm::cantFail(Capability::create("rxx", 2, 1, forwardPairs)),
          llvm::cantFail(Capability::create("cz", 2, 0, allPairs)),
          llvm::cantFail(Capability::create("measure", 1, 0, allSites)),
          llvm::cantFail(Capability::create(
              "rccx", 3, 0,
              {llvm::cantFail(CompilerTarget::SiteTuple::create({0, 2, 3}))})),
      })));
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::QIRAdaptive)));
  ASSERT_EQ(target.synthesisBasis()->entangler->gate,
            CompilerTarget::GateKind::RXX);
  ASSERT_TRUE(environment.supportsIndexedQubits());
  auto placed = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %a = qco.static 0 : !qco.qubit
      %b = qco.static 2 : !qco.qubit
      %c = qco.static 3 : !qco.qubit
      %x, %y, %z = qco.rccx %a, %b, %c : !qco.qubit, !qco.qubit, !qco.qubit
      qco.sink %x : !qco.qubit
      qco.sink %y : !qco.qubit
      qco.sink %z : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(placed);
  ASSERT_TRUE(succeeded(placed->compileForTarget(environment)));
  EXPECT_TRUE(StringRef(placed->str()).contains("qco.rccx"));
  auto placedQC = std::move(*placed).intoQC();
  MQT_ASSERT_SUCCESS(placedQC);
  auto placedQIR = std::move(*placedQC).intoQIR(QIRProfile::Adaptive);
  MQT_ASSERT_SUCCESS(placedQIR);
  auto input = QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; qubit[4] q; bit[4] c; "
      "h q[0]; for int repeat in [0:100000] { "
      "for int i in [0:1] { rccx q[i], q[2], q[3]; } } c = measure q;");
  MQT_ASSERT_SUCCESS(input);
  auto program = std::move(*input).intoQCO();
  MQT_ASSERT_SUCCESS(program);
  ASSERT_TRUE(succeeded(program->compileForTarget(environment)));
  size_t loops = 0;
  size_t nativeExtras = 0;
  program->module().walk([&](scf::ForOp) { ++loops; });
  program->module().walk([&](qco::RCCXOp) { ++nativeExtras; });
  EXPECT_EQ(loops, 2U);
  EXPECT_EQ(nativeExtras, 0U);
  auto qc = std::move(*program).intoQC();
  MQT_ASSERT_SUCCESS(qc);
  auto qir = std::move(*qc).intoQIR(QIRProfile::Adaptive);
  MQT_ASSERT_SUCCESS(qir);
  auto llvmIR = std::move(*qir).intoLLVMIR();
  MQT_ASSERT_SUCCESS(llvmIR);
  EXPECT_TRUE(StringRef(*llvmIR).contains("!\"backwards_branching\", i2 1"));
}

TEST_F(CompilerPipelineTest, PlacedRuntimePauliBranchExportsAdaptiveQIR) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::fromCouplings({{0, 1}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cx", 2, 0)),
          llvm::cantFail(Capability::create("gphase", 0, 1)),
      })));
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %limit = arith.constant 10 : index
      %factor = arith.constant 1.e-6 : f64
      %q0 = qco.static 0 : !qco.qubit
      %q1 = qco.static 1 : !qco.qubit
      %r:2 = scf.for %i = %c0 to %limit step %c1
          iter_args(%a = %q0, %b = %q1) -> (!qco.qubit, !qco.qubit) {
        %n = arith.index_cast %i : index to i64
        %f = arith.sitofp %n : i64 to f64
        %angle = arith.mulf %f, %factor : f64
        %x, %y = qco.rzz(%angle) %a, %b : !qco.qubit, !qco.qubit
        scf.yield %x, %y : !qco.qubit, !qco.qubit
      }
      qco.sink %r#0 : !qco.qubit
      qco.sink %r#1 : !qco.qubit
      return
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  const TargetEnvironment environment(target, payload);
  EXPECT_FALSE(environment.supportsIndexedQubits());
  ASSERT_TRUE(succeeded(program->compileForTarget(environment)));
  size_t branches = 0;
  program->module().walk([&](qco::IfOp) { ++branches; });
  EXPECT_EQ(branches, 1U);
  auto qc = std::move(*program).intoQC();
  MQT_ASSERT_SUCCESS(qc);
  auto qir = std::move(*qc).intoQIR(QIRProfile::Adaptive);
  MQT_ASSERT_SUCCESS(qir);
  auto llvmIR = std::move(*qir).intoLLVMIR();
  MQT_ASSERT_SUCCESS(llvmIR);
  EXPECT_TRUE(StringRef(*llvmIR).contains("fcmp"));
}

TEST_F(CompilerPipelineTest, ShareBasisAlongRuntimePauliRun) {
  using Capability = CompilerTarget::OperationCapability;
  for (StringRef name : {"cz", "cx", "ecr"}) {
    SCOPED_TRACE(name.str());
    const auto target = llvm::cantFail(CompilerTarget::create(
        4, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create("prx", 1, 2)),
            llvm::cantFail(Capability::create(name.str(), 2, 0)),
        })));
    constexpr llvm::StringLiteral source(R"mlir(module {
    func.func @main(%theta: f64 {mqt.input_name = "theta"},
                    %phi: f64 {mqt.input_name = "phi"}) attributes {mqt.entry_point} {
      %a = qco.static 0 : !qco.qubit
      %b = qco.static 1 : !qco.qubit
      %c = qco.static 2 : !qco.qubit
      %d = qco.static 3 : !qco.qubit
      %x, %b1 = qco.rzz(%theta) %a, %b : !qco.qubit, !qco.qubit
      %c1, %y = qco.rzz(%phi) %c, %x : !qco.qubit, !qco.qubit
      %z, %d1 = qco.rzz(%theta) %y, %d : !qco.qubit, !qco.qubit
      qco.sink %z : !qco.qubit
      qco.sink %b1 : !qco.qubit
      qco.sink %c1 : !qco.qubit
      qco.sink %d1 : !qco.qubit
      return
    }
  })mlir");
    for (StringRef gate : {"rzz", "rxx", "ryy"}) {
      SCOPED_TRACE(gate.str());
      auto program = QCOProgram::fromMLIRString(
          llvm::join(llvm::split(source, "rzz"), gate));
      MQT_ASSERT_SUCCESS(program);
      auto expected = program->copy();
      ASSERT_TRUE(succeeded(program->compileForTarget(TargetEnvironment(
          target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                      ProgramFormat::QIRAdaptive))))));
      size_t rotations = 0;
      program->module().walk([&](qco::ROp) { ++rotations; });
      // CZ needs one local rotation per product and two changes of basis.
      if (name == "cz") {
        EXPECT_LE(rotations, 5U);
      } else if (gate == "rxx") {
        // Both CX and ECR can generate XX directly.
        EXPECT_LE(rotations, 3U);
      }
      expectStaticUnitaryEqual(expected.module(), program->module(), 4, 1e-12,
                               {{0., 0.3}, {-0.41, 0.}, {1.8, -0.14}});
    }
  }
}

TEST_F(CompilerPipelineTest, RuntimePauliBranchExportsOpenQASM3) {
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("measure", 1, 0)),
          llvm::cantFail(Capability::create("u", 1, 3)),
          llvm::cantFail(Capability::create("cz", 2, 0)),
      })));
  constexpr auto source = R"mlir(module {
    func.func @main(%theta: f64 {mqt.input_name = "theta"}) attributes {mqt.entry_point} {
      %q0 = qco.static 0 : !qco.qubit
      %q1 = qco.static 1 : !qco.qubit
      %r0, %r1 = qco.rzz(%theta) %q0, %q1 : !qco.qubit, !qco.qubit
      qco.sink %r0 : !qco.qubit
      qco.sink %r1 : !qco.qubit
      return
    }
  })mlir";
  for (const bool branching : {false, true}) {
    std::vector<ProgramCapability> capabilities;
    if (branching) {
      capabilities.push_back(
          {.id = ProgramCapability::FORWARD_BRANCHING.str()});
    }
    auto payload = llvm::cantFail(PayloadSpecification::create(
        {.id = "openqasm", .version = "3.0"}, capabilities));
    auto program = QCOProgram::fromMLIRString(source);
    MQT_ASSERT_SUCCESS(program);
    ASSERT_TRUE(succeeded(
        program->compileForTarget(TargetEnvironment(target, payload))));
    size_t branches = 0;
    program->module().walk([&](qco::IfOp) { ++branches; });
    EXPECT_EQ(branches, branching ? 1U : 0U);
    auto qc = std::move(*program).intoQC();
    MQT_ASSERT_SUCCESS(qc);
    auto output = std::move(*qc).intoOpenQASM3();
    MQT_ASSERT_SUCCESS(output);
    EXPECT_TRUE(StringRef(output->source).contains("theta"));
    EXPECT_TRUE(StringRef(output->source).contains("cz "));
    EXPECT_EQ(StringRef(output->source).contains("if ("), branching);
    auto reparsed = QCProgram::fromOpenQASMString(output->source);
    MQT_ASSERT_SUCCESS(reparsed);
    EXPECT_TRUE(succeeded(verify(reparsed->module())));
  }
}

TEST_F(CompilerPipelineTest, CheckIndexedInteractionsBeforeQIRExport) {
  using Capability = CompilerTarget::OperationCapability;
  using Tuple = CompilerTarget::SiteTuple;
  const auto adaptive = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  for (StringRef control : {"i-1", "i+1", "i-2", "0"}) {
    SCOPED_TRACE(control.str());
    const bool star = control == "0";
    SmallVector<CompilerTarget::Coupling> edges;
    std::vector<Tuple> tuples;
    for (int64_t i = 1; i < 24; ++i) {
      edges.push_back({star ? 0 : i - 1, i});
      if (!star) {
        tuples.push_back(llvm::cantFail(Tuple::create({i - 1, i})));
      }
    }
    const auto target = llvm::cantFail(CompilerTarget::create(
        24, CompilerTarget::Connectivity::fromCouplings(edges),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create("prx", 1, 2)),
            llvm::cantFail(Capability::create("measure", 1, 0)),
            llvm::cantFail(Capability::create(star ? "cx" : "cz", 2, 0,
                                              std::move(tuples))),
        })));
    const std::string source = R"(
      OPENQASM 3; include "stdgates.inc";
      qubit[24] q; bit[24] c;
      h q[0]; for int i in [2:22] { cx q[)" +
                               control.str() + "],q[i]; } c = measure q;";
    auto compiled = runDefaultPipeline(
        llvm::cantFail(QCProgram::fromOpenQASMString(source)),
        TargetEnvironment(target, adaptive));
    MQT_ASSERT_SUCCESS(compiled);
    auto ir = std::get<QIRProgram>(std::move(*compiled)).intoLLVMIR();
    MQT_ASSERT_SUCCESS(ir);
    auto text = StringRef(*ir);
    if (control == "i-2") {
      // The line lacks these edges. Ordinary routing must take over.
      EXPECT_FALSE(text.contains("call void @__quantum__qis__cz__body(ptr %"));
    } else {
      EXPECT_EQ(text.count(star ? "call void @__quantum__qis__cx__body("
                                : "call void @__quantum__qis__cz__body("),
                1U);
      EXPECT_FALSE(
          text.contains("call void @__quantum__qis__measure__body(ptr %"));
    }
  }
}

TEST_F(CompilerPipelineTest, IndexedSweepRespectsUnrestrictedTargetCouplings) {
  const auto adaptive = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  SmallVector<CompilerTarget::Coupling> edges;
  for (int64_t i = 1; i < 24; ++i) {
    edges.push_back({i - 1, i});
  }
  const auto target = llvm::cantFail(CompilerTarget::create(
      24, CompilerTarget::Connectivity::fromCouplings(edges),
      CompilerTarget::NativeOperations::unrestricted()));
  // A nonlocal pair or a wider gate invalidates the indexed placement.
  for (StringRef extra :
       {"", "cx q[0],q[2];", "h q[5]; ccx q[0],q[5],q[21];"}) {
    SCOPED_TRACE(extra.str());
    const std::string source = R"(
      OPENQASM 3; include "stdgates.inc";
      qubit[24] q; bit[24] c;
      h q[0]; for int i in [1:23] { cx q[i-1],q[i]; }
    )" + extra.str() + " c = measure q;";
    auto compiled = runDefaultPipeline(
        llvm::cantFail(QCProgram::fromOpenQASMString(source)),
        TargetEnvironment(target, adaptive));
    MQT_ASSERT_SUCCESS(compiled);
    auto ir = std::get<QIRProgram>(std::move(*compiled)).intoLLVMIR();
    MQT_ASSERT_SUCCESS(ir);
    const auto text = StringRef(*ir);
    EXPECT_EQ(text.contains("call void @__quantum__qis__cx__body(ptr %"),
              extra.empty());
  }
}

TEST_F(CompilerPipelineTest, IndexedPlacementPreservesSparseSitesAndLoopBody) {
  auto program = QCOProgram::fromMLIRString(R"mlir(module {
    func.func @main() -> i1 attributes {mqt.entry_point} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %limit = arith.constant 100001 : index
      %tensor = qtensor.alloc(%c2) {mqt.register_name = "qubits"} : tensor<2x!qco.qubit>
      %result = scf.for %i = %c0 to %limit step %c1
          iter_args(%t = %tensor) -> tensor<2x!qco.qubit> {
        %slot = arith.remui %i, %c2 : index
        %rest, %q = qtensor.extract %t[%slot] : tensor<2x!qco.qubit>
        %out = qco.x %q : !qco.qubit
        %updated = qtensor.insert %out into %rest[%slot] : tensor<2x!qco.qubit>
        scf.yield %updated : tensor<2x!qco.qubit>
      }
      %rest, %q = qtensor.extract %result[%c0] : tensor<2x!qco.qubit>
      %out, %bit = qco.measure %q : !qco.qubit
      qco.sink %out : !qco.qubit
      qtensor.dealloc %rest : tensor<2x!qco.qubit>
      return %bit : i1
    }
  })mlir");
  MQT_ASSERT_SUCCESS(program);
  const auto target = llvm::cantFail(CompilerTarget::create(
      {
          llvm::cantFail(CompilerTarget::Site::create(7)),
          llvm::cantFail(CompilerTarget::Site::create(19)),
          llvm::cantFail(CompilerTarget::Site::create(42)),
      },
      CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::unrestricted()));
  auto qasmProgram = program->copy();
  // OpenQASM expands the loop. A short odd trip count checks the same parity.
  qasmProgram.module().walk([](scf::ForOp loop) {
    OpBuilder builder(loop);
    loop.setUpperBound(
        arith::ConstantIndexOp::create(builder, loop.getLoc(), 5));
  });
  const auto qasmPayload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::OpenQASM3));
  ASSERT_TRUE(mlir::succeeded(
      qasmProgram.compileForTarget(TargetEnvironment(target, qasmPayload))));
  const auto outcomes =
      qco::sample(mlir::mqt::getEntryPoint(qasmProgram.module()), 1, 42);
  ASSERT_TRUE(succeeded(outcomes));
  ASSERT_EQ(outcomes->size(), 1);
  EXPECT_EQ(outcomes->begin()->first, "1");
  auto qasmQC = std::move(qasmProgram).intoQC();
  ASSERT_TRUE(mlir::succeeded(qasmQC));
  auto qasm = std::move(*qasmQC).intoOpenQASM3();
  ASSERT_TRUE(mlir::succeeded(qasm));
  EXPECT_TRUE(StringRef(qasm->source).contains("$7"));
  EXPECT_FALSE(StringRef(qasm->source).contains("$42"));
  EXPECT_FALSE(StringRef(qasm->source).contains("for int"));
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  ASSERT_TRUE(mlir::succeeded(
      program->compileForTarget(TargetEnvironment(target, payload))));
  SmallVector<uint64_t> sites;
  size_t loops = 0;
  size_t gates = 0;
  program->module().walk(
      [&](qco::StaticOp op) { sites.push_back(op.getIndex()); });
  program->module().walk([&](scf::ForOp) { ++loops; });
  program->module().walk([&](qco::XOp) { ++gates; });
  EXPECT_EQ(sites, (SmallVector<uint64_t>{7, 19}));
  EXPECT_EQ(loops, 1);
  EXPECT_EQ(gates, 1);
  auto qc = std::move(*program).intoQC();
  ASSERT_TRUE(mlir::succeeded(qc));
  EXPECT_TRUE(StringRef(qc->str()).contains("mqt.register_name = \"qubits\""));
  auto qir = std::move(*qc).intoQIR(QIRProfile::Adaptive);
  ASSERT_TRUE(mlir::succeeded(qir));
  auto llvmIR = std::move(*qir).intoLLVMIR();
  ASSERT_TRUE(mlir::succeeded(llvmIR));
  EXPECT_TRUE(StringRef(*llvmIR).contains("\"required_num_qubits\"=\"20\""));
}

TEST_F(CompilerPipelineTest, IndexedPlacementRetainsTargetAndPayloadChecks) {
  constexpr auto source = "OPENQASM 3.0; include \"stdgates.inc\"; "
                          "qubit[2] q; bit[2] c; "
                          "for int i in [0:1] { x q[i]; } c = measure q;";
  using OperationCapability = CompilerTarget::OperationCapability;
  using Native = CompilerTarget::NativeOperations;
  const auto u = llvm::cantFail(OperationCapability::create("u", 1, 3));
  const auto measure =
      llvm::cantFail(OperationCapability::create("measure", 1, 0));
  const auto localMeasure = llvm::cantFail(OperationCapability::create(
      "measure", 1, 0,
      {llvm::cantFail(CompilerTarget::SiteTuple::create({0}))}));
  const auto targetWith =
      [](size_t capacity, const std::vector<OperationCapability>& operations) {
        return llvm::cantFail(CompilerTarget::create(
            capacity, CompilerTarget::Connectivity::allToAll(),
            Native::fromOperations(operations)));
      };
  const auto payload = llvm::cantFail(
      PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive));
  for (const auto& [target, expected] : {
           std::pair{targetWith(1, {u, measure}), "target site count"},
           std::pair{targetWith(2, {u, localMeasure}), "target site count"},
           std::pair{targetWith(2, {u}), "measure"},
       }) {
    auto qc = QCProgram::fromOpenQASMString(source);
    MQT_ASSERT_SUCCESS(qc);
    auto program = std::move(*qc).intoQCO();
    ASSERT_TRUE(mlir::succeeded(program));
    std::string diagnostics;
    ScopedDiagnosticHandler handler(program->module().getContext(),
                                    [&](Diagnostic& diagnostic) {
                                      diagnostics += diagnostic.str();
                                      return success();
                                    });
    EXPECT_TRUE(mlir::failed(
        program->compileForTarget(TargetEnvironment(target, payload))));
    EXPECT_TRUE(StringRef(diagnostics).contains(expected)) << diagnostics;
  }
  const auto target = targetWith(2, {u, measure});
  for (const auto format :
       {ProgramFormat::QIRAdaptive, ProgramFormat::OpenQASM3}) {
    auto result = runDefaultPipeline(
        llvm::cantFail(QCProgram::fromOpenQASMString(source)),
        TargetEnvironment(
            target,
            llvm::cantFail(PayloadSpecification::forProgramFormat(format))));
    MQT_ASSERT_SUCCESS(result);
    if (format == ProgramFormat::OpenQASM3) {
      EXPECT_TRUE(static_cast<bool>(QCProgram::fromOpenQASMString(
          std::get<OpenQASMProgram>(*result).source)));
    } else {
      EXPECT_TRUE(mlir::succeeded(
          std::get<QIRProgram>(std::move(*result)).intoLLVMIR()));
    }
  }
}

TEST_F(CompilerPipelineTest, DDWiresRetainMovedAndOccupiedAncillas) {
  auto program = QCOProgram::fromMLIRString(R"mlir(
    module attributes {mqt.layout = {
      initial = array<i64: 0, 3, 2, 1, 4>, input_count = 1 : i64,
      routing = array<i64: 1, 3, 2, 0, 4>,
      sites = array<i64: 9007199254740993, 7, 42, 19, 20>}} {
      func.func @main() attributes {mqt.entry_point} {
        %a = qco.static 7 : !qco.qubit
        %b = qco.static 9007199254740993 : !qco.qubit
        %c = qco.static 42 : !qco.qubit
        %x, %y = qco.swap %a, %b : !qco.qubit, !qco.qubit
        qco.sink %x : !qco.qubit
        qco.sink %y : !qco.qubit
        qco.sink %c : !qco.qubit
        return
      }
      func.func private @identity(%q: !qco.qubit) -> !qco.qubit {
        return %q : !qco.qubit
      }
    })mlir");
  MQT_ASSERT_SUCCESS(program);
  auto moduleOp = program->module();
  auto entry = mlir::mqt::getEntryPoint(moduleOp);
  auto identity = moduleOp.lookupSymbol<func::FuncOp>("identity");
  // Site 19 moves, 42 is occupied and 20 is idle. Only four sites are needed.
  auto result = qco::verify(entry, identity, {.limits = {.maxQubits = 4}});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, VerificationVerdict::Equivalent);
  result = qco::verify(entry, identity, {.limits = {.maxQubits = 3}});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, VerificationVerdict::Inconclusive);

  auto first = *entry.getOps<StaticOp>().begin();
  first.setIndex(8);
  result = qco::verify(entry, identity);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, VerificationVerdict::Unsupported);
}

TEST_F(CompilerPipelineTest, DDWiresComposeLayoutOverOriginalSourceSlots) {
  auto program = QCOProgram::fromMLIRString(R"mlir(
    module attributes {mqt.source_qubit_count = 4 : i64, mqt.layout = {
      initial = array<i64: 2, 0, 1, 3>, input_count = 3 : i64,
      routing = array<i64: 1, 0, 2, 3>}} {
      func.func @main() attributes {mqt.entry_point} {
        %n = arith.constant 2 : index
        %ab = qtensor.alloc(%n) {mqt.source_qubit_indices = array<i64: 2, 0>}
            : tensor<2x!qco.qubit>
        %c = qco.alloc {mqt.source_qubit_indices = array<i64: 3>} : !qco.qubit
        %zero = arith.constant 0 : index
        %rest, %a = qtensor.extract %ab[%zero] : tensor<2x!qco.qubit>
        %x = qco.x %a : !qco.qubit
        %out = qtensor.insert %x into %rest[%zero] : tensor<2x!qco.qubit>
        qtensor.dealloc %out : tensor<2x!qco.qubit>
        qco.sink %c : !qco.qubit
        return
      }
      func.func private @expected(%a: !qco.qubit, %b: !qco.qubit, %c: !qco.qubit)
          -> (!qco.qubit, !qco.qubit, !qco.qubit) {
        %x = qco.x %a : !qco.qubit
        %y, %z = qco.swap %b, %c : !qco.qubit, !qco.qubit
        return %x, %y, %z : !qco.qubit, !qco.qubit, !qco.qubit
      }
    })mlir");
  MQT_ASSERT_SUCCESS(program);
  auto entry = mlir::mqt::getEntryPoint(program->module());
  auto expected = program->module().lookupSymbol<func::FuncOp>("expected");
  // Slot 1 is absent from the register but still participates in routing.
  auto result = qco::verify(entry, expected);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, VerificationVerdict::Equivalent);

  auto alloc = *entry.getOps<qco::AllocOp>().begin();
  alloc->setAttr(mlir::mqt::kSourceQubitIndicesAttr,
                 DenseI64ArrayAttr::get(entry.getContext(), {0}));
  result = qco::verify(entry, expected);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, VerificationVerdict::Unsupported);
  alloc->removeAttr(mlir::mqt::kSourceQubitIndicesAttr);
  result = qco::verify(entry, expected);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, VerificationVerdict::Unsupported);
}

TEST_F(CompilerPipelineTest, StagedPreparationRetainsIdleSourceWireOrder) {
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3.1; include \"stdgates.inc\"; qubit[4] q; x q[1];");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(program));
  auto original = program->copy();
  const auto target = llvm::cantFail(
      CompilerTarget::create(4, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const TargetEnvironment environment(target, makePayloadSpecification());
  ASSERT_TRUE(succeeded(
      program->runPassPipeline("mqt-target-prepare", {}, &environment, true)));
  auto moduleOp = program->module();
  const auto sourceCount =
      moduleOp->getAttrOfType<IntegerAttr>(mlir::mqt::kSourceQubitCountAttr);
  ASSERT_TRUE(sourceCount);
  EXPECT_EQ(sourceCount.getInt(), 4);

  expectFullUnitaryEqual(original.module(), moduleOp, 4);

  const auto prepared = program->str();
  EXPECT_TRUE(failed(
      program->runPassPipeline("mqt-target-prepare", {}, nullptr, true)));
  EXPECT_EQ(program->str(), prepared);
  ASSERT_TRUE(succeeded(program->runPassPipeline(
      "place-qubits,mqt-target-finalize", {}, nullptr, true)));
  auto layout = mlir::mqt::QubitLayout::fromAttr(
      moduleOp->getAttr("mqt.layout"), [&] { return moduleOp.emitError(); });
  ASSERT_TRUE(succeeded(layout));
  EXPECT_EQ(layout->inputCount, 4);
  EXPECT_EQ(layout->initial.size(), 4);
  auto gates = mlir::mqt::getEntryPoint(moduleOp).getOps<qco::XOp>();
  ASSERT_TRUE(llvm::hasSingleElement(gates));
  auto x = *gates.begin();
  auto site = x.getQubitIn().getDefiningOp<qco::StaticOp>();
  ASSERT_TRUE(site);
  EXPECT_EQ(layout->initial[1], site.getIndex());
  EXPECT_EQ(program->str().find("source_qubit_"), std::string::npos);
  expectFullUnitaryEqual(original.module(), moduleOp, 4);
  moduleOp->removeAttr(mlir::mqt::kLayoutAttr);
  const auto result = qco::verify(mlir::mqt::getEntryPoint(original.module()),
                                  mlir::mqt::getEntryPoint(moduleOp));
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, VerificationVerdict::Unsupported);
}

TEST_F(CompilerPipelineTest, StagedCompilationRestoresExecutionTarget) {
  using Capability = CompilerTarget::OperationCapability;
  using SiteTuple = CompilerTarget::SiteTuple;
  const std::vector sites{
      llvm::cantFail(SiteTuple::create({0})),
      llvm::cantFail(SiteTuple::create({1})),
  };
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("u", 1, 3, sites)),
          llvm::cantFail(Capability::create("measure", 1, 0, sites)),
          llvm::cantFail(Capability::create(
              "cz", 2, 0, {llvm::cantFail(SiteTuple::create({0, 1}))})),
      })));
  const TargetEnvironment environment(target, makePayloadSpecification());
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3.1; include \"stdgates.inc\"; qubit[2] q; "
      "h q[0]; cx q[0], q[1];");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(program));
  ASSERT_TRUE(succeeded(
      program->runPassPipeline("mqt-target-prepare", {}, &environment, true)));
  const auto original =
      environment.materialize(*program->module().getContext());
  const auto staged =
      program->module()->getAttrOfType<mlir::mqt::TargetEnvAttr>(
          mlir::mqt::TargetEnvAttr::name);
  ASSERT_TRUE(staged);
  EXPECT_EQ(staged.getCompilationTarget(), original.getCompilationTarget());
  const TargetEnvironmentAnalysis prepared(program->module());
  ASSERT_TRUE(prepared);
  EXPECT_EQ(prepared.environment().target().numSites(), 2);

  auto unplaced = program->copy();
  EXPECT_TRUE(failed(
      unplaced.runPassPipeline("mqt-target-finalize", {}, nullptr, true)));
  EXPECT_EQ(unplaced.module()->getAttr(mlir::mqt::TargetEnvAttr::name), staged);

  auto replayed = QCOProgram::fromMLIRString(program->str());
  MQT_ASSERT_SUCCESS(replayed);
  ASSERT_TRUE(succeeded(replayed->runPassPipeline(
      "place-qubits,mqt-target-finalize,verify-target-conformance", {}, nullptr,
      true)));
  auto moduleOp = replayed->module();
  EXPECT_EQ(moduleOp->getAttr(mlir::mqt::TargetEnvAttr::name),
            environment.materialize(*moduleOp.getContext()));
  EXPECT_TRUE(succeeded(verify(moduleOp)));
}

TEST_F(CompilerPipelineTest, ExplicitRetargetAbandonsStagedTargetRestoration) {
  auto qc = QCProgram::fromOpenQASMString(
      "OPENQASM 3.1; include \"stdgates.inc\"; qubit q; x q;");
  MQT_ASSERT_SUCCESS(qc);
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(program));
  const auto first = llvm::cantFail(CompilerTarget::SiteTuple::create({0}));
  const auto u = llvm::cantFail(
      CompilerTarget::OperationCapability::create("u", 1, 3, {first}));
  const auto originalTarget = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({u})));
  const TargetEnvironment original(originalTarget, makePayloadSpecification());
  ASSERT_TRUE(succeeded(
      program->runPassPipeline("mqt-target-prepare", {}, &original, true)));
  ASSERT_EQ(TargetEnvironmentAnalysis(program->module())
                .environment()
                .target()
                .numSites(),
            1);
  const auto target = llvm::cantFail(
      CompilerTarget::create(1, CompilerTarget::Connectivity::allToAll(),
                             CompilerTarget::NativeOperations::unrestricted()));
  const TargetEnvironment replacement(target, makePayloadSpecification());
  ASSERT_TRUE(succeeded(
      program->runPassPipeline("place-qubits", {}, &replacement, true)));
  ASSERT_TRUE(succeeded(
      program->runPassPipeline("mqt-target-finalize", {}, nullptr, true)));
  EXPECT_EQ(program->module()->getAttr(mlir::mqt::TargetEnvAttr::name),
            replacement.materialize(*program->module().getContext()));
}

} // namespace mqt::test::compiler::target_layout
