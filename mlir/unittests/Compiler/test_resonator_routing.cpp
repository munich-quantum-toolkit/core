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
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/QDMIAdapter.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetCompilation.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Support/Passes.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/LogicalResult.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace mlir;

namespace {

using Capability = CompilerTarget::OperationCapability;
using Tuple = CompilerTarget::SiteTuple;
using Interactions = std::multiset<std::pair<llvm::StringRef, llvm::StringRef>>;

struct Scenario {
  const char* name;
  std::vector<int64_t> qubits;
  std::vector<std::vector<int64_t>> moves;
  std::vector<std::vector<int64_t>> czs;
  const char* source;
  size_t expectedMoves = 2;
  bool reversed = false;
  size_t expectedCZs = 1;
  Interactions expectedInteractions;
};

constexpr StringLiteral MAP_AND_ROUTE =
    "mqt-map-resonator-qubits,mqt-lower-resonator-cz";
constexpr const char* BELL_SOURCE =
    "OPENQASM 3; include \"stdgates.inc\"; qubit[2] q; bit[2] c; "
    "h q[0]; h q[1]; cz q[0],q[1]; c=measure q;";
constexpr const char* EARLY_MEASUREMENT_SOURCE =
    "OPENQASM 3; include \"stdgates.inc\"; qubit[3] q; bit[3] c; "
    "h q[0]; c[0]=measure q[0]; h q[1]; h q[2]; cz q[1],q[2]; "
    "c[1]=measure q[1]; c[2]=measure q[2];";

// Reserving QB1 for the end of the first patch lets it stay in the resonator
// through the rotation and the final CZ. Choosing QB1 first by degree leaves
// the CZ between QB3 and QB4 to run before QB1 can be loaded again.
const Scenario PATCH_BRIDGE{
    "PatchBridge",
    {5, 17, 19, 23},
    {{5, 2}, {17, 2}, {19, 2}, {23, 2}},
    {{2, 5}, {2, 17}, {2, 19}, {2, 23}},
    "OPENQASM 3; bit[4] c; cz $5,$17; cz $5,$19; cz $5,$23; "
    "cz $19,$23; r(1,0) $19; cz $5,$19; "
    "c[0]=measure $5; c[1]=measure $17; c[2]=measure $19; "
    "c[3]=measure $23;",
    4,
    true,
    5,
    {
        {"QB1", "QB2"},
        {"QB1", "QB3"},
        {"QB1", "QB4"},
        {"QB3", "QB4"},
        {"QB1", "QB3"},
    },
};

const std::vector<Scenario> SCENARIOS{
    {"Star", {5, 17}, {{5, 2}, {17, 2}}, {{5, 2}, {17, 2}}, BELL_SOURCE},
    {
        "Reversed",
        {5, 17},
        {{5, 2}, {17, 2}},
        {{2, 5}, {2, 17}},
        BELL_SOURCE,
        2,
        true,
    },
    {"SingleMove", {5, 17}, {{5, 2}}, {{5, 2}, {17, 2}}, BELL_SOURCE},
    // The first two CZs share QB1 on CR. Only the final asymmetric CZ
    // uses its own load and return on CR2.
    {
        "TwoResonators",
        {5, 17, 19, 23},
        {{5, 2}, {17, 2}, {19, 2}, {19, 3}},
        {{5, 2}, {17, 2}, {19, 2}, {23, 3}},
        "OPENQASM 3; bit[4] c; cz $5,$17; cz $5,$19; cz $19,$23; "
        "c[0]=measure $5; c[1]=measure $17; c[2]=measure $19; "
        "c[3]=measure $23;",
        4,
        false,
        3,
        {{"QB1", "QB2"}, {"QB1", "QB3"}, {"QB3", "QB4"}},
    },
    {
        "Swap",
        {5, 17},
        {{5, 2}, {17, 2}},
        {{5, 2}, {17, 2}},
        "OPENQASM 3; include \"stdgates.inc\"; bit[2] c; h $5; swap $5,$17; "
        "c[0]=measure $5; c[1]=measure $17;",
        6,
        false,
        3,
    },
    {
        "EarlyMeasurement",
        {5, 17, 19},
        {{5, 2}, {17, 3}},
        {{17, 2}, {19, 3}},
        EARLY_MEASUREMENT_SOURCE,
    },
    {
        "Isolated",
        {5, 17, 19},
        {{5, 2}, {17, 2}},
        {{5, 2}, {17, 2}},
        BELL_SOURCE,
    },
    PATCH_BRIDGE,
    {
        "Clifford",
        {5, 17, 19},
        {{5, 2}, {17, 2}, {19, 2}},
        {{5, 2}, {17, 2}, {19, 2}},
        "OPENQASM 3; include \"stdgates.inc\"; qubit[3] q; bit[3] c; "
        "for int i in [0:8] { h q[0]; s q[1]; cx q[0], q[1]; "
        "cx q[1], q[2]; h q[2]; cx q[2], q[0]; }"
        "cz q[0], q[2]; c = measure q;",
    },

    // Both the first pair and the last pair of CZs have disjoint endpoints.
    // Emitting them in input order takes at least three load/unload pairs.
    {
        "ReorderCycle",
        {5, 17, 19, 23},
        {{5, 2}, {17, 2}, {19, 2}, {23, 2}},
        {{5, 2}, {17, 2}, {19, 2}, {23, 2}},
        "OPENQASM 3; bit[4] c; cz $5,$17; cz $19,$23; cz $5,$19; "
        "cz $17,$23; c[0]=measure $5; c[1]=measure $17; "
        "c[2]=measure $19; c[3]=measure $23;",
        4,
        false,
        4,
        {{"QB1", "QB2"}, {"QB3", "QB4"}, {"QB1", "QB3"}, {"QB2", "QB4"}},
    },
    // QB1 can only MOVE. Using three sites with both operations lets
    // the two CZs share a single load and return.
    {
        "PartialCZ",
        {5, 17, 19, 23},
        {{5, 2}, {17, 2}, {19, 2}, {23, 2}},
        {{17, 2}, {19, 2}, {23, 2}},
        "OPENQASM 3; include \"stdgates.inc\"; qubit[3] q; bit[3] c; "
        "h q; cz q[0],q[1]; cz q[0],q[2]; c=measure q;",
        2,
        false,
        2,
    },
};

} // namespace

static CompilerTarget starTarget(const Scenario& scenario,
                                 bool directCoupling = false,
                                 const char* czName = "cz") {
  std::vector<Tuple> unary;
  unary.reserve(scenario.qubits.size());
  for (const auto site : scenario.qubits) {
    unary.push_back(llvm::cantFail(Tuple::create({site})));
  }
  const auto tuples = [](const auto& pairs) {
    std::vector<Tuple> result;
    result.reserve(pairs.size());
    for (const auto& pair : pairs) {
      result.push_back(llvm::cantFail(Tuple::create(pair)));
    }
    return result;
  };
  std::vector<CompilerTarget::Coupling> couplings{
      {5, 2}, {17, 2}, {19, 2}, {23, 2}, {17, 3}, {19, 3}, {23, 3}, {4, 2},
  };
  if (directCoupling) {
    couplings.emplace_back(5, 17);
  }
  return llvm::cantFail(CompilerTarget::create(
      "star",
      {
          llvm::cantFail(CompilerTarget::Site::create(2, "CR")),
          llvm::cantFail(CompilerTarget::Site::create(3, "CR2")),
          llvm::cantFail(CompilerTarget::Site::create(4, "UNCALIBRATED")),
          llvm::cantFail(CompilerTarget::Site::create(5, "QB1")),
          llvm::cantFail(CompilerTarget::Site::create(17, "QB2")),
          llvm::cantFail(CompilerTarget::Site::create(19, "QB3")),
          llvm::cantFail(CompilerTarget::Site::create(23, "QB4")),
      },
      CompilerTarget::Connectivity::fromCouplings(couplings),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("r", 1, 2, unary)),
          llvm::cantFail(Capability::create("measure", 1, 0, unary)),
          llvm::cantFail(Capability::create(czName, 2, 0, tuples(scenario.czs),
                                            std::nullopt, std::nullopt, {},
                                            "cz")),
          llvm::cantFail(
              Capability::create("move", 2, 0, tuples(scenario.moves))),
          llvm::cantFail(
              Capability::create("barrier", Capability::Arity::variadic(1), 0)),
      })));
}

static TargetEnvironment qasmEnvironment(const CompilerTarget& target) {
  return {target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                      ProgramFormat::OpenQASM3))};
}

static llvm::Expected<CompiledProgram>
runResonatorPasses(QCProgram program, const TargetEnvironment& environment,
                   StringRef pipeline = "mqt-lower-resonator-cz") {
  registerTargetCompilationPasses();
  if (failed(runPassPipeline(program.module(), pipeline, {}, &environment,
                             true))) {
    return llvm::createStringError(Twine("failed to run ") + pipeline);
  }
  return CompiledProgram::serialize(std::move(program), environment);
}

static FailureOr<mlir::mqt::QubitLayout> mappedLayout(ModuleOp moduleOp) {
  return mlir::mqt::QubitLayout::fromAttr(
      moduleOp->getAttr(mlir::mqt::kLayoutAttr),
      [&] { return moduleOp.emitError(); });
}

static void checkTrianglePlacement(const char* source) {
  auto scenario = PATCH_BRIDGE;
  scenario.qubits = {5, 17, 19};
  scenario.moves = {{5, 2}, {17, 2}, {17, 3}, {19, 3}};
  scenario.czs = scenario.moves;
  const auto environment = qasmEnvironment(starTarget(scenario));
  // The interaction triangle cannot be placed on the three-home path.
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(source));
  auto expected = program.copy().intoQCO();
  ASSERT_TRUE(succeeded(expected));
  registerTargetCompilationPasses();
  ASSERT_TRUE(succeeded(runPassPipeline(
      program.module(), "mqt-map-resonator-qubits", {}, &environment, true)));
  ASSERT_TRUE(succeeded(verify(program.module())));
  auto layout = mappedLayout(program.module());
  ASSERT_TRUE(succeeded(layout));
  EXPECT_EQ(layout->inputCount, 3);
  ASSERT_TRUE(layout->sites);
  EXPECT_EQ(*layout->sites, (std::vector<int64_t>{5, 17, 19}));

  auto serialized = runResonatorPasses(program.copy(), environment);
  ASSERT_TRUE(static_cast<bool>(serialized))
      << llvm::toString(serialized.takeError());
  EXPECT_EQ(StringRef(serialized->payload()).count("move $"), 8U);

  // DD indices are dense; the compiler's physical sites deliberately are not.
  program.module().walk([&](qc::StaticOp op) {
    const auto position = llvm::find(*layout->sites, op.getIndex());
    ASSERT_NE(position, layout->sites->end());
    op.setIndex(static_cast<int64_t>(position - layout->sites->begin()));
  });
  auto actual = std::move(program).intoQCO();
  ASSERT_TRUE(succeeded(actual));
  auto package = llvm::cantFail(dd::Package::create(3));
  const auto expectedDD = qco::buildFunctionality(
      mlir::mqt::getEntryPoint(expected->module()), *package);
  const auto actualDD = qco::buildFunctionality(
      mlir::mqt::getEntryPoint(actual->module()), *package);
  ASSERT_TRUE(succeeded(expectedDD));
  ASSERT_TRUE(succeeded(actualDD));
  const auto expectedMatrix = llvm::cantFail(dd::getMatrix(*expectedDD, 3));
  const auto actualMatrix = llvm::cantFail(dd::getMatrix(*actualDD, 3));
  package->decRef(*expectedDD);
  package->decRef(*actualDD);
  const auto physicalIndex = [&](size_t basis, bool final) {
    size_t index = 0;
    for (const auto [wire, initial] : llvm::enumerate(layout->initial)) {
      const auto site =
          final && layout->routing ? (*layout->routing)[initial] : initial;
      index |= ((basis >> wire) & 1U) << static_cast<size_t>(site);
    }
    return index;
  };
  for (size_t row = 0; row < 8; ++row) {
    for (size_t column = 0; column < 8; ++column) {
      EXPECT_LE(std::abs(actualMatrix[physicalIndex(row, true)]
                                     [physicalIndex(column, false)] -
                         expectedMatrix[row][column]),
                1e-12);
    }
  }
}

static void checkNativeBridge(Scenario scenario, const char* source,
                              size_t visits) {
  scenario.czs = scenario.moves;
  scenario.czs.push_back({17, 5});
  const auto environment = qasmEnvironment(starTarget(scenario, true));
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(source));
  auto result =
      runResonatorPasses(std::move(program), environment, MAP_AND_ROUTE);
  ASSERT_TRUE(static_cast<bool>(result)) << llvm::toString(result.takeError());
  const StringRef qasm = result->payload();
  // Both paths fit without a SWAP. Each two-site star requires one visit.
  EXPECT_EQ(qasm.count("cz $17, $5;"), 1U) << qasm.str();
  EXPECT_EQ(qasm.count("cz $"), visits + 1) << qasm.str();
  EXPECT_EQ(qasm.count("move $"), 2 * visits) << qasm.str();
}

namespace {

class ResonatorRouting : public testing::TestWithParam<Scenario> {};

TEST_P(ResonatorRouting,
       CompilesThroughVirtualConnectivityAndKeepsReadoutOnQubits) {
  const auto& scenario = GetParam();
  const auto target = starTarget(scenario);
  EXPECT_EQ(target.placeableSites(), scenario.qubits);
  TargetEnvironment environment(
      target, llvm::cantFail(
                  PayloadSpecification::create({.id = "iqm-json"}, {}, true)));
  auto output = runDefaultPipeline(
      CompilerInput(OpenQASMProgram(scenario.source)), environment);
  ASSERT_TRUE(static_cast<bool>(output)) << llvm::toString(output.takeError());
  const auto value = llvm::cantFail(
      llvm::json::parse(std::get<IQMJSONProgram>(*output).source()));
  const auto& instructions = *value.getAsObject()->getArray("instructions");
  const bool checkBridgeOrder = StringRef(scenario.name) == PATCH_BRIDGE.name;
  bool sawBridgeRotation = false;
  size_t moves = 0;
  size_t czs = 0;
  Interactions interactions;
  bool measured = false;
  const llvm::json::Array* resident = nullptr;
  for (const auto& entry : instructions) {
    const auto& instruction = *entry.getAsObject();
    const auto name = instruction.getString("name");
    const auto& locus = *instruction.getArray("locus");
    if (name == "move") {
      EXPECT_FALSE(measured);
      ++moves;
      ASSERT_EQ(locus.size(), 2U);
      EXPECT_TRUE(locus.back() == "CR" || locus.back() == "CR2");
      if (resident == nullptr) {
        resident = &locus;
      } else {
        EXPECT_EQ(*resident, locus);
        resident = nullptr;
      }
    }
    if (name == "cz") {
      ++czs;
      ASSERT_NE(resident, nullptr);
      ASSERT_EQ(locus.size(), 2U);
      EXPECT_EQ(scenario.reversed ? locus.front() : locus.back(),
                resident->back());
      const auto& stationary = scenario.reversed ? locus.back() : locus.front();
      EXPECT_NE(stationary, resident->front());
      const auto moving = resident->front().getAsString();
      const auto other = stationary.getAsString();
      ASSERT_TRUE(moving && other);
      interactions.insert(std::minmax(*moving, *other));
    }
    if (checkBridgeOrder && name == "prx") {
      ASSERT_FALSE(sawBridgeRotation);
      EXPECT_EQ(locus, (llvm::json::Array{"QB3"}));
      const auto* args = instruction.getObject("args");
      ASSERT_NE(args, nullptr);
      EXPECT_EQ(args->getNumber("angle"), 1.0);
      EXPECT_EQ(args->getNumber("phase"), 0.0);
      // The QB3 rotation separates the two QB1-QB3 CZs and follows QB3-QB4.
      EXPECT_EQ(interactions.count({"QB1", "QB3"}), 1U);
      EXPECT_EQ(interactions.count({"QB3", "QB4"}), 1U);
      sawBridgeRotation = true;
    }
    if (name == "measure") {
      EXPECT_EQ(resident, nullptr);
      measured = true;
    }
    if (name == "measure" || name == "prx") {
      for (const auto& site : locus) {
        EXPECT_TRUE(site == "QB1" || site == "QB2" || site == "QB3" ||
                    site == "QB4");
        if (resident != nullptr) {
          EXPECT_NE(site, resident->front());
        }
      }
    }
  }
  EXPECT_EQ(resident, nullptr);
  EXPECT_EQ(moves, scenario.expectedMoves);
  EXPECT_EQ(czs, scenario.expectedCZs);
  if (!scenario.expectedInteractions.empty()) {
    EXPECT_EQ(interactions, scenario.expectedInteractions);
  }
  EXPECT_EQ(sawBridgeRotation, checkBridgeOrder);
}

INSTANTIATE_TEST_SUITE_P(Placements, ResonatorRouting,
                         testing::ValuesIn(SCENARIOS),
                         [](const testing::TestParamInfo<Scenario>& info) {
                           return info.param.name;
                         });

TEST(ResonatorRouting, ExportsTargetCompiledCheckpointsThroughQC) {
  const auto& scenario = PATCH_BRIDGE;
  const TargetEnvironment environment(
      starTarget(scenario), llvm::cantFail(PayloadSpecification::create(
                                {.id = "iqm-json"}, {}, true)));
  for (const bool staged : {false, true}) {
    SCOPED_TRACE(staged);
    auto source =
        llvm::cantFail(QCProgram::fromOpenQASMString(scenario.source));
    auto program = std::move(source).intoQCO();
    ASSERT_TRUE(succeeded(program));
    if (staged) {
      ASSERT_TRUE(succeeded(program->runPassPipeline("mqt-target-prepare", {},
                                                     &environment, true)));
      *program = llvm::cantFail(QCOProgram::fromMLIRString(program->str()));
      ASSERT_TRUE(succeeded(program->runPassPipeline(
          "place-qubits,place-and-route,mqt-target-finalize", {}, nullptr,
          true)));
    } else {
      ASSERT_TRUE(succeeded(program->compileForTarget(environment)));
    }
    auto checkpoint =
        llvm::cantFail(QCOProgram::fromMLIRString(program->str()));
    auto qc = std::move(checkpoint).intoQC();
    ASSERT_TRUE(succeeded(qc));
    auto payload = CompiledProgram::serialize(std::move(*qc), environment);
    ASSERT_TRUE(static_cast<bool>(payload))
        << llvm::toString(payload.takeError());
    auto json = llvm::cantFail(llvm::json::parse(payload->payload()));
    size_t moves = 0;
    for (const auto& instruction :
         *json.getAsObject()->getArray("instructions")) {
      if (instruction.getAsObject()->getString("name") == "move") {
        ++moves;
      }
    }
    EXPECT_EQ(moves, scenario.expectedMoves);
  }
}

TEST(ResonatorRouting, PreservesNativeCZSpellingWithVirtualConnections) {
  constexpr auto source =
      "OPENQASM 3; include \"stdgates.inc\"; bit[3] c; "
      "h $5; cz $5,$17; cz $17,$19; "
      "c[0]=measure $5; c[1]=measure $17; c[2]=measure $19;";
  for (const bool implicitPlacements : {false, true}) {
    SCOPED_TRACE(implicitPlacements);
    auto scenario = SCENARIOS[3];
    if (implicitPlacements) {
      scenario.czs.clear();
    } else {
      scenario.czs.push_back({5, 17});
    }
    const auto environment =
        qasmEnvironment(starTarget(scenario, true, "controlled_phase"));
    auto result =
        runDefaultPipeline(CompilerInput(OpenQASMProgram(source)), environment);
    ASSERT_TRUE(static_cast<bool>(result))
        << llvm::toString(result.takeError());
    const StringRef qasm = std::get<OpenQASMProgram>(*result).source();
    EXPECT_EQ(qasm.count("controlled_phase $"), 2U) << qasm.str();
    EXPECT_EQ(qasm.count("move $"), 2U) << qasm.str();
  }
}

TEST(ResonatorRouting, KeepsUnrelatedResidentAcrossDirectCZ) {
  auto scenario = PATCH_BRIDGE;
  scenario.czs.push_back({17, 5});
  const auto environment = qasmEnvironment(starTarget(scenario, true));
  // Rotations pin the direct CZ between the two mediated CZs on $17.
  // Only $19 can remain in the resonator for the entire sequence.
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; cz $23,$19; cz $17,$19; r(1,0) $17; cz $5,$17; "
      "r(1,0) $17; cz $17,$19;"));
  auto result = runResonatorPasses(std::move(program), environment);
  ASSERT_TRUE(static_cast<bool>(result)) << llvm::toString(result.takeError());
  const StringRef qasm = result->payload();
  EXPECT_EQ(qasm.count("move $"), 2U) << qasm.str();
  EXPECT_EQ(qasm.count("move $19, $2;"), 2U) << qasm.str();
  EXPECT_EQ(qasm.count("cz $17, $5;"), 1U) << qasm.str();
  EXPECT_EQ(qasm.count("cz $2, $17;"), 2U) << qasm.str();
  EXPECT_EQ(qasm.count("cz $2, $23;"), 1U) << qasm.str();
}

TEST(ResonatorRouting, RawAdaptiveQIRSchedulesReadoutAfterMoves) {
  const TargetEnvironment environment(
      starTarget(SCENARIOS[5]),
      llvm::cantFail(
          PayloadSpecification::forProgramFormat(ProgramFormat::QIRAdaptive)));
  auto output = runDefaultPipeline(
      CompilerInput(OpenQASMProgram(EARLY_MEASUREMENT_SOURCE)),
      ProgramFormat::QIRAdaptive, environment);
  ASSERT_TRUE(static_cast<bool>(output)) << llvm::toString(output.takeError());
  auto ir = std::move(std::get<QIRProgram>(*output)).intoLLVMIR();
  ASSERT_TRUE(succeeded(ir));
  const auto lastMove = ir->rfind("call void @__quantum__qis__move__body");
  const auto firstMeasure =
      ir->find("call void @__quantum__qis__measure__body");
  ASSERT_NE(lastMove, std::string::npos);
  ASSERT_NE(firstMeasure, std::string::npos) << *ir;
  EXPECT_LT(lastMove, firstMeasure);
}

TEST(ResonatorRouting, LowersStaticQCThroughTextualPassPipeline) {
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; include \"stdgates.inc\"; bit[2] c; cz $5,$17; "
      "c[0]=measure $5; c[1]=measure $17;"));
  ASSERT_TRUE(succeeded(verify(program.module())));
  registerTargetCompilationPasses();
  const auto source = program.str();
  ASSERT_TRUE(
      succeeded(runPassPipeline(program.module(), "mqt-lower-resonator-cz")));
  EXPECT_EQ(program.str(), source);

  auto reverse = program.copy();
  auto scenario = SCENARIOS.front();
  scenario.czs = {{17, 5}};
  const TargetEnvironment reversedTarget(
      starTarget(scenario, true),
      llvm::cantFail(
          PayloadSpecification::forProgramFormat(ProgramFormat::IQMJSON)));
  ASSERT_TRUE(succeeded(runPassPipeline(
      reverse.module(), "mqt-lower-resonator-cz", {}, &reversedTarget, true)));
  auto direct = CompiledProgram::serialize(std::move(reverse), reversedTarget);
  ASSERT_TRUE(static_cast<bool>(direct)) << llvm::toString(direct.takeError());
  const auto native = llvm::cantFail(llvm::json::parse(direct->payload()));
  const auto& directCZ =
      *native.getAsObject()->getArray("instructions")->front().getAsObject();
  EXPECT_EQ(directCZ.getString("name"), "cz");
  EXPECT_EQ(*directCZ.getArray("locus"), (llvm::json::Array{"QB2", "QB1"}));

  scenario.czs.clear(); // CZ is native on every physical coupling.
  const TargetEnvironment environment(
      starTarget(scenario),
      llvm::cantFail(
          PayloadSpecification::forProgramFormat(ProgramFormat::IQMJSON)));
  ASSERT_TRUE(succeeded(runPassPipeline(
      program.module(), "mqt-lower-resonator-cz", {}, &environment, true)));
  ASSERT_TRUE(succeeded(verify(program.module())));
  auto compiled = CompiledProgram::serialize(std::move(program), environment);
  ASSERT_TRUE(static_cast<bool>(compiled))
      << llvm::toString(compiled.takeError());
  const auto json = llvm::cantFail(llvm::json::parse(compiled->payload()));
  const auto& instructions = *json.getAsObject()->getArray("instructions");
  ASSERT_EQ(instructions.size(), 5U);
  EXPECT_EQ(instructions[0].getAsObject()->getString("name"), "move");
  EXPECT_EQ(*instructions[0].getAsObject()->getArray("locus"),
            (llvm::json::Array{"QB1", "CR"}));
  EXPECT_EQ(instructions[1].getAsObject()->getString("name"), "cz");
  EXPECT_EQ(*instructions[1].getAsObject()->getArray("locus"),
            (llvm::json::Array{"QB2", "CR"}));
  EXPECT_EQ(instructions[2], instructions[0]);
  EXPECT_EQ(instructions[3].getAsObject()->getString("name"), "measure");
  EXPECT_EQ(instructions[4].getAsObject()->getString("name"), "measure");
}

TEST(ResonatorRouting, PreservesCZMultiplicityAndRotationDependencies) {
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; cz $5,$17; cz $17,$5; barrier $5,$17; "
      "cz $5,$19; cz $17,$19; r(1,0) $17; cz $17,$19;"));
  const auto environment = qasmEnvironment(starTarget(PATCH_BRIDGE));
  auto compiled = runResonatorPasses(std::move(program), environment);
  ASSERT_TRUE(static_cast<bool>(compiled))
      << llvm::toString(compiled.takeError());
  const auto [before, after] =
      StringRef(compiled->payload()).split("barrier $");
  ASSERT_FALSE(after.empty()) << compiled->payload();
  EXPECT_EQ(before.count("move $"), 2U) << before.str();
  EXPECT_EQ(before.count("cz $"), 2U) << before.str();
  EXPECT_EQ(after.count("move $"), 2U) << after.str();
  EXPECT_EQ(after.count("cz $"), 3U) << after.str();
  // Site 19 occupies the bus. The two CZs involving site 17 must straddle
  // its rotation, regardless of where the independent CZ on site 5 runs.
  const auto [preRotation, postRotation] = after.split("r(");
  EXPECT_EQ(preRotation.count("cz $2, $17;"), 1U) << preRotation.str();
  EXPECT_EQ(postRotation.count("cz $2, $17;"), 1U) << postRotation.str();
}

TEST(ResonatorRouting, SharesTheOnlyCommonResonatorBeyond64) {
  std::vector<Tuple> unary;
  std::vector<Tuple> spokes;
  for (int64_t home = 0; home < 3; ++home) {
    unary.push_back(llvm::cantFail(Tuple::create({home})));
    // Homes 0 and 1 share all 65 buses. Only the last can reach home 2.
    for (int64_t bus = home == 2 ? 67 : 3; bus <= 67; ++bus) {
      spokes.push_back(llvm::cantFail(Tuple::create({home, bus})));
    }
  }
  const auto target = llvm::cantFail(CompilerTarget::create(
      68, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("r", 1, 2, unary)),
          llvm::cantFail(Capability::create("measure", 1, 0, unary)),
          llvm::cantFail(Capability::create("move", 2, 0, spokes)),
          llvm::cantFail(Capability::create("cz", 2, 0, spokes)),
      })));
  const auto environment = qasmEnvironment(target);
  auto program = llvm::cantFail(
      QCProgram::fromOpenQASMString("OPENQASM 3; cz $0,$1; cz $0,$2;"));
  auto result = runResonatorPasses(std::move(program), environment);
  ASSERT_TRUE(static_cast<bool>(result)) << llvm::toString(result.takeError());
  const StringRef qasm = result->payload();
  EXPECT_EQ(qasm.count("move $"), 2U);
  EXPECT_EQ(qasm.count("move $0, $67;"), 2U);
  EXPECT_TRUE(qasm.contains("cz $1, $67;"));
  EXPECT_TRUE(qasm.contains("cz $2, $67;"));
}

TEST(ResonatorRouting, CoversReadyCZsAcrossAPeerRotation) {
  const auto environment = qasmEnvironment(starTarget(PATCH_BRIDGE));
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; cz $17,$23; cz $19,$23; r(1,0) $17; "
      "cz $17,$19; cz $5,$23;"));
  auto result = runResonatorPasses(std::move(program), environment);
  ASSERT_TRUE(static_cast<bool>(result)) << llvm::toString(result.takeError());
  const StringRef qasm = result->payload();
  EXPECT_EQ(qasm.count("move $"), 4U);
  const auto visit =
      qasm.split("move $23, $2;").second.split("move $23, $2;").first;
  EXPECT_EQ(visit.count("cz $2,"), 3U);
  const auto [before, after] = qasm.split("r(");
  EXPECT_TRUE(before.contains("cz $2, $17;"));
  EXPECT_EQ(after.count("cz $2, $17;") + after.count("cz $2, $19;"), 1U);
}

TEST(ResonatorRouting, AvoidsLongWaitsInAnIsolatedVisit) {
  auto scenario = PATCH_BRIDGE;
  scenario.moves = {{5, 2}, {17, 2}, {23, 2}, {17, 3}, {19, 3}};
  scenario.czs = scenario.moves;
  const auto environment = qasmEnvironment(starTarget(scenario));
  // Loading site 19 immediately hides a short delay on site 17. A longer
  // rotation sequence or a shared first visit makes waiting in bus 3 too
  // costly. In both cases load site 17 after its last rotation instead.
  const auto check = [&](const char* source, StringRef expectedMove) {
    SCOPED_TRACE(source);
    auto program = llvm::cantFail(QCProgram::fromOpenQASMString(source));
    auto result = runResonatorPasses(std::move(program), environment);
    ASSERT_TRUE(static_cast<bool>(result))
        << llvm::toString(result.takeError());
    const StringRef qasm = result->payload();
    EXPECT_EQ(qasm.count("move $"), 4U) << qasm.str();
    EXPECT_EQ(qasm.count(expectedMove), 2U) << qasm.str();
  };
  check("OPENQASM 3; cz $5,$17; r(1,0) $17; cz $19,$17;", "move $19, $3;");
  check("OPENQASM 3; cz $5,$17; r(1,0) $17; r(1,1) $17; r(1,0) $17; "
        "r(1,1) $17; r(1,0) $17; cz $19,$17;",
        "move $17, $3;");
  check("OPENQASM 3; cz $5,$17; cz $23,$17; r(1,0) $17; cz $19,$17;",
        "move $17, $3;");
}

TEST(ResonatorRouting, CommutesCZsAcrossOverlappingStars) {
  auto scenario = PATCH_BRIDGE;
  scenario.moves = {{5, 2}, {17, 2}, {19, 2}, {17, 3}, {19, 3}, {23, 3}};
  scenario.czs = {{5, 2}, {17, 2}, {19, 2}, {3, 17}, {3, 19}, {3, 23}};
  const auto environment = qasmEnvironment(starTarget(scenario));
  // The repeated pair on bus 2 can pass the bus-3 interaction on site 17.
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; cz $5,$17; cz $17,$23; cz $5,$17; cz $17,$19; r(1,0) $17; "
      "cz $17,$23;"));
  auto result = runResonatorPasses(std::move(program), environment);
  ASSERT_TRUE(static_cast<bool>(result)) << llvm::toString(result.takeError());
  const StringRef qasm = result->payload();
  const auto [before, after] = qasm.split("r(");
  ASSERT_FALSE(after.empty()) << qasm.str();
  // Site 17 serves both copies of the repeated CZ and the CZ with site 19.
  EXPECT_EQ(before.count("move $17, $2;"), 2U);
  const auto resident =
      before.split("move $17, $2;").second.split("move $17, $2;").first;
  EXPECT_EQ(resident.count("cz $5, $2;"), 2U);
  EXPECT_EQ(resident.count("cz $19, $2;"), 1U);
  EXPECT_FALSE(resident.contains("cz $3, $17;"));
  // Site 23 stays in bus 3 for both CZs separated by the rotation on 17.
  EXPECT_EQ(before.count("move $23, $3;"), 1U);
  EXPECT_EQ(after.count("move $23, $3;"), 1U);
  EXPECT_EQ(before.split("move $23, $3;").second.count("cz $3, $17;"), 1U);
  EXPECT_EQ(after.split("move $23, $3;").first.count("cz $3, $17;"), 1U);
  EXPECT_EQ(qasm.count("move $"), 4U);
}

TEST(ResonatorRouting, ClosesEachResonatorVisitInsideAConditional) {
  auto scenario = PATCH_BRIDGE;
  scenario.moves = {{5, 2}, {17, 2}, {19, 2}, {17, 3}, {23, 3}};
  scenario.czs = scenario.moves;
  const auto environment = qasmEnvironment(starTarget(scenario));
  auto program = llvm::cantFail(QCProgram::fromMLIRString(R"mlir(module {
    func.func @main(%condition: i1) attributes {mqt.entry_point} {
      %a = qc.static 5 : !qc.qubit
      %b = qc.static 17 : !qc.qubit
      %c = qc.static 19 : !qc.qubit
      scf.if %condition {
        qc.ctrl(%a) targets (%t = %b) {
          qc.z %t : !qc.qubit
          qc.yield
        } : {!qc.qubit}, {!qc.qubit}
        qc.ctrl(%a) targets (%t = %c) {
          qc.z %t : !qc.qubit
          qc.yield
        } : {!qc.qubit}, {!qc.qubit}
      }
      return
    }
  })mlir"));
  registerTargetCompilationPasses();
  ASSERT_TRUE(succeeded(runPassPipeline(
      program.module(), "mqt-lower-resonator-cz", {}, &environment, true)));
  ASSERT_TRUE(succeeded(verify(program.module())));
  size_t moves = 0;
  program.module().walk([&](func::CallOp call) {
    if (call.getCallee() == "move") {
      EXPECT_TRUE(call->getParentOfType<scf::IfOp>());
      ++moves;
    }
  });
  EXPECT_EQ(moves, 4U);
}

TEST(ResonatorRouting, ReusesSingleResonatorAcrossRotation) {
  const auto environment = qasmEnvironment(starTarget(PATCH_BRIDGE));
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; cz $19,$23; cz $5,$17; cz $5,$19; r(1,0) $5; cz $5,$17;"));
  auto result = runResonatorPasses(std::move(program), environment);
  ASSERT_TRUE(static_cast<bool>(result)) << llvm::toString(result.takeError());
  const StringRef qasm = result->payload();
  EXPECT_EQ(qasm.count("move $"), 4U) << qasm.str();
}

TEST(ResonatorPlacement, RejectsTargetWithoutResonatorRoutes) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("r", 1, 2)),
          llvm::cantFail(Capability::create(
              "cz", 2, 0, {llvm::cantFail(Tuple::create({1, 0}))})),
      })));
  const auto environment = qasmEnvironment(target);
  auto program = llvm::cantFail(
      QCProgram::fromOpenQASMString("OPENQASM 3; qubit[2] q; cz q[0],q[1];"));
  registerTargetCompilationPasses();
  EXPECT_TRUE(failed(runPassPipeline(
      program.module(), "mqt-map-resonator-qubits", {}, &environment, true)));
}

TEST(ResonatorPlacement, MapsAsymmetricCZ) {
  const auto environment = qasmEnvironment(starTarget(SCENARIOS[2]));
  auto program = llvm::cantFail(
      QCProgram::fromOpenQASMString("OPENQASM 3; qubit[2] q; cz q[0],q[1];"));
  auto result =
      runResonatorPasses(std::move(program), environment, MAP_AND_ROUTE);
  ASSERT_TRUE(static_cast<bool>(result)) << llvm::toString(result.takeError());
  const StringRef qasm = result->payload();
  EXPECT_EQ(qasm.count("move $5, $2;"), 2U) << qasm.str();
  EXPECT_EQ(qasm.count("cz $17, $2;"), 1U) << qasm.str();
}

TEST(ResonatorPlacement, MapsRegisterAndRoutingSwapsWithUnitaryLayout) {
  // Reversing the routing SWAP's orientation saves a load and return.
  checkTrianglePlacement(
      "OPENQASM 3; qubit[3] q; r(0.37,0.21) q[0]; r(-0.49,0.13) q[1]; "
      "cz q[0],q[1]; r(0.73,-0.27) q[1]; cz q[1],q[2]; "
      "r(-0.19,0.41) q[2]; cz q[0],q[2]; r(0.23,0.09) q[0];"
      " cz q[1],q[2];");
}

TEST(ResonatorPlacement, SharesVisitsAcrossIndependentRotations) {
  // CZs may commute across a rotation only on an unrelated wire.
  // Routing in source order needs a fifth load and return.
  checkTrianglePlacement(
      "OPENQASM 3; qubit[3] q; cz q[2],q[0]; r(0.37,0.21) q[2]; "
      "cz q[1],q[2]; cz q[0],q[1]; cz q[2],q[0]; r(-0.49,0.13) q[0];");
}

TEST(ResonatorPlacement, IgnoresNumericCalibrationsWhenChoosingCZ) {
  const std::vector<Tuple> homes{
      llvm::cantFail(Tuple::create({0})),
      llvm::cantFail(Tuple::create({1})),
      llvm::cantFail(Tuple::create({2})),
  };
  const auto spoke = llvm::cantFail(Tuple::create({2, 3}));
  // The target supports both a direct CZ and a resonator visit. Even a
  // large change in the direct CZ duration must leave the choice unchanged.
  for (const uint64_t ticks : {1U, 100000U}) {
    SCOPED_TRACE(ticks);
    const auto target = llvm::cantFail(CompilerTarget::create(
        4,
        CompilerTarget::Connectivity::fromCouplings({{0, 1}, {1, 3}, {2, 3}}),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create("r", 1, 2, homes)),
            llvm::cantFail(Capability::create(
                "move", 2, 0,
                {
                    llvm::cantFail(Tuple::create({1, 3}, std::nullopt, 0.998)),
                    spoke,
                },
                std::nullopt, 0.98)),
            llvm::cantFail(Capability::create(
                "cz", 2, 0,
                {
                    llvm::cantFail(Tuple::create({0, 1}, ticks, 0.96)),
                    llvm::cantFail(Tuple::create({1, 3})),
                    spoke,
                },
                std::nullopt, 0.99)),
        }),
        llvm::cantFail(CompilerTarget::DurationUnit::create("ps", 500.))));
    const auto environment = qasmEnvironment(target);
    auto program = llvm::cantFail(
        QCProgram::fromOpenQASMString("OPENQASM 3; qubit[2] q; cz q[0],q[1];"));
    auto result =
        runResonatorPasses(std::move(program), environment, MAP_AND_ROUTE);
    ASSERT_TRUE(static_cast<bool>(result))
        << llvm::toString(result.takeError());
    const StringRef qasm = result->payload();
    EXPECT_EQ(qasm.count("cz $"), 1U) << qasm.str();
    EXPECT_EQ(qasm.count("move $"), 0U) << qasm.str();
  }
}

TEST(ResonatorPlacement, ConnectsDisjointStarsWithANativeCZ) {
  auto scenario = PATCH_BRIDGE;
  scenario.moves = {{5, 2}, {19, 2}, {17, 3}, {23, 3}};
  checkNativeBridge(std::move(scenario),
                    "OPENQASM 3; qubit[4] q; cz q[0],q[1]; "
                    "cz q[2],q[3]; cz q[1],q[2];",
                    2);
}

TEST(ResonatorPlacement, EmbedsTriangleAndPathAcrossMatchedStars) {
  std::vector<Tuple> homes;
  std::vector<Tuple> spokes;
  for (int64_t site = 0; site < 6; ++site) {
    homes.push_back(llvm::cantFail(Tuple::create({site})));
    spokes.push_back(llvm::cantFail(Tuple::create({site, 6 + site / 3})));
  }
  auto czs = spokes;
  for (int64_t site = 0; site < 3; ++site) {
    czs.push_back(llvm::cantFail(Tuple::create({site, site + 3})));
  }
  std::vector<CompilerTarget::Coupling> couplings;
  couplings.reserve(czs.size());
  for (const auto& cz : czs) {
    couplings.emplace_back(cz.sites()[0], cz.sites()[1]);
  }
  const auto target = llvm::cantFail(CompilerTarget::create(
      8, CompilerTarget::Connectivity::fromCouplings(couplings),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("r", 1, 2, homes)),
          llvm::cantFail(Capability::create("measure", 1, 0, homes)),
          llvm::cantFail(Capability::create("move", 2, 0, spokes)),
          llvm::cantFail(Capability::create("cz", 2, 0, czs)),
      })));
  const auto environment = qasmEnvironment(target);
  // Every site has degree three. The triangle {0, 1, 4} must share a
  // resonator, leaving the path 2-5-3 on the other star.
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; qubit[6] q; cz q[0],q[1]; cz q[2],q[5]; "
      "cz q[2],q[0]; cz q[3],q[1]; cz q[1],q[4]; "
      "cz q[3],q[5]; cz q[0],q[4];"));
  auto result =
      runResonatorPasses(std::move(program), environment, MAP_AND_ROUTE);
  ASSERT_TRUE(static_cast<bool>(result)) << llvm::toString(result.takeError());
  const StringRef qasm = result->payload();
  EXPECT_EQ(qasm.count("cz $"), 7U) << qasm.str();
}

TEST(ResonatorPlacement, PreservesLeadingRotationOnLastWirePlaced) {
  auto scenario = PATCH_BRIDGE;
  scenario.moves = {{5, 2}, {19, 2}, {17, 3}, {23, 3}};
  scenario.czs = scenario.moves;
  scenario.czs.push_back({17, 5});
  const auto environment = qasmEnvironment(starTarget(scenario, true));
  // The hub must cross the native bridge to reach the final leaf. Its
  // exchange must leave the leaf's initial rotation on the correct home.
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; qubit[4] q; r(0.37,0.21) q[3]; "
      "cz q[0],q[1]; cz q[0],q[2]; cz q[0],q[3];"));
  registerTargetCompilationPasses();
  ASSERT_TRUE(succeeded(runPassPipeline(program.module(), MAP_AND_ROUTE, {},
                                        &environment, true)));
  auto layout = mappedLayout(program.module());
  ASSERT_TRUE(succeeded(layout));
  ASSERT_TRUE(layout->sites);
  ASSERT_TRUE(layout->routing);
  ASSERT_EQ(layout->initial.size(), 4U);
  const auto leaf = layout->initial[3];
  EXPECT_EQ((*layout->routing)[leaf], leaf);
  const auto site = (*layout->sites)[leaf];
  EXPECT_TRUE(site == 19 || site == 23);
  auto result = CompiledProgram::serialize(std::move(program), environment);
  ASSERT_TRUE(static_cast<bool>(result)) << llvm::toString(result.takeError());
  const StringRef qasm = result->payload();
  EXPECT_TRUE(qasm.contains(") $" + std::to_string(site) + ";")) << qasm.str();
  EXPECT_EQ(qasm.count("cz $"), 6U) << qasm.str();
  EXPECT_EQ(qasm.count("move $"), 4U) << qasm.str();
}

TEST(ResonatorPlacement, UsesSiteWithOnlyANativeCZ) {
  auto scenario = PATCH_BRIDGE;
  scenario.qubits = {5, 17, 19};
  scenario.moves = {{17, 3}, {19, 3}};
  checkNativeBridge(std::move(scenario),
                    "OPENQASM 3; qubit[3] q; cz q[0],q[1]; "
                    "cz q[1],q[2];",
                    1);
}

TEST(ResonatorPlacement, ComposesCircuitLayoutWithoutReorderingReadout) {
  const TargetEnvironment environment(
      starTarget(PATCH_BRIDGE),
      llvm::cantFail(
          PayloadSpecification::forProgramFormat(ProgramFormat::IQMJSON)));
  const mlir::mqt::QubitLayout circuit{
      .initial = {1, 0},
      .routing = std::vector<int64_t>{1, 0},
      .inputCount = 1,
  };
  auto program = llvm::cantFail(QCProgram::fromOpenQASMString(
      "OPENQASM 3; qubit a; qubit b; bit[2] c; r(0.37,0.21) a; "
      "cz a,b; c[0]=measure b; c[1]=measure a;"));
  program.module()->setAttr(mlir::mqt::kLayoutAttr,
                            circuit.toAttr(program.module().getContext()));
  registerTargetCompilationPasses();
  ASSERT_TRUE(succeeded(runPassPipeline(program.module(), MAP_AND_ROUTE, {},
                                        &environment, true)));
  auto layout = mappedLayout(program.module());
  ASSERT_TRUE(succeeded(layout));
  EXPECT_EQ(layout->initial, (std::vector<int64_t>{1, 0, 2, 3}));
  ASSERT_TRUE(layout->routing);
  EXPECT_EQ(*layout->routing, (std::vector<int64_t>{1, 0, 2, 3}));
  EXPECT_EQ(layout->inputCount, 1);
  ASSERT_TRUE(layout->sites);
  EXPECT_EQ(*layout->sites, (std::vector<int64_t>{5, 17, 19, 23}));
  auto result = CompiledProgram::serialize(std::move(program), environment);
  ASSERT_TRUE(static_cast<bool>(result)) << llvm::toString(result.takeError());
  const auto json = llvm::cantFail(llvm::json::parse(result->payload()));
  const auto& instructions = *json.getAsObject()->getArray("instructions");
  ASSERT_GE(instructions.size(), 2U);
  const std::array<const char*, 2> names{"QB2", "QB1"};
  // Serialization sorts physical readout and records the output permutation.
  ASSERT_TRUE(result->resultLayout());
  const auto& readoutLayout = *result->resultLayout();
  EXPECT_EQ(readoutLayout.rawWidth, names.size());
  ASSERT_EQ(readoutLayout.bits.size(), names.size());
  for (size_t bit = 0; bit < names.size(); ++bit) {
    ASSERT_TRUE(readoutLayout.bits[bit]);
    const auto rawBit = *readoutLayout.bits[bit];
    ASSERT_LT(rawBit, names.size());
    const auto& readout =
        *instructions[instructions.size() - names.size() + rawBit]
             .getAsObject();
    EXPECT_EQ(readout.getString("name"), "measure");
    EXPECT_EQ(*readout.getArray("locus"), (llvm::json::Array{names[bit]}));
    EXPECT_EQ(readout.getObject("args")->getString("key"),
              "c_2_0_" + std::to_string(rawBit));
  }
}

TEST(ResonatorPlacement, PlacementRequiresGateAndMeasurement) {
  for (const bool global : {false, true}) {
    const auto target = llvm::cantFail(CompilerTarget::create(
        3, CompilerTarget::Connectivity::allToAll(),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create(
                "x", 1, 0,
                global ? std::vector<Tuple>{}
                       : std::vector{llvm::cantFail(Tuple::create({0})),
                                     llvm::cantFail(Tuple::create({1})),})),
            llvm::cantFail(
                Capability::create("measure", 1, 0,
                                   {llvm::cantFail(Tuple::create({0})),
                                    llvm::cantFail(Tuple::create({2})),})),
            llvm::cantFail(Capability::create("reset", 1, 0)),
            llvm::cantFail(Capability::create(
                "barrier", Capability::Arity::variadic(1), 0)),
        })));
    EXPECT_EQ(target.placeableSites(), global ? (std::vector<int64_t>{0, 2})
                                              : (std::vector<int64_t>{0}));
  }
}

TEST(ResonatorPlacement, RejectsDisjointGateAndReadoutSites) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create(
              "u", 1, 3, {llvm::cantFail(Tuple::create({0}))})),
          llvm::cantFail(Capability::create(
              "measure", 1, 0, {llvm::cantFail(Tuple::create({1}))})),
      })));
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                  ProgramFormat::QIRAdaptive)));
  auto output = runDefaultPipeline(CompilerInput(OpenQASMProgram(BELL_SOURCE)),
                                   ProgramFormat::QIRAdaptive, environment);
  ASSERT_FALSE(static_cast<bool>(output));
  EXPECT_TRUE(
      llvm::StringRef(llvm::toString(output.takeError()))
          .contains(
              "no site supports the operations required for qubit placement"));
}

TEST(ResonatorPlacement, KeepsLargestConnectedComponentAndDropsOversizedGates) {
  const auto sitesExcept = [](std::initializer_list<int64_t> missing) {
    std::vector<Tuple> tuples;
    for (int64_t site = 0; site < 6; ++site) {
      if (!llvm::is_contained(missing, site)) {
        tuples.push_back(llvm::cantFail(Tuple::create({site})));
      }
    }
    return tuples;
  };
  // Without readout on 3, the first projection selects 0–2. With global
  // readout, all six sites qualify. Only 4 and 5 form a calibrated pair.
  for (const bool globalReadout : {false, true}) {
    SCOPED_TRACE(globalReadout);
    const auto target = llvm::cantFail(CompilerTarget::create(
        6,
        CompilerTarget::Connectivity::fromCouplings(
            {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}),
        CompilerTarget::NativeOperations::fromOperations({
            llvm::cantFail(Capability::create("rz", 1, 1)),
            llvm::cantFail(Capability::create(
                "sx", 1, 0,
                globalReadout ? sitesExcept({1, 3}) : sitesExcept({1}))),
            llvm::cantFail(Capability::create("cx", 2, 0)),
            llvm::cantFail(Capability::create("ccx", 3, 0)),
            llvm::cantFail(Capability::create(
                "measure", 1, 0,
                globalReadout ? std::vector<Tuple>{} : sitesExcept({3}))),
        })));
    TargetEnvironment environment(
        target, llvm::cantFail(
                    PayloadSpecification::create({.id = "qasm3"}, {}, true)));
    auto output = runDefaultPipeline(
        CompilerInput(OpenQASMProgram(
            "OPENQASM 3; include \"stdgates.inc\"; "
            "qubit[2] q; bit[2] c; h q[0]; cx q[0],q[1]; c=measure q;")),
        ProgramFormat::QC, environment);
    ASSERT_TRUE(static_cast<bool>(output))
        << llvm::toString(output.takeError());
    EXPECT_EQ(std::get<QCProgram>(*output).inspect().staticQubits,
              (std::vector<uint64_t>{4, 5}));
  }
}

TEST(ResonatorPlacement, RequiresCompilerTargetableUnarySignature) {
  const auto target = llvm::cantFail(CompilerTarget::create(
      4, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create(
              "x", 1, 0, {llvm::cantFail(Tuple::create({0}))})),
          llvm::cantFail(Capability::create(
              "h", 1, 0, {llvm::cantFail(Tuple::create({1}))})),
          llvm::cantFail(Capability::create(
              "vendor", 1, 0, {llvm::cantFail(Tuple::create({2}))})),
          llvm::cantFail(
              Capability::create("rx", 1, 0,
                                 {
                                     llvm::cantFail(Tuple::create({3})),
                                 })),
          llvm::cantFail(Capability::create("measure", 1, 0)),
      })));
  EXPECT_EQ(target.placeableSites(), (std::vector<int64_t>{0, 1}));
}

} // namespace
