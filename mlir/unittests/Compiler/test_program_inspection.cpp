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
#include "mqt/Dialect/MQT/Transforms/Passes.h"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

template <class Program>
static void expectCounts(const Program& program, const size_t single,
                         const size_t two,
                         const std::map<std::string, size_t>& expected) {
  size_t total = 0;
  for (const auto& [symbol, count] : expected) {
    total += count;
  }
  const auto info = program.inspect();
  EXPECT_EQ(info.numGates, total);
  EXPECT_EQ(info.numSingleQubitGates, single);
  EXPECT_EQ(info.numTwoQubitGates, two);
  EXPECT_EQ(info.gateCounts, expected);
}

static void expectDepth(llvm::Expected<mlir::QCProgram> qc,
                        std::optional<size_t> expected) {
  MQT_ASSERT_SUCCESS(qc);
  EXPECT_EQ(qc->inspect().depth, expected);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  EXPECT_EQ(qco->inspect().depth, expected);
}

namespace {
struct InspectQuantumProgramPass final
    : mlir::PassWrapper<InspectQuantumProgramPass,
                        mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InspectQuantumProgramPass)

  explicit InspectQuantumProgramPass(
      std::vector<mlir::QuantumProgramInfo>& snapshots)
      : snapshots_(snapshots) {}

protected:
  void runOnOperation() override {
    snapshots_.push_back(getAnalysis<mlir::QuantumProgramInfo>());
    markAllAnalysesPreserved();
  }

private:
  std::vector<mlir::QuantumProgramInfo>& snapshots_;
};

TEST(ProgramInspection, AnalysisPassPreservesQCAndQCO) {
  auto qc = mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[2] q;
    h q[0]; cx q[0], q[1];
  )");
  MQT_ASSERT_SUCCESS(qc);
  auto qco = qc->copy().intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  const auto originalQC = qc->str();
  const auto originalQCO = qco->str();

  for (auto moduleOp : {qc->module(), qco->module()}) {
    std::vector<mlir::QuantumProgramInfo> snapshots;
    mlir::PassManager manager(moduleOp.getContext());
    manager.addPass(std::make_unique<InspectQuantumProgramPass>(snapshots));
    manager.addPass(std::make_unique<InspectQuantumProgramPass>(snapshots));
    ASSERT_TRUE(mlir::succeeded(manager.run(moduleOp)));
    ASSERT_EQ(snapshots.size(), 2);
    for (const auto& info : snapshots) {
      EXPECT_EQ(info.numQubits, 2);
      EXPECT_EQ(info.numGates, 2);
      EXPECT_EQ(info.depth, 2);
      EXPECT_EQ(info.numSingleQubitGates, 1);
      EXPECT_EQ(info.numTwoQubitGates, 1);
      EXPECT_EQ(info.gateCounts,
                (std::map<std::string, size_t>{{"cx", 1}, {"h", 1}}));
    }
    EXPECT_EQ(snapshots[0].operationCounts, snapshots[1].operationCounts);
    EXPECT_TRUE(mlir::succeeded(mlir::verify(moduleOp)));
  }
  EXPECT_EQ(qc->str(), originalQC);
  EXPECT_EQ(qco->str(), originalQCO);
  EXPECT_EQ(qc->inspect().gateCounts, qco->inspect().gateCounts);
}

TEST(ProgramInspection, AnalysisRefreshesAfterTransformation) {
  auto qco = mlir::QCOProgram::fromMLIRString(R"(
    module {
      func.func @main() -> i1 attributes {mqt.entry_point} {
        %q = qco.alloc : !qco.qubit
        %a = qco.h %q : !qco.qubit
        %b = qco.h %a : !qco.qubit
        %c = qco.x %b : !qco.qubit
        %out, %bit = qco.measure %c : !qco.qubit
        qco.sink %out : !qco.qubit
        return %bit : i1
      }
    }
  )");
  MQT_ASSERT_SUCCESS(qco);
  std::vector<mlir::QuantumProgramInfo> snapshots;
  mlir::PassManager manager(qco->module().getContext());
  manager.addPass(std::make_unique<InspectQuantumProgramPass>(snapshots));
  manager.addPass(mlir::mqt::createSimplifyQuantum());
  manager.addPass(std::make_unique<InspectQuantumProgramPass>(snapshots));
  ASSERT_TRUE(mlir::succeeded(manager.run(qco->module())));
  ASSERT_EQ(snapshots.size(), 2);
  EXPECT_EQ(snapshots[0].depth, 4);
  EXPECT_EQ(snapshots[1].depth, 2);
  EXPECT_EQ(snapshots[0].numGates, 4);
  EXPECT_EQ(snapshots[0].gateCounts, (std::map<std::string, size_t>{
                                         {"h", 2}, {"measure", 1}, {"x", 1}}));
  EXPECT_EQ(snapshots[1].numGates, 2);
  EXPECT_EQ(snapshots[1].gateCounts,
            (std::map<std::string, size_t>{{"measure", 1}, {"x", 1}}));
  EXPECT_EQ(snapshots[1].numQubits, 1);
  EXPECT_EQ(snapshots[1].gateCounts, qco->inspect().gateCounts);
}

TEST(ProgramInspection, CountCallsAndNestedModifiersOnce) {
  auto qc = mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    gate foo a { h a; x a; }
    qubit[3] q;
    bit c;
    foo q[0];
    ctrl @ foo q[0], q[1];
    ctrl @ inv @ x q[0], q[1];
    ctrl(2) @ inv @ x q[0], q[1], q[2];
    inv @ h q[0];
    pow(2) @ h q[1];
    gphase(0.3);
    h q[0];
    swap q[0], q[1];
    ccx q[0], q[1], q[2];
    ctrl @ swap q[0], q[1], q[2];
    inv @ cx q[0], q[1];
    cx q[0], q[1];
    cz q[0], q[1];
    crx(0.2) q[0], q[1];
    crx(0.4) q[0], q[1];
    barrier q[0];
    barrier q[0], q[1];
    c = measure q[0];
    reset q[1];
  )");
  MQT_ASSERT_SUCCESS(qc);
  const std::map<std::string, size_t> expected{
      {"foo", 1},     {"ctrl(foo)", 1}, {"ctrl(inv(x))", 1},
      {"inv(h)", 1},  {"pow(h)", 1},    {"ctrl(2,inv(x))", 1},
      {"gphase", 1},  {"h", 1},         {"swap", 1},
      {"ccx", 1},     {"cswap", 1},     {"inv(cx)", 1},
      {"cx", 1},      {"cz", 1},        {"crx", 2},
      {"measure", 1}, {"reset", 1},
  };
  expectCounts(*qc, 6, 8, expected);
  EXPECT_FALSE(qc->inspect().depth);
  EXPECT_EQ(qc->operationCounts().at("qc.barrier"), 2);
  EXPECT_FALSE(qc->inspect().hasControlFlow);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  expectCounts(*qco, 6, 8, expected);
  EXPECT_FALSE(qco->inspect().depth);
  EXPECT_EQ(qco->operationCounts().at("qco.barrier"), 2);
}

TEST(ProgramInspection, CompositeAndUnusedTargetModifiersStayAtomic) {
  auto qc = mlir::QCProgram::fromMLIRString(R"(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %a = qc.alloc : !qc.qubit
        %b = qc.alloc : !qc.qubit
        %c = qc.alloc : !qc.qubit
        %power = arith.constant 0.5 : f64
        qc.ctrl(%a) targets(%t = %b) {
          qc.h %t : !qc.qubit
          qc.x %t : !qc.qubit
          qc.yield
        } : {!qc.qubit}, {!qc.qubit}
        qc.inv (%t = %a) {
          qc.h %t : !qc.qubit
          qc.x %t : !qc.qubit
          qc.yield
        } : !qc.qubit
        qc.pow(%power) (%t = %b) {
          qc.h %t : !qc.qubit
          qc.x %t : !qc.qubit
          qc.yield
        } : !qc.qubit
        qc.ctrl(%a) targets(%x = %b, %unused = %c) {
          qc.x %x : !qc.qubit
          qc.yield
        } : {!qc.qubit}, {!qc.qubit, !qc.qubit}
        qc.dealloc %a : !qc.qubit
        qc.dealloc %b : !qc.qubit
        qc.dealloc %c : !qc.qubit
        return
      }
    }
  )");
  MQT_ASSERT_SUCCESS(qc);
  const std::map<std::string, size_t> expected{
      {"ctrl", 2},
      {"inv", 1},
      {"pow", 1},
  };
  expectCounts(*qc, 2, 1, expected);
  EXPECT_EQ(qc->inspect().depth, 3);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  expectCounts(*qco, 2, 1, expected);
  EXPECT_EQ(qco->inspect().depth, 3);
}

TEST(ProgramInspection, QCOCountsNativeThreeQubitGates) {
  auto qco = mlir::QCOProgram::fromMLIRString(R"(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %a = qco.alloc : !qco.qubit
        %b = qco.alloc : !qco.qubit
        %c = qco.alloc : !qco.qubit
        %x, %y, %z = qco.rccx %a, %b, %c : !qco.qubit, !qco.qubit, !qco.qubit
        qco.sink %x : !qco.qubit
        qco.sink %y : !qco.qubit
        qco.sink %z : !qco.qubit
        return
      }
    }
  )");
  MQT_ASSERT_SUCCESS(qco);
  expectCounts(*qco, 0, 0, {{"rccx", 1}});
}

TEST(ProgramInspection, InspectSortedDistinctStaticSites) {
  auto qc = mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    x $5; h $2; z $5;
  )");
  MQT_ASSERT_SUCCESS(qc);
  const std::vector<uint64_t> sites{2, 5};
  EXPECT_EQ(qc->inspect().numQubits, 2);
  EXPECT_EQ(qc->inspect().staticQubits, sites);
  EXPECT_EQ(qc->inspect().depth, 2);
  EXPECT_FALSE(qc->inspect().hasControlFlow);
}

TEST(ProgramInspection, UnknownAndEmptyWidthsDiffer) {
  auto empty = mlir::QCProgram::fromMLIRString(
      "module { func.func @main() attributes {mqt.entry_point} { return } }");
  auto context = mlir::createCompilerContext();
  auto library = mlir::parseSourceString<mlir::ModuleOp>(R"(
    module {
      func.func @helper(%q: !qc.qubit) {
        qc.h %q : !qc.qubit
        return
      }
    }
  )",
                                                         context.get());
  auto dynamic = mlir::QCProgram::fromMLIRString(R"(
    module {
      func.func @main(%n: index) attributes {mqt.entry_point} {
        %q = memref.alloc(%n) : memref<?x!qc.qubit>
        memref.dealloc %q : memref<?x!qc.qubit>
        return
      }
    }
  )");
  MQT_ASSERT_SUCCESS(empty);
  ASSERT_TRUE(library);
  MQT_ASSERT_SUCCESS(dynamic);
  EXPECT_EQ(empty->inspect().numQubits, 0);
  EXPECT_EQ(empty->inspect().depth, 0);
  EXPECT_TRUE(empty->inspect().gateCounts.empty());
  const mlir::QuantumProgramInfo libraryInfo(*library);
  EXPECT_FALSE(libraryInfo.numQubits);
  EXPECT_FALSE(libraryInfo.depth);
  EXPECT_EQ(libraryInfo.numGates, 0);
  EXPECT_TRUE(libraryInfo.gateCounts.empty());
  EXPECT_FALSE(dynamic->inspect().numQubits);
  auto qco = std::move(*dynamic).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  EXPECT_FALSE(qco->inspect().numQubits);
}

TEST(ProgramInspection, AllocationsAddWidthButStoredReferencesDoNot) {
  auto qc = mlir::QCProgram::fromMLIRString(R"(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %i = arith.constant 0 : index
        %q = qc.alloc : !qc.qubit
        %register = memref.alloc() : memref<2x!qc.qubit>
        %refs = memref.alloca() : memref<1x!qc.qubit>
        memref.store %q, %refs[%i] : memref<1x!qc.qubit>
        qc.h %q : !qc.qubit
        %alias = memref.load %refs[%i] : memref<1x!qc.qubit>
        qc.x %alias : !qc.qubit
        qc.dealloc %q : !qc.qubit
        memref.dealloc %register : memref<2x!qc.qubit>
        return
      }
    }
  )");
  MQT_ASSERT_SUCCESS(qc);
  EXPECT_EQ(qc->inspect().numQubits, 3);
  EXPECT_EQ(qc->inspect().depth, 2);
}

TEST(ProgramInspection, AllocationWidthOverflowIsUnknown) {
  for (const std::string allocations : {
           R"(
        %a = memref.alloc() : memref<9223372036854775807x!qc.qubit>
        %b = memref.alloc() : memref<9223372036854775807x!qc.qubit>
        %c = memref.alloc() : memref<2x!qc.qubit>
        %q = qc.alloc : !qc.qubit
           )",
           "%q = memref.alloc() : memref<4294967296x4294967296x!qc.qubit>",
       }) {
    SCOPED_TRACE(allocations);
    auto qc = mlir::QCProgram::fromMLIRString(
        "module { func.func @main() attributes {mqt.entry_point} { " +
        allocations + " return } }");
    MQT_ASSERT_SUCCESS(qc);
    EXPECT_FALSE(qc->inspect().numQubits);
  }
}

TEST(ProgramInspection, QuantumInputsHaveUnknownWidthAndBranchesAreDetected) {
  auto input = mlir::QCProgram::fromMLIRString(R"(
    module {
      func.func @main(%q: !qc.qubit) attributes {mqt.entry_point} {
        qc.h %q : !qc.qubit
        return
      }
    }
  )");
  MQT_ASSERT_SUCCESS(input);
  EXPECT_FALSE(input->inspect().numQubits);
  EXPECT_FALSE(input->inspect().depth);
  auto branches = mlir::QCProgram::fromMLIRString(R"(
    module {
      func.func @main() attributes {mqt.entry_point} {
        cf.br ^next
      ^next:
        return
      }
    }
  )");
  MQT_ASSERT_SUCCESS(branches);
  EXPECT_TRUE(branches->inspect().hasControlFlow);
  EXPECT_FALSE(branches->inspect().depth);
  EXPECT_EQ(branches->inspect().controlFlowCounts,
            (std::map<std::string, size_t>{{"cf.br", 1}}));
}

TEST(ProgramInspection, InspectionIncludesHelpersButNotNestedModules) {
  auto qc = mlir::QCProgram::fromMLIRString(R"(
    module {
      func.func @main() attributes {mqt.entry_point} { return }
      func.func private @helper(%condition: i1) {
        %q = qc.static 5 : !qc.qubit
        scf.if %condition { qc.h %q : !qc.qubit }
        return
      }
      module {
        func.func @nested() {
          %q = qc.static 99 : !qc.qubit
          qc.x %q : !qc.qubit
          return
        }
      }
    }
  )");
  MQT_ASSERT_SUCCESS(qc);
  const auto info = qc->inspect();
  EXPECT_EQ(info.staticQubits, (std::vector<uint64_t>{5}));
  EXPECT_EQ(info.numQubits, 1);
  EXPECT_TRUE(info.hasControlFlow);
  EXPECT_EQ(info.depth, 0);
  expectCounts(*qc, 0, 0, {});
  EXPECT_TRUE(qc->inspect().controlFlowCounts.empty());
  EXPECT_EQ(info.operationCounts, qc->operationCounts());
  EXPECT_EQ(info.operationCounts,
            (std::map<std::string, size_t>{{"builtin.module", 2},
                                           {"func.func", 3},
                                           {"func.return", 3},
                                           {"qc.static", 2},
                                           {"qc.h", 1},
                                           {"qc.x", 1},
                                           {"scf.if", 1},
                                           {"scf.yield", 1}}));
}

TEST(ProgramInspection, CountGatesInStructuredControlFlow) {
  const std::string qasm = R"(OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit condition = measure q[0];
int selector = 1;
if (condition) {
  for int i in [0:2] {
    x q[i];
  }
} else {
  cx q[0], q[1];
}
while (condition) {
  ctrl @ x q[0], q[1];
}
switch (selector) {
  case 1 {
    swap q[0], q[1];
  }
  default {
    z q[2];
  }
}
)";
  auto qc = mlir::QCProgram::fromOpenQASMString(qasm);
  MQT_ASSERT_SUCCESS(qc);
  const std::map<std::string, size_t> expectedCounts{
      {"cx", 2}, {"measure", 1}, {"swap", 1}, {"x", 1}, {"z", 1},
  };
  expectCounts(*qc, 3, 3, expectedCounts);
  const auto qcInfo = qc->inspect();
  EXPECT_EQ(qcInfo.numQubits, 3);
  EXPECT_TRUE(qcInfo.hasControlFlow);
  EXPECT_FALSE(qcInfo.depth);
  EXPECT_EQ(qcInfo.controlFlowCounts,
            (std::map<std::string, size_t>{{"scf.if", 1},
                                           {"scf.for", 1},
                                           {"scf.while", 1},
                                           {"scf.index_switch", 1}}));
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  expectCounts(*qco, 3, 3, expectedCounts);
  const auto qcoInfo = qco->inspect();
  EXPECT_EQ(qcoInfo.numQubits, 3);
  EXPECT_TRUE(qcoInfo.hasControlFlow);
  EXPECT_FALSE(qcoInfo.depth);
  EXPECT_EQ(qcoInfo.controlFlowCounts,
            (std::map<std::string, size_t>{{"qco.if", 1},
                                           {"scf.for", 1},
                                           {"scf.while", 1},
                                           {"qco.index_switch", 1}}));
}

TEST(ProgramInspection, DepthFollowsQubitDependencies) {
  expectDepth(mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[4] q;
    h q[0]; x q[1]; y q[2];
    h q[0];
    cx q[0], q[1];
    cx q[2], q[3];
    ccx q[1], q[2], q[3];
  )"),
              4);
}

TEST(ProgramInspection, BarriersAlignOnlyTheirQubits) {
  expectDepth(mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[3] q;
    h q[0]; delay[1dt] q[0];
    barrier q[0], q[1];
    reset q[1];
    id q[2]; x q[2];
  )"),
              3);
  expectDepth(mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit q;
    barrier q; gphase(0.3);
  )"),
              0);
}

TEST(ProgramInspection, MeasurementWaitsForItsDestination) {
  expectDepth(mlir::QCProgram::fromMLIRString(R"(
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %q = qc.static 0 : !qc.qubit
      %r = qc.static 1 : !qc.qubit
      %a = qc.measure %q : !qc.qubit -> i1
      cbit.write %a, %c : i1, !cbit.reg<1>
      %b = qc.measure %r : !qc.qubit -> i1
      cbit.write %b, %c : i1, !cbit.reg<1>
      qc.x %r : !qc.qubit
      return %c : !cbit.reg<1>
    }
  )"),
              3);
  expectDepth(mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[3] q; bit[2] c = "00"; bit[2] dst;
    h q[0];
    c[0] = measure q[0];
    c[1] = measure q[1];
    dst = c;
    dst[1] = measure q[2];
  )"),
              3);
}

TEST(ProgramInspection, ModifierWaitsForCapturedMeasurement) {
  expectDepth(mlir::QCProgram::fromMLIRString(R"(
    func.func @main() attributes {mqt.entry_point} {
      %q = qc.static 0 : !qc.qubit
      %r = qc.static 1 : !qc.qubit
      %m = qc.measure %q : !qc.qubit -> i1
      qc.inv (%a = %r) {
        %angle = arith.uitofp %m : i1 to f64
        qc.rx(%angle) %a : !qc.qubit
        qc.yield
      } : !qc.qubit
      return
    }
  )"),
              2);
}

TEST(ProgramInspection, SavedMeasurementsKeepTheirLayer) {
  expectDepth(mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[3] q; bit c;
    c = measure q[0];
    bool saved = c;
    h q[1]; h q[1]; h q[1];
    c = measure q[1];
    rx(float(saved)) q[2];
  )"),
              4);
  // Forwarding the load of c makes the final copy use the measurement
  // result directly. It still cannot reserve dst for the first measurement.
  auto qc = mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[3] q; bit c; bit dst;
    c = measure q[0];
    bool saved = c;
    dst = measure q[1];
    rx(float(dst)) q[2];
    dst = saved;
  )");
  MQT_ASSERT_SUCCESS(qc);
  EXPECT_EQ(qc->inspect().depth, 2);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  EXPECT_EQ(qco->inspect().depth, 2);
  mlir::PassManager manager(qco->module().getContext());
  manager.addPass(mlir::createCanonicalizerPass());
  ASSERT_TRUE(mlir::succeeded(manager.run(qco->module())));
  EXPECT_EQ(qco->inspect().depth, 2);
}

TEST(ProgramInspection, DepthFollowsQubitReferences) {
  auto qc = mlir::QCProgram::fromMLIRString(R"(
    func.func @main() attributes {mqt.entry_point} {
      %i = arith.constant 0 : index
      %q = qc.static 0 : !qc.qubit
      %refs = memref.alloca() : memref<1x!qc.qubit>
      memref.store %q, %refs[%i] : memref<1x!qc.qubit>
      qc.h %q : !qc.qubit
      %cast = memref.cast %refs : memref<1x!qc.qubit> to memref<?x!qc.qubit>
      %alias = memref.load %cast[%i] : memref<?x!qc.qubit>
      qc.z %alias : !qc.qubit
      memref.store %alias, %refs[%i] : memref<1x!qc.qubit>
      return
    }
  )");
  MQT_ASSERT_SUCCESS(qc);
  EXPECT_EQ(qc->inspect().depth, 2);
}

TEST(ProgramInspection, DepthFollowsQubitsThroughPackedTensors) {
  auto qco = mlir::QCOProgram::fromMLIRString(R"(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %zero = arith.constant 0 : index
        %q0 = qco.static 0 : !qco.qubit
        %q1 = qco.h %q0 : !qco.qubit
        %q2 = qco.x %q1 : !qco.qubit
        %packed = qtensor.from_elements %q2 : tensor<1x!qco.qubit>
        %rest, %q3 = qtensor.extract %packed[%zero] : tensor<1x!qco.qubit>
        %q4 = qco.z %q3 : !qco.qubit
        %restored = qtensor.insert %q4 into %rest[%zero] : tensor<1x!qco.qubit>
        %final, %q5 = qtensor.extract %restored[%zero] : tensor<1x!qco.qubit>
        %q6 = qco.h %q5 : !qco.qubit
        qco.sink %q6 : !qco.qubit
        qtensor.dealloc %final : tensor<1x!qco.qubit>
        return
      }
    }
  )");
  MQT_ASSERT_SUCCESS(qco);
  EXPECT_EQ(qco->inspect().depth, 4);
}

TEST(ProgramInspection, UnknownDepthForUnresolvedStorage) {
  expectDepth(mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[2] q; bit c; array[float, 1] a;
    c = measure q[0];
    a[0] = float(c);
    rx(a[0]) q[1];
  )"),
              std::nullopt);
  constexpr std::array cases{
      R"(%reg = memref.alloc() : memref<2x!qc.qubit>
         %qubit = memref.load %reg[%index] : memref<2x!qc.qubit>
         qc.h %qubit : !qc.qubit)",
      R"(%refs = memref.alloca() : memref<1x!qc.qubit>
         memref.store %q, %refs[%index] : memref<1x!qc.qubit>)",
      R"(%refs = memref.alloca() : memref<1x!qc.qubit>
         memref.store %q, %refs[%i] : memref<1x!qc.qubit>
         %alias = memref.load %refs[%i] : memref<1x!qc.qubit>
         %r = qc.alloc : !qc.qubit
         memref.store %r, %refs[%i] : memref<1x!qc.qubit>
         qc.h %q : !qc.qubit
         qc.x %alias : !qc.qubit)",
      R"(%reg = memref.alloc() : memref<1x!qc.qubit>
         memref.store %q, %reg[%i] : memref<1x!qc.qubit>)",
      R"(%a = memref.alloca() : memref<1x!qc.qubit>
         %b = memref.alloca() : memref<1x!qc.qubit>
         memref.store %q, %a[%i] : memref<1x!qc.qubit>
         memref.copy %a, %b : memref<1x!qc.qubit> to memref<1x!qc.qubit>
         %r = memref.load %b[%i] : memref<1x!qc.qubit>
         qc.x %r : !qc.qubit)",
      R"(%c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
         %t = arith.constant true
         %alias = arith.select %t, %c, %c : !cbit.reg<1>
         %m = qc.measure %q : !qc.qubit -> i1
         cbit.store %m, %alias[%i] : !cbit.reg<1>)",
      R"(%bits = memref.alloca() : memref<i1>
         %m = qc.measure %q : !qc.qubit -> i1
         memref.store %m, %bits[] : memref<i1>)",
      R"(%c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
         %m = qc.measure %q : !qc.qubit -> i1
         cbit.store %m, %c[%index] : !cbit.reg<2>)",
  };
  for (const auto* body : cases) {
    SCOPED_TRACE(body);
    auto qc = mlir::QCProgram::fromMLIRString(std::string(R"(
      func.func @main(%index: index) attributes {mqt.entry_point} {
        %i = arith.constant 0 : index
        %q = qc.alloc : !qc.qubit
    )") + body + " return }");
    MQT_ASSERT_SUCCESS(qc);
    EXPECT_FALSE(qc->inspect().depth);
  }
}

TEST(ProgramInspection, UnknownDepthForControlFlowAndCalls) {
  expectDepth(mlir::QCProgram::fromMLIRString(R"(
    func.func private @helper() { return }
    func.func @main() attributes {mqt.entry_point} {
      func.call @helper() : () -> ()
      return
    }
  )"),
              std::nullopt);
  for (const auto* statement : {
           "while (c) { x q[0]; }",
           "switch (int(c)) { case 1 { x q[0]; } }",
           "inv @ foo q[1];",
       }) {
    SCOPED_TRACE(statement);
    expectDepth(mlir::QCProgram::fromOpenQASMString(std::string(R"(
      OPENQASM 3.0; include "stdgates.inc";
      gate foo a { h a; }
      qubit[2] q; bit c = measure q[0];
    )") + statement),
                std::nullopt);
  }
}

} // namespace
