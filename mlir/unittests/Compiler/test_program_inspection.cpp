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

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

static void expectCounts(const mlir::QuantumProgramInfo& info, size_t single,
                         size_t two,
                         const std::map<std::string, size_t>& expected) {
  EXPECT_EQ(info.numGates,
            llvm::accumulate(llvm::make_second_range(expected), size_t{0}));
  EXPECT_EQ(info.numSingleQubitGates, single);
  EXPECT_EQ(info.numTwoQubitGates, two);
  EXPECT_EQ(info.gateCounts, expected);
}

static void checkBoth(llvm::Expected<mlir::QCProgram> qc, auto check,
                      bool canonicalize = false) {
  MQT_ASSERT_SUCCESS(qc);
  check(*qc, /*qco=*/false);
  auto qco = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(qco));
  check(*qco, /*qco=*/true);
  if (canonicalize) {
    mlir::PassManager manager(qco->module().getContext());
    manager.addPass(mlir::createCanonicalizerPass());
    ASSERT_TRUE(mlir::succeeded(manager.run(qco->module())));
    check(*qco, /*qco=*/true);
  }
}

static void checkCircuit(const std::string& body, std::optional<size_t> depth,
                         bool canonicalize = false) {
  SCOPED_TRACE(body);
  auto qc = mlir::QCProgram::fromOpenQASMString(
      R"(OPENQASM 3.0; include "stdgates.inc"; qubit[4] q; )" + body);
  checkBoth(
      std::move(qc),
      [&](const auto& program, bool) {
        EXPECT_EQ(program.inspect().depth, depth);
      },
      canonicalize);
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

TEST(ProgramInspection, AnalysisIsPreservedUntilTransformation) {
  auto qc = mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[2] q; h q[0]; h q[0]; cx q[0], q[1]; bit c = measure q[1];
  )");
  checkBoth(std::move(qc), [](const auto& program, bool qco) {
    auto moduleOp = program.module();
    const auto original = program.str();
    std::vector<mlir::QuantumProgramInfo> snapshots;
    mlir::PassManager manager(moduleOp.getContext());
    manager.addPass(std::make_unique<InspectQuantumProgramPass>(snapshots));
    manager.addPass(std::make_unique<InspectQuantumProgramPass>(snapshots));
    ASSERT_TRUE(mlir::succeeded(manager.run(moduleOp)));
    ASSERT_EQ(snapshots.size(), 2);
    EXPECT_EQ(program.str(), original);
    EXPECT_TRUE(mlir::succeeded(mlir::verify(moduleOp)));
    EXPECT_EQ(snapshots[0].operationCounts, snapshots[1].operationCounts);
    for (const auto& info : snapshots) {
      EXPECT_EQ(info.numQubits, 2);
      EXPECT_EQ(info.depth, 4);
      expectCounts(info, 3, 1, {{"h", 2}, {"cx", 1}, {"measure", 1}});
    }
    if (!qco) {
      return;
    }
    snapshots.clear();
    manager.addPass(mlir::mqt::createSimplifyQuantum());
    manager.addPass(std::make_unique<InspectQuantumProgramPass>(snapshots));
    ASSERT_TRUE(mlir::succeeded(manager.run(moduleOp)));
    ASSERT_EQ(snapshots.size(), 3);
    EXPECT_EQ(snapshots[1].depth, 4);
    const auto& result = snapshots.back();
    EXPECT_EQ(result.numQubits, 2);
    EXPECT_EQ(result.depth, 2);
    expectCounts(result, 1, 1, {{"cx", 1}, {"measure", 1}});
    EXPECT_EQ(result.gateCounts, program.inspect().gateCounts);
  });
}

TEST(ProgramInspection, CountCallsAndNestedModifiersOnce) {
  auto qc = mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    gate foo a { h a; x a; }
    qubit[3] q; bit c;
    foo q[0]; ctrl @ foo q[0], q[1];
    ctrl @ inv @ x q[0], q[1];
    ctrl(2) @ inv @ x q[0], q[1], q[2];
    inv @ h q[0]; pow(2) @ h q[1];
    gphase(0.3); h q[0]; swap q[0], q[1];
    ccx q[0], q[1], q[2]; ctrl @ swap q[0], q[1], q[2];
    inv @ cx q[0], q[1]; cx q[0], q[1]; cz q[0], q[1];
    crx(0.2) q[0], q[1]; crx(0.4) q[0], q[1];
    barrier q[0]; barrier q[0], q[1];
    c = measure q[0]; reset q[1];
  )");
  const std::map<std::string, size_t> expected{
      {"foo", 1},     {"ctrl(foo)", 1}, {"ctrl(inv(x))", 1},
      {"inv(h)", 1},  {"pow(h)", 1},    {"ctrl(2,inv(x))", 1},
      {"gphase", 1},  {"h", 1},         {"swap", 1},
      {"ccx", 1},     {"cswap", 1},     {"inv(cx)", 1},
      {"cx", 1},      {"cz", 1},        {"crx", 2},
      {"measure", 1}, {"reset", 1},
  };
  checkBoth(std::move(qc), [&](const auto& program, bool qco) {
    const auto info = program.inspect();
    expectCounts(info, 6, 8, expected);
    EXPECT_FALSE(info.depth);
    EXPECT_FALSE(info.hasControlFlow);
    EXPECT_EQ(program.operationCounts().at(qco ? "qco.barrier" : "qc.barrier"),
              2);
  });
}

TEST(ProgramInspection, CompositeAndUnusedTargetModifiersStayAtomic) {
  auto qc = mlir::QCProgram::fromMLIRString(R"(
    func.func @main() attributes {mqt.entry_point} {
      %a = qc.alloc : !qc.qubit
      %b = qc.alloc : !qc.qubit
      %c = qc.alloc : !qc.qubit
      %power = arith.constant 0.5 : f64
      %m = qc.measure %c : !qc.qubit -> i1
      qc.inv (%t = %a) {
        %angle = arith.uitofp %m : i1 to f64
        qc.rx(%angle) %t : !qc.qubit
        qc.x %t : !qc.qubit
        qc.yield
      } : !qc.qubit
      qc.pow(%power) (%t = %b) {
        qc.h %t : !qc.qubit
        qc.x %t : !qc.qubit
        qc.yield
      } : !qc.qubit
      qc.ctrl(%a) targets(%t = %b) {
        qc.h %t : !qc.qubit
        qc.x %t : !qc.qubit
        qc.yield
      } : {!qc.qubit}, {!qc.qubit}
      qc.ctrl(%a) targets(%x = %b, %unused = %c) {
        qc.x %x : !qc.qubit
        qc.yield
      } : {!qc.qubit}, {!qc.qubit, !qc.qubit}
      qc.dealloc %a : !qc.qubit
      qc.dealloc %b : !qc.qubit
      qc.dealloc %c : !qc.qubit
      return
    }
  )");
  checkBoth(std::move(qc), [](const auto& program, bool) {
    const auto info = program.inspect();
    expectCounts(info, 3, 1,
                 {{"ctrl", 2}, {"inv", 1}, {"pow", 1}, {"measure", 1}});
    // The inverse waits for the captured angle. The power can run in parallel.
    EXPECT_EQ(info.depth, 4);
  });
}

TEST(ProgramInspection, MeasurementWaitsForItsBitAcrossTensorOperations) {
  auto qco = mlir::QCOProgram::fromMLIRString(R"(
    func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
      %i = arith.constant 0 : index
      %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
      %q = qco.static 0 : !qco.qubit
      %r = qco.static 1 : !qco.qubit
      %x, %a = qco.measure %q : !qco.qubit
      cbit.write %a, %c : i1, !cbit.reg<1>
      %y, %b = qco.measure %r : !qco.qubit
      %packed = qtensor.from_elements %y : tensor<1x!qco.qubit>
      %rest, %z = qtensor.extract %packed[%i] : tensor<1x!qco.qubit>
      cbit.write %b, %c : i1, !cbit.reg<1>
      %h = qco.h %z : !qco.qubit
      %full = qtensor.insert %h into %rest[%i] : tensor<1x!qco.qubit>
      %u = qco.static 2 : !qco.qubit
      %cond = arith.constant true
      %reg, %w = qco.if %cond args(%t0 = %full, %q0 = %u) -> (tensor<1x!qco.qubit>, !qco.qubit) {
        %r0, %s0 = qtensor.extract %t0[%i] : tensor<1x!qco.qubit>
        %t1 = qtensor.insert %s0 into %r0[%i] : tensor<1x!qco.qubit>
        %w0 = qco.x %q0 : !qco.qubit
        qco.yield %t1, %w0 : tensor<1x!qco.qubit>, !qco.qubit
      } else args(%t0 = %full, %q0 = %u) {
        qco.yield %t0, %q0 : tensor<1x!qco.qubit>, !qco.qubit
      }
      %final, %s = qtensor.extract %reg[%i] : tensor<1x!qco.qubit>
      %t, %v = qco.if %a args(%p = %s, %q0 = %w) -> (!qco.qubit, !qco.qubit) {
        %z0 = qco.x %q0 : !qco.qubit
        qco.yield %p, %z0 : !qco.qubit, !qco.qubit
      } else args(%p = %s, %q0 = %w) {
        qco.yield %p, %q0 : !qco.qubit, !qco.qubit
      }
      %a0, %a1, %a2 = qco.rccx %t, %x, %v : !qco.qubit, !qco.qubit, !qco.qubit
      qco.sink %a0 : !qco.qubit
      qco.sink %a1 : !qco.qubit
      qco.sink %a2 : !qco.qubit
      qtensor.dealloc %final : tensor<1x!qco.qubit>
      return %c : !cbit.reg<1>
    }
  )");
  MQT_ASSERT_SUCCESS(qco);
  const auto info = qco->inspect();
  expectCounts(info, 5, 0, {{"measure", 2}, {"h", 1}, {"x", 2}, {"rccx", 1}});
  // Neither conditional uses the measured wire, so neither waits for %h.
  EXPECT_EQ(info.depth, 4);
  auto qc = std::move(*qco).intoQC();
  ASSERT_TRUE(mlir::succeeded(qc));
  EXPECT_EQ(qc->inspect().depth, 4);
}

TEST(ProgramInspection, InspectSortedDistinctStaticSites) {
  auto qc = mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    x $5; h $2; z $5;
  )");
  MQT_ASSERT_SUCCESS(qc);
  const std::vector<uint64_t> sites{2, 5};
  const auto info = qc->inspect();
  EXPECT_EQ(info.numQubits, 2);
  EXPECT_EQ(info.staticQubits, sites);
  EXPECT_EQ(info.depth, 2);
  EXPECT_FALSE(info.hasControlFlow);
}

TEST(ProgramInspection, UnknownAndEmptyWidthsDiffer) {
  auto empty = mlir::QCProgram::fromMLIRString(
      "module { func.func @main() attributes {mqt.entry_point} { return } }");
  auto context = mlir::createCompilerContext();
  auto library = mlir::parseSourceString<mlir::ModuleOp>(
      "module { func.func @helper(%q: !qc.qubit) { qc.h %q : !qc.qubit return "
      "} }",
      context.get());
  auto dynamic = mlir::QCProgram::fromMLIRString(R"(
    func.func @main(%n: index, %c: i1) attributes {mqt.entry_point} {
      %q = memref.alloc(%n) : memref<?x!qc.qubit>
      %i = arith.constant 0 : index
      %a = memref.load %q[%i] : memref<?x!qc.qubit>
      qc.h %a : !qc.qubit
      scf.if %c {
        %b = memref.load %q[%i] : memref<?x!qc.qubit>
        qc.x %b : !qc.qubit
      }
      qc.h %a : !qc.qubit
      memref.dealloc %q : memref<?x!qc.qubit>
      return
    }
  )");
  MQT_ASSERT_SUCCESS(empty);
  ASSERT_TRUE(library);
  const auto emptyInfo = empty->inspect();
  EXPECT_EQ(emptyInfo.numQubits, 0);
  EXPECT_EQ(emptyInfo.depth, 0);
  EXPECT_TRUE(emptyInfo.gateCounts.empty());
  const mlir::QuantumProgramInfo libraryInfo(*library);
  EXPECT_FALSE(libraryInfo.numQubits);
  EXPECT_FALSE(libraryInfo.depth);
  EXPECT_EQ(libraryInfo.numGates, 0);
  EXPECT_TRUE(libraryInfo.gateCounts.empty());
  checkBoth(std::move(dynamic), [](const auto& program, bool) {
    const auto info = program.inspect();
    EXPECT_FALSE(info.numQubits);
    EXPECT_EQ(info.depth, 3);
  });
}

TEST(ProgramInspection, DepthThroughStoredReferences) {
  const auto check = [](const char* body,
                        std::optional<size_t> expected = std::nullopt) {
    SCOPED_TRACE(body);
    auto qc = mlir::QCProgram::fromMLIRString(std::string(R"(
      func.func @main(%index: index) attributes {mqt.entry_point} {
        %i = arith.constant 0 : index
        %q = qc.alloc : !qc.qubit
        %reg = memref.alloc() : memref<2x!qc.qubit>
        %refs = memref.alloca() : memref<1x!qc.qubit>
        %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
        %m = qc.measure %q : !qc.qubit -> i1
    )") + body + R"(
        qc.dealloc %q : !qc.qubit
        memref.dealloc %reg : memref<2x!qc.qubit>
        return
      })");
    MQT_ASSERT_SUCCESS(qc);
    const auto info = qc->inspect();
    EXPECT_EQ(info.depth, expected);
    if (expected) {
      EXPECT_EQ(info.numQubits, 3);
    }
  };
  check("", 1); // The shared setup alone has known depth.
  check(R"(memref.store %q, %refs[%i] : memref<1x!qc.qubit>
           qc.h %q : !qc.qubit
           %cast = memref.cast %refs : memref<1x!qc.qubit> to memref<?x!qc.qubit>
           %alias = memref.load %cast[%i] : memref<?x!qc.qubit>
           qc.x %alias : !qc.qubit
           memref.store %alias, %refs[%i] : memref<1x!qc.qubit>)",
        3);
  check(R"(%r = memref.load %reg[%index] : memref<2x!qc.qubit>
           qc.h %r : !qc.qubit)");
  check("memref.store %q, %refs[%index] : memref<1x!qc.qubit>");
  check(R"(memref.store %q, %refs[%i] : memref<1x!qc.qubit>
           %r = qc.alloc : !qc.qubit
           memref.store %r, %refs[%i] : memref<1x!qc.qubit>)");
  check("memref.store %q, %reg[%i] : memref<2x!qc.qubit>");
  check(R"(%b = memref.alloca() : memref<1x!qc.qubit>
           memref.store %q, %refs[%i] : memref<1x!qc.qubit>
           memref.copy %refs, %b : memref<1x!qc.qubit> to memref<1x!qc.qubit>
           %r = memref.load %b[%i] : memref<1x!qc.qubit>
           qc.x %r : !qc.qubit)");
  check(R"(%t = arith.constant true
           %alias = arith.select %t, %c, %c : !cbit.reg<2>
           cbit.store %m, %alias[%i] : !cbit.reg<2>)");
  check(R"(%bits = memref.alloca() : memref<i1>
           memref.store %m, %bits[] : memref<i1>)");
  check("cbit.store %m, %c[%index] : !cbit.reg<2>");
  check(R"(scf.if %m {
             %r = memref.load %reg[%index] : memref<2x!qc.qubit>
             qc.h %r : !qc.qubit
           })");
  check(R"(%bits = memref.alloca() : memref<i1>
           scf.if %m { %b = memref.load %bits[] : memref<i1> })");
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
    func.func @main(%q: !qc.qubit) attributes {mqt.entry_point} {
      qc.h %q : !qc.qubit
      return
    }
  )");
  MQT_ASSERT_SUCCESS(input);
  const auto inputInfo = input->inspect();
  EXPECT_FALSE(inputInfo.numQubits);
  EXPECT_FALSE(inputInfo.depth);
  auto branches = mlir::QCProgram::fromMLIRString(R"(
    func.func @main() attributes {mqt.entry_point} {
      cf.br ^next
    ^next:
      return
    }
  )");
  MQT_ASSERT_SUCCESS(branches);
  const auto branchInfo = branches->inspect();
  EXPECT_TRUE(branchInfo.hasControlFlow);
  EXPECT_FALSE(branchInfo.depth);
  EXPECT_EQ(branchInfo.controlFlowCounts,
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
  expectCounts(info, 0, 0, {});
  EXPECT_TRUE(info.controlFlowCounts.empty());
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
  auto qc = mlir::QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[3] q;
    bit condition = measure q[0];
    int selector = 1;
    if (condition) {
      for int i in [0:2] { x q[i]; }
    } else {
      cx q[0], q[1];
    }
    while (condition) { ctrl @ x q[0], q[1]; }
    switch (selector) {
      case 1 { swap q[0], q[1]; }
      default { z q[2]; }
    }
  )");
  checkBoth(std::move(qc), [](const auto& program, bool qco) {
    const auto info = program.inspect();
    const std::string dialect = qco ? "qco" : "scf";
    expectCounts(info, 3, 3,
                 {{"cx", 2}, {"measure", 1}, {"swap", 1}, {"x", 1}, {"z", 1}});
    EXPECT_EQ(info.numQubits, 3);
    EXPECT_TRUE(info.hasControlFlow);
    EXPECT_FALSE(info.depth);
    EXPECT_EQ(info.controlFlowCounts,
              (std::map<std::string, size_t>{{dialect + ".if", 1},
                                             {"scf.for", 1},
                                             {"scf.while", 1},
                                             {dialect + ".index_switch", 1}}));
  });
}

TEST(ProgramInspection, CircuitLayers) {
  checkCircuit("h q[0]; x q[1]; h q[0]; cx q[0], q[1]; cx q[2], q[3]; "
               "ccx q[1], q[2], q[3];",
               4);
  checkCircuit("barrier q; gphase(0.3);", 0);
  checkCircuit("h q[0]; delay[1dt] q[0]; barrier q[0], q[1]; reset q[1]; "
               "id q[2]; x q[2];",
               3);
  checkCircuit("bit[2] c; bit[2] dst; h q[0]; c[0] = measure q[0]; "
               "c[1] = measure q[1]; dst = c; dst[1] = measure q[2];",
               3);
  checkCircuit("bit c = measure q[0]; bool saved = c; h q[1]; h q[1]; "
               "c = measure q[1]; rx(float(saved)) q[2];",
               3);
  checkCircuit("bit c; array[float, 1] a; c = measure q[0]; a[0] = float(c); "
               "rx(a[0]) q[1];",
               std::nullopt);
}

TEST(ProgramInspection, ConditionalLayers) {
  // Both arms share one layer, even with serial gates and a nested condition.
  checkCircuit("bit c = measure q[0]; if (c) { h q[1]; x q[1]; } "
               "else { if (c) x q[2]; } h q[2];",
               3);
  const std::string bits = "bit[3] c; h q[0]; c[0] = measure q[0]; ";
  checkCircuit(bits + "if (c[0]) c[1] = measure q[1]; if (c[1]) x q[2];", 4);
  checkCircuit(bits + "if (c[2]) c[1] = c[0]; if (c[0]) x q[2];", 4,
               /*canonicalize=*/true);
  checkCircuit("bit c = measure q[0]; bit[2] src; bit[2] dst; "
               "if (c) dst = src; if (dst[1]) x q[1];",
               3);
  // Short-circuit evaluation only computes a value.
  checkCircuit(bits + "if (c[0] && c[1]) x q[2]; if (c[1]) x q[3];", 4);
  checkCircuit("bit c = measure q[0]; bool saved = c; h q[1]; h q[1]; "
               "c = measure q[1]; if (saved) x q[2];",
               3, /*canonicalize=*/true);
  checkCircuit("bit c = measure q[0]; bool saved = c; if (saved) x q[1]; "
               "c = measure q[2]; bit dst = saved;",
               3, /*canonicalize=*/true);
  checkCircuit(bits + "float a = float(c[0]); if (c[1]) rx(a) q[1];", 3);
  checkCircuit("gate foo a { h a; } bit c; if (c) inv @ foo q[0];",
               std::nullopt);
}

TEST(ProgramInspection, ForwardedMeasurements) {
  const std::string measured =
      "bit[3] c; h q[0]; c[0] = measure q[0]; c[1] = measure q[1]; ";
  const auto copy = measured + "bool saved = c[1]; c[0] = saved; ";
  const auto check = [](const std::string& body, size_t depth) {
    checkCircuit(body, depth, /*canonicalize=*/true);
  };
  // Only a fresh read waits for the copy. Canonicalization can erase that read.
  checkCircuit(copy + "rx(float(c[1])) q[2];", 3);
  check(copy + "rx(float(saved)) q[2];", 2);
  check(measured + "c[0] = c[1]; c[1] = measure q[2];", 3);
  check(measured + "h q[3]; c[0] = c[1]; c[1] = measure q[2];", 3);
  // The second copy waits for the first copy's destination.
  check(measured + "c[0] = c[1]; c[2] = c[1]; c[2] = measure q[2];", 3);
  check("bit src; bit dst; src = measure q[0]; h q[1]; dst = measure q[1]; "
        "dst = src; src = measure q[2];",
        3);
  // Overlapping reads share the delay of the first copy.
  check("bit[3] src; bit[2] dst; src[0] = measure q[1]; dst[0] = measure q[1]; "
        "dst[0] = src[1]; dst[1] = src[1]; src[2] = dst[0]; "
        "dst[1] = measure q[0];",
        3);
  // A saved measurement cannot reserve a later destination.
  check("bit c; bit dst; c = measure q[0]; bool saved = c; "
        "dst = measure q[1]; rx(float(dst)) q[2]; dst = saved;",
        2);
}

TEST(ProgramInspection, UnknownDepthForCalls) {
  auto qc = mlir::QCProgram::fromMLIRString(R"(
    func.func private @helper() { return }
    func.func @main() attributes {mqt.entry_point} {
      func.call @helper() : () -> ()
      return
    }
  )");
  checkBoth(std::move(qc), [](const auto& program, bool) {
    EXPECT_FALSE(program.inspect().depth);
  });
  checkCircuit("gate foo a { h a; } inv @ foo q[0];", std::nullopt);
}

} // namespace
