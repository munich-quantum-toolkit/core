/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "QCOProgramBuilder.h"
#include "Support/IRVerification.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLExtras.h"

#include <cstddef>
#include <tuple>

namespace {

using namespace mlir;
using namespace mlir::qco;

class QCOQubitReuseTest : public testing::Test {

protected:
  MLIRContext context;
  QCOProgramBuilder programBuilder;
  QCOProgramBuilder referenceBuilder;
  OwningOpRef<ModuleOp> module;
  OwningOpRef<ModuleOp> reference;

  QCOQubitReuseTest() : programBuilder(&context), referenceBuilder(&context) {}

  void SetUp() override {
    DialectRegistry registry;
    registry.insert<QCODialect, arith::ArithDialect, cf::ControlFlowDialect,
                    func::FuncDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  static LogicalResult runQubitReusePass(ModuleOp module,
                                         bool liftMeasurements = false) {
    PassManager pm(module.getContext());
    if (liftMeasurements) {
      pm.addPass(createMeasurementLifting());
      pm.addPass(createReplaceClassicalControls());
    }
    pm.addPass(createRemoveDeadGates());
    pm.addPass(createReuseQubits());
    pm.addPass(createCanonicalizerPass());
    return pm.run(module);
  }

  /// Removes dead gates, canonicalizes the module, and runs the passes.
  static LogicalResult runCanonicalizerPass(ModuleOp module) {
    PassManager pm(module.getContext());
    pm.addPass(createRemoveDeadGates());
    pm.addPass(createCanonicalizerPass());
    return pm.run(module);
  }
};

} // namespace

// ==========================================================================
// Test qubit reuse only.
// ==========================================================================

TEST_F(QCOQubitReuseTest, tracksRepeatedRegisterAccesses) {
  context.loadDialect<qtensor::QTensorDialect>();
  module = parseSourceString<ModuleOp>(R"mlir(
    !q = !qco.qubit
    func.func @main() -> (i1, i1) attributes {mqt.entry_point} {
      %n = arith.constant 2 : index
      %i = arith.constant 0 : index
      %j = arith.constant 1 : index
      %r = qtensor.alloc(%n) : tensor<2x!q>
      %r0, %a = qtensor.extract %r[%i] : tensor<2x!q>
      %x = qco.x %a : !q
      %r1 = qtensor.insert %x into %r0[%i] : tensor<2x!q>
      %r2, %b = qtensor.extract %r1[%j] : tensor<2x!q>
      %h = qco.h %b : !q
      %r3, %c = qtensor.extract %r2[%i] : tensor<2x!q>
      %out, %first = qco.measure %c : !q
      qco.sink %out : !q
      %back = qco.h %h : !q
      %end, %second = qco.measure %back : !q
      %r4 = qtensor.insert %end into %r3[%j] : tensor<2x!q>
      qtensor.dealloc %r4 : tensor<2x!q>
      return %first, %second : i1, i1
    }
  )mlir",
                                       &context);
  ASSERT_TRUE(module);
  PassManager pm(&context);
  pm.addPass(createReuseQubits());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  ASSERT_TRUE(succeeded(verifyLinearity(*module)));
  auto main = module->lookupSymbol<func::FuncOp>("main");
  EXPECT_EQ(llvm::range_size(main.getOps<AllocOp>()), 1U);
  EXPECT_EQ(llvm::range_size(main.getOps<ResetOp>()), 1U);
  auto samples = sample(main, 16, 42);
  ASSERT_TRUE(succeeded(samples));
  EXPECT_EQ((*samples)["01"], 16U);
}

TEST_F(QCOQubitReuseTest, ReusesRegistersInOrderOfFirstUse) {
  context.loadDialect<mlir::mqt::MQTDialect, qtensor::QTensorDialect>();
  module = parseSourceString<ModuleOp>(R"mlir(
    !q = !qco.qubit
    !reg = tensor<2x!q>
    func.func @main() -> (i1, i1, i1) attributes {mqt.entry_point} {
      %n = arith.constant 2 : index
      %zero = arith.constant 0 : index
      %i = arith.constant 1 : index
      %b = qtensor.alloc(%n) {mqt.register_views = [
          #mqt.register_view<"pair", [1] at [0] of 2>]} : !reg
      %a = qtensor.alloc(%n) {mqt.register_views = [
          #mqt.register_view<"pair", [1] at [1] of 2>]} : !reg
      %bt, %bu = qtensor.extract %b[%zero] : !reg
      %at, %au = qtensor.extract %a[%zero] : !reg
      %bs, %b0 = qtensor.extract %bt[%i] : !reg
      %as, %a0 = qtensor.extract %at[%i] : !reg
      %q = qco.alloc : !q
      %one = qco.x %q : !q
      %out, %initial = qco.measure %one : !q
      qco.sink %out : !q
      %x = qco.x %a0 : !q
      %saved = qtensor.insert %x into %as[%i] : !reg
      %rest, %again = qtensor.extract %saved[%i] : !reg
      %a1, %first = qco.measure %again : !q
      %b1, %second = qco.measure %b0 : !q
      %ar = qtensor.insert %a1 into %rest[%i] : !reg
      %br = qtensor.insert %b1 into %bs[%i] : !reg
      %af = qtensor.insert %au into %ar[%zero] : !reg
      %bf = qtensor.insert %bu into %br[%zero] : !reg
      qtensor.dealloc %af : !reg
      qtensor.dealloc %bf : !reg
      return %initial, %first, %second : i1, i1, i1
    }
  )mlir",
                                       &context);
  ASSERT_TRUE(module);
  PassManager pm(&context);
  pm.addPass(createReuseQubits());
  // A second run must keep the compacted register.
  pm.addPass(createReuseQubits());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  ASSERT_TRUE(succeeded(verifyLinearity(*module)));
  auto main = module->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(llvm::hasSingleElement(main.getOps<qtensor::AllocOp>()));
  auto retained = *main.getOps<qtensor::AllocOp>().begin();
  // The verifier requires the surviving view to point at slot zero.
  EXPECT_EQ(retained.getType().getDimSize(0), 1);
  EXPECT_TRUE(retained->hasAttr("mqt.register_views"));
  EXPECT_TRUE(succeeded(verify(*module)));
  EXPECT_TRUE(main.getOps<AllocOp>().empty());
  auto samples = sample(main, 16, 42);
  ASSERT_TRUE(succeeded(samples));
  EXPECT_EQ((*samples)["011"], 16U);
}

TEST_F(QCOQubitReuseTest, KeepsRegistersWithUnprovenSlotLifetimes) {
  context.loadDialect<qtensor::QTensorDialect>();
  module = parseSourceString<ModuleOp>(R"mlir(
    !q = !qco.qubit
    !reg = tensor<2x!q>
    module {
      func.func @dynamic(%index: index) -> i1 {
        %n = arith.constant 2 : index
        %a = qtensor.alloc(%n) : !reg
        %rest, %q = qtensor.extract %a[%index] : !reg
        %out, %bit = qco.measure %q : !q
        %back = qtensor.insert %out into %rest[%index] : !reg
        qtensor.dealloc %back : !reg
        return %bit : i1
      }
      func.func @swapped() {
        %n = arith.constant 2 : index
        %i = arith.constant 0 : index
        %j = arith.constant 1 : index
        %a = qtensor.alloc(%n) : !reg
        %r, %borrow = qtensor.extract %a[%i] : !reg
        %back = qtensor.insert %borrow into %r[%i] : !reg
        %s, %a0 = qtensor.extract %back[%i] : !reg
        %t, %a1 = qtensor.extract %s[%j] : !reg
        %u = qtensor.insert %a0 into %t[%j] : !reg
        %v = qtensor.insert %a1 into %u[%i] : !reg
        qtensor.dealloc %v : !reg
        return
      }
      func.func @incomplete() -> (i1, i1) {
        %n = arith.constant 2 : index
        %idle = qtensor.alloc(%n) : !reg
        qtensor.dealloc %idle : !reg
        %i = arith.constant 0 : index
        %j = arith.constant 1 : index
        %a = qtensor.alloc(%n) : !reg
        %s, %a0 = qtensor.extract %a[%i] : !reg
        %t, %a1 = qtensor.extract %s[%j] : !reg
        %q, %first = qco.measure %a0 : !q
        %r, %second = qco.measure %a1 : !q
        %back = qtensor.insert %q into %t[%i] : !reg
        qtensor.dealloc %back : !reg
        qco.sink %r : !q
        return %first, %second : i1, i1
      }
    }
  )mlir",
                                       &context);
  ASSERT_TRUE(module);
  PassManager pm(&context);
  pm.addPass(createReuseQubits());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  for (auto func : module->getOps<func::FuncOp>()) {
    EXPECT_EQ(failed(verifyLinearity(func)), func.getSymName() == "swapped");
    EXPECT_FALSE(func.getOps<qtensor::AllocOp>().empty());
    EXPECT_TRUE(func.getOps<AllocOp>().empty());
    EXPECT_TRUE(func.getOps<ResetOp>().empty());
  }
}

TEST_F(QCOQubitReuseTest, KeepsRegisterCarriedThroughConditionalGate) {
  module = parseSourceString<ModuleOp>(R"mlir(
    !q = !qco.qubit
    !reg = tensor<2x!q>
    module {
      func.func @main(%cond: i1) attributes {mqt.entry_point} {
        %n = arith.constant 2 : index
        %reg = qtensor.alloc(%n) : !reg
        %q = qco.alloc : !q
        %r, %out = qco.if %cond args(%t = %reg, %a = %q) -> (!reg, !q) {
          %x = qco.x %a : !q
          qco.yield %t, %x : !reg, !q
        } else args(%t = %reg, %a = %q) {
          qco.yield %t, %a : !reg, !q
        }
        qtensor.dealloc %r : !reg
        qco.sink %out : !q
        return
      }
    }
  )mlir",
                                       &context);
  ASSERT_TRUE(module);
  PassManager pm(&context);
  pm.addPass(createReuseQubits());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  ASSERT_TRUE(succeeded(verifyLinearity(*module)));
  auto main = module->lookupSymbol<func::FuncOp>("main");
  EXPECT_EQ(llvm::range_size(main.getOps<qtensor::AllocOp>()), 1U);
}

TEST_F(QCOQubitReuseTest, preservesControlledPhaseAndReusesDiscardedQubit) {
  module = parseSourceString<ModuleOp>(R"mlir(
    !q = !qco.qubit
    func.func @main() -> (i1, i1) attributes {mqt.entry_point} {
      %a = qco.alloc : !q
      %b = qco.alloc : !q
      %c = qco.alloc : !q
      %h = qco.h %a : !q
      %angle = arith.constant 6.283185307179586 : f64
      %u, %v = qco.ctrl(%h) targets(%t = %b) {
        %r = qco.rz(%angle) %t : !q
        qco.yield %r : !q
      } : ({!q}, {!q})
      %p, %s = qco.ctrl(%u) targets(%t = %v) {
        %r = qco.x %t : !q
        qco.yield %r : !q
      } : ({!q}, {!q})
      qco.sink %s : !q
      %q, %w = qco.ctrl(%p) targets(%t = %c) {
        %r = qco.x %t : !q
        qco.yield %r : !q
      } : ({!q}, {!q})
      %end, %first = qco.measure %q : !q
      qco.sink %end : !q
      %out, %second = qco.measure %w : !q
      qco.sink %out : !q
      return %first, %second : i1, i1
    }
  )mlir",
                                       &context);
  ASSERT_TRUE(module);
  PassManager pm(&context);
  pm.addPass(createReuseQubits());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  ASSERT_TRUE(succeeded(verifyLinearity(*module)));
  auto main = module->lookupSymbol<func::FuncOp>("main");
  EXPECT_EQ(llvm::range_size(main.getOps<AllocOp>()), 2U);
  EXPECT_EQ(llvm::range_size(main.getOps<CtrlOp>()), 3U);
  auto samples = sample(main, 64, 42);
  ASSERT_TRUE(succeeded(samples));
  EXPECT_GT((*samples)["11"], 0U);
  EXPECT_GT((*samples)["00"], 0U);
  EXPECT_EQ((*samples)["11"] + (*samples)["00"], 64U);
}

// A simple case where qubit reuse can be applied directly to go from 2
// to 1 qubit.
TEST_F(QCOQubitReuseTest, simpleReuse) {
  auto q0 = programBuilder.allocQubit();
  auto q1 = programBuilder.allocQubit();

  Value c0;
  Value c1;

  q0 = programBuilder.h(q0);
  q1 = programBuilder.h(q1);

  std::tie(q0, c0) = programBuilder.measure(q0);
  std::tie(q1, c1) = programBuilder.measure(q1);

  programBuilder.sink(q0);
  programBuilder.sink(q1);
  module = programBuilder.finalize({c0, c1});

  auto r0 = referenceBuilder.allocQubit();

  Value cr0;
  Value cr1;

  r0 = referenceBuilder.h(r0);
  std::tie(r0, cr0) = referenceBuilder.measure(r0);
  r0 = referenceBuilder.reset(r0);
  r0 = referenceBuilder.h(r0);
  std::tie(r0, cr1) = referenceBuilder.measure(r0);
  referenceBuilder.sink(r0);

  reference = referenceBuilder.finalize({cr0, cr1});

  ASSERT_TRUE(runQubitReusePass(module.get()).succeeded());
  ASSERT_TRUE(runCanonicalizerPass(reference.get()).succeeded());

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(module.get(), reference.get()));
}

// A simple case where qubit reuse cannot be applied.
TEST_F(QCOQubitReuseTest, noReuse) {
  auto q0 = programBuilder.allocQubit();
  auto q1 = programBuilder.allocQubit();

  Value c0;
  Value c1;

  q0 = programBuilder.h(q0);
  std::tie(q0, q1) = programBuilder.cx(q0, q1);

  std::tie(q0, c0) = programBuilder.measure(q0);
  std::tie(q1, c1) = programBuilder.measure(q1);

  programBuilder.sink(q0);
  programBuilder.sink(q1);
  module = programBuilder.finalize({c0, c1});

  auto r0 = referenceBuilder.allocQubit();
  auto r1 = referenceBuilder.allocQubit();

  Value cr0;
  Value cr1;

  r0 = referenceBuilder.h(r0);
  std::tie(r0, r1) = referenceBuilder.cx(r0, r1);

  std::tie(r0, cr0) = referenceBuilder.measure(r0);
  std::tie(r1, cr1) = referenceBuilder.measure(r1);

  referenceBuilder.sink(r0);
  referenceBuilder.sink(r1);

  reference = referenceBuilder.finalize({cr0, cr1});

  ASSERT_TRUE(runQubitReusePass(module.get()).succeeded());
  ASSERT_TRUE(runCanonicalizerPass(reference.get()).succeeded());

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(module.get(), reference.get()));
}

// Qubit reuse must not reorder effectful users of independent qubits.
TEST_F(QCOQubitReuseTest, preserveEffectfulUserOrder) {
  module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func private @record0(i1)
      func.func private @record1(i1)
      func.func @main() attributes {mqt.entry_point} {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qco.alloc : !qco.qubit
        %q1_h = qco.h %q1 : !qco.qubit
        %q1_m, %c1 = qco.measure %q1_h : !qco.qubit
        func.call @record1(%c1) : (i1) -> ()
        %q0_h = qco.h %q0 : !qco.qubit
        %q0_m, %c0 = qco.measure %q0_h : !qco.qubit
        func.call @record0(%c0) : (i1) -> ()
        qco.sink %q0_m : !qco.qubit
        qco.sink %q1_m : !qco.qubit
        return
      }
    }
  )mlir",
                                       &context);
  ASSERT_TRUE(module);

  ASSERT_TRUE(runQubitReusePass(module.get()).succeeded());

  auto main = module->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(main);
  SmallVector<StringRef> callees;
  main.walk([&callees](func::CallOp call) {
    callees.emplace_back(call.getCallee());
  });

  ASSERT_EQ(callees.size(), 2);
  EXPECT_EQ(callees[0], "record1");
  EXPECT_EQ(callees[1], "record0");
}

// The branch on the first qubit reads %b, so the first qubit can take the place
// of the second one, but not the other way around.
TEST_F(QCOQubitReuseTest, FollowsUsersNestedInBranches) {
  module = parseSourceString<ModuleOp>(R"mlir(
    func.func @main() -> (i1, i1) attributes {mqt.entry_point} {
      %x = arith.constant 0.3 : f64
      %y = arith.constant 0.7 : f64
      %q0 = qco.alloc : !qco.qubit
      %q1 = qco.h %q0 : !qco.qubit
      %q2, %a = qco.measure %q1 : !qco.qubit
      %r0 = qco.alloc : !qco.qubit
      %r1 = qco.h %r0 : !qco.qubit
      %r2, %b = qco.measure %r1 : !qco.qubit
      qco.sink %r2 : !qco.qubit
      %q3 = qco.if %a args(%t = %q2) -> (!qco.qubit) {
        %angle = arith.select %b, %x, %y : f64
        %u = qco.rx(%angle) %t : !qco.qubit
        qco.yield %u : !qco.qubit
      } else args(%t = %q2) {
        qco.yield %t : !qco.qubit
      }
      %q4, %c = qco.measure %q3 : !qco.qubit
      qco.sink %q4 : !qco.qubit
      return %b, %c : i1, i1
    }
  )mlir",
                                       &context);
  ASSERT_TRUE(module);

  ASSERT_TRUE(runQubitReusePass(module.get()).succeeded());

  auto main = module->lookupSymbol<func::FuncOp>("main");
  EXPECT_EQ(llvm::range_size(main.getOps<AllocOp>()), 1U);
}

TEST_F(QCOQubitReuseTest, PreservesHelpersInsideNestedSymbolTables) {
  module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @outer() {
        builtin.module {
          func.func private @helper(%q: !qco.qubit) -> !qco.qubit
              attributes {mqt.unitary} {
            %unused = arith.constant 0.25 : f64
            %out = qco.x %q : !qco.qubit
            return %out : !qco.qubit
          }
          func.func @inner() {
            %q = qco.alloc : !qco.qubit
            qco.sink %q : !qco.qubit
            return
          }
        }
        return
      }
    }
  )mlir",
                                       &context);
  ASSERT_TRUE(module);
  ASSERT_TRUE(succeeded(verify(*module)));
  PassManager pm(&context);
  pm.addPass(createReuseQubits());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  ASSERT_TRUE(succeeded(verify(*module)));
  size_t constants = 0;
  module->walk([&](arith::ConstantOp) { ++constants; });
  // Even unused classical operations in summarized helpers stay unchanged.
  EXPECT_EQ(constants, 1);
}

TEST_F(QCOQubitReuseTest, ReuseAcrossTransitivePhaseFreeUnitaryCalls) {
  for (const bool hasPhase : {false, true}) {
    SCOPED_TRACE(hasPhase);
    module = parseSourceString<ModuleOp>(R"mlir(
      module {
        func.func private @record0(i1)
        func.func private @record1(i1)
        func.func private @flip(%q: !qco.qubit) -> !qco.qubit
            attributes {mqt.unitary, no_inline} {
          %out = qco.x %q : !qco.qubit
          return %out : !qco.qubit
        }
        func.func private @left(%q: !qco.qubit) -> !qco.qubit
            attributes {mqt.unitary, no_inline} {
          %out = qco.inv (%arg = %q) {
            %called = qco.call @flip(%arg) : (!qco.qubit) -> !qco.qubit
            qco.yield %called : !qco.qubit
          } : {!qco.qubit} -> {!qco.qubit}
          return %out : !qco.qubit
        }
        func.func private @diamond(%q: !qco.qubit) -> !qco.qubit
            attributes {mqt.unitary, no_inline} {
          %left = qco.call @left(%q) : (!qco.qubit) -> !qco.qubit
          %out = qco.call @flip(%left) : (!qco.qubit) -> !qco.qubit
          return %out : !qco.qubit
        }
        func.func @main() attributes {mqt.entry_point} {
          %q0 = qco.alloc : !qco.qubit
          %h = qco.h %q0 : !qco.qubit
          %q1 = qco.alloc : !qco.qubit
          %x = qco.call @diamond(%q1) : (!qco.qubit) -> !qco.qubit
          %m0, %b0 = qco.measure %h : !qco.qubit
          func.call @record0(%b0) : (i1) -> ()
          qco.sink %m0 : !qco.qubit
          %m1, %b1 = qco.measure %x : !qco.qubit
          func.call @record1(%b1) : (i1) -> ()
          qco.sink %m1 : !qco.qubit
          return
        }
      }
    )mlir",
                                         &context);
    ASSERT_TRUE(module);
    if (hasPhase) {
      auto flip = module->lookupSymbol<func::FuncOp>("flip");
      OpBuilder builder(flip.getBody().front().getTerminator());
      GPhaseOp::create(builder, flip.getLoc(), 0.25);
    }
    ASSERT_TRUE(succeeded(verify(*module)));
    PassManager pm(&context);
    pm.addPass(createReuseQubits());
    ASSERT_TRUE(succeeded(pm.run(*module)));
    ASSERT_TRUE(succeeded(verify(*module)));
    auto main = module->lookupSymbol<func::FuncOp>("main");
    EXPECT_EQ(llvm::range_size(main.getOps<AllocOp>()), hasPhase ? 2 : 1);
    EXPECT_EQ(llvm::range_size(main.getOps<ResetOp>()), hasPhase ? 0 : 1);
    EXPECT_EQ(llvm::range_size(main.getOps<CallOp>()), 1);
    if (hasPhase) {
      auto flip = module->lookupSymbol<func::FuncOp>("flip");
      auto phases = flip.getOps<GPhaseOp>();
      ASSERT_EQ(llvm::range_size(phases), 1);
      (*phases.begin()).erase();
      ASSERT_TRUE(succeeded(pm.run(*module)));
      ASSERT_TRUE(succeeded(verify(*module)));
      EXPECT_EQ(llvm::range_size(main.getOps<AllocOp>()), 1);
      EXPECT_EQ(llvm::range_size(main.getOps<ResetOp>()), 1);
    }
  }
}

// Qubit reuse must skip allocations with users in another block.
TEST_F(QCOQubitReuseTest, skipReuseAcrossBlocks) {
  module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @main() -> (i1, i1) attributes {mqt.entry_point} {
        %q0 = qco.alloc : !qco.qubit
        %q1 = qco.alloc : !qco.qubit
        %q0_m, %c0 = qco.measure %q0 : !qco.qubit
        qco.sink %q0_m : !qco.qubit
        cf.br ^next
      ^next:
        %q1_h = qco.h %q1 : !qco.qubit
        %q1_m, %c1 = qco.measure %q1_h : !qco.qubit
        qco.sink %q1_m : !qco.qubit
        return %c0, %c1 : i1, i1
      }
    }
  )mlir",
                                       &context);
  ASSERT_TRUE(module);

  PassManager pm(&context);
  pm.addPass(createReuseQubits());
  ASSERT_TRUE(pm.run(module.get()).succeeded());

  auto main = module->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(main);
  size_t allocCount = 0;
  size_t resetCount = 0;
  main.walk([&](AllocOp) { ++allocCount; });
  main.walk([&](ResetOp) { ++resetCount; });
  EXPECT_EQ(allocCount, 2);
  EXPECT_EQ(resetCount, 0);
}

TEST_F(QCOQubitReuseTest, reuseOneOfThreeQubits) {
  auto q0 = programBuilder.allocQubit();
  auto q1 = programBuilder.allocQubit();
  auto q2 = programBuilder.allocQubit();

  Value c0;
  Value c1;
  Value c2;

  q0 = programBuilder.h(q0);
  std::tie(q0, q1) = programBuilder.cx(q0, q1);
  q2 = programBuilder.h(q2);

  std::tie(q0, c0) = programBuilder.measure(q0);
  std::tie(q1, c1) = programBuilder.measure(q1);
  std::tie(q2, c2) = programBuilder.measure(q2);

  programBuilder.sink(q0);
  programBuilder.sink(q1);
  programBuilder.sink(q2);
  module = programBuilder.finalize({c0, c1, c2});

  auto r0 = referenceBuilder.allocQubit();
  auto r1 = referenceBuilder.allocQubit();

  Value cr0;
  Value cr1;
  Value cr2;

  r0 = referenceBuilder.h(r0);
  std::tie(r0, r1) = referenceBuilder.cx(r0, r1);

  std::tie(r0, cr0) = referenceBuilder.measure(r0);
  std::tie(r1, cr1) = referenceBuilder.measure(r1);

  r1 = referenceBuilder.reset(r1);
  r1 = referenceBuilder.h(r1);

  std::tie(r1, cr2) = referenceBuilder.measure(r1);

  referenceBuilder.sink(r0);
  referenceBuilder.sink(r1);

  reference = referenceBuilder.finalize({cr0, cr1, cr2});

  ASSERT_TRUE(runQubitReusePass(module.get()).succeeded());
  ASSERT_TRUE(runCanonicalizerPass(reference.get()).succeeded());

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(module.get(), reference.get()));
}

TEST_F(QCOQubitReuseTest, reuseAllThreeQubits) {
  auto q0 = programBuilder.allocQubit();
  auto q1 = programBuilder.allocQubit();
  auto q2 = programBuilder.allocQubit();

  Value c0;
  Value c1;
  Value c2;

  q0 = programBuilder.h(q0);
  q1 = programBuilder.h(q1);
  q2 = programBuilder.h(q2);

  std::tie(q0, c0) = programBuilder.measure(q0);
  std::tie(q1, c1) = programBuilder.measure(q1);
  std::tie(q2, c2) = programBuilder.measure(q2);

  programBuilder.sink(q0);
  programBuilder.sink(q1);
  programBuilder.sink(q2);
  module = programBuilder.finalize({c0, c1, c2});

  auto r0 = referenceBuilder.allocQubit();

  Value cr0;
  Value cr1;
  Value cr2;

  r0 = referenceBuilder.h(r0);
  std::tie(r0, cr0) = referenceBuilder.measure(r0);
  r0 = referenceBuilder.reset(r0);
  r0 = referenceBuilder.h(r0);
  std::tie(r0, cr1) = referenceBuilder.measure(r0);
  r0 = referenceBuilder.reset(r0);
  r0 = referenceBuilder.h(r0);
  std::tie(r0, cr2) = referenceBuilder.measure(r0);
  referenceBuilder.sink(r0);

  reference = referenceBuilder.finalize({cr0, cr1, cr2});

  ASSERT_TRUE(runQubitReusePass(module.get()).succeeded());
  ASSERT_TRUE(runCanonicalizerPass(reference.get()).succeeded());

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(module.get(), reference.get()));
}

// Test that qubit reuse can be applied even if the qubits are indirectly
// connected.
TEST_F(QCOQubitReuseTest, reuseIfPathExists) {
  auto q0 = programBuilder.allocQubit();
  auto q1 = programBuilder.allocQubit();
  auto q2 = programBuilder.allocQubit();

  Value c0;
  Value c1;
  Value c2;

  q0 = programBuilder.h(q0);
  std::tie(q0, q1) = programBuilder.cx(q0, q1);
  std::tie(q0, q2) = programBuilder.cx(q0, q2);

  std::tie(q0, c0) = programBuilder.measure(q0);
  std::tie(q1, c1) = programBuilder.measure(q1);
  std::tie(q2, c2) = programBuilder.measure(q2);

  programBuilder.sink(q0);
  programBuilder.sink(q1);
  programBuilder.sink(q2);
  module = programBuilder.finalize({c0, c1, c2});

  auto r0 = referenceBuilder.allocQubit();
  auto r1 = referenceBuilder.allocQubit();

  Value cr0;
  Value cr1;
  Value cr2;

  r0 = referenceBuilder.h(r0);
  std::tie(r0, r1) = referenceBuilder.cx(r0, r1);
  std::tie(r1, cr1) = referenceBuilder.measure(r1);
  r1 = referenceBuilder.reset(r1);
  std::tie(r0, r1) = referenceBuilder.cx(r0, r1);
  std::tie(r0, cr0) = referenceBuilder.measure(r0);
  std::tie(r1, cr2) = referenceBuilder.measure(r1);
  referenceBuilder.sink(r0);
  referenceBuilder.sink(r1);

  reference = referenceBuilder.finalize({cr0, cr1, cr2});

  ASSERT_TRUE(runQubitReusePass(module.get()).succeeded());
  ASSERT_TRUE(runCanonicalizerPass(reference.get()).succeeded());

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(module.get(), reference.get()));
}

// ==========================================================================
// Test qubit reuse with measurement lifting and control replacement.
// ==========================================================================

TEST_F(QCOQubitReuseTest, singleReuseWithLift) {
  auto q0 = programBuilder.allocQubit();
  auto q1 = programBuilder.allocQubit();

  Value c0;
  Value c1;

  q0 = programBuilder.x(q0);
  q1 = programBuilder.h(q1);

  std::tie(q0, c0) = programBuilder.measure(q0);
  std::tie(q1, c1) = programBuilder.measure(q1);

  programBuilder.sink(q0);
  programBuilder.sink(q1);
  module = programBuilder.finalize({c0, c1});

  auto r0 = referenceBuilder.allocQubit();

  Value cr0;
  Value cr1;
  auto trueConstant = referenceBuilder.boolConstant(true);

  std::tie(r0, cr0) = referenceBuilder.measure(r0);
  auto xorOp = arith::XOrIOp::create(
      referenceBuilder, referenceBuilder.getLoc(), cr0, trueConstant);
  cr0 = xorOp.getResult();
  r0 = referenceBuilder.reset(r0);
  r0 = referenceBuilder.h(r0);
  std::tie(r0, cr1) = referenceBuilder.measure(r0);
  referenceBuilder.sink(r0);

  reference = referenceBuilder.finalize({cr0, cr1});

  ASSERT_TRUE(runQubitReusePass(module.get(), true).succeeded());
  ASSERT_TRUE(runCanonicalizerPass(reference.get()).succeeded());

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(module.get(), reference.get()));
}

TEST_F(QCOQubitReuseTest, singleReuseWithControlLift) {
  auto q0 = programBuilder.allocQubit();
  auto q1 = programBuilder.allocQubit();
  auto q2 = programBuilder.allocQubit();

  Value c0;
  Value c1;
  Value c2;

  q0 = programBuilder.h(q0);
  std::tie(q0, q1) = programBuilder.cx(q0, q1);
  std::tie(q2, q0) = programBuilder.cx(q2, q0);
  q0 = programBuilder.h(q0);

  std::tie(q0, c0) = programBuilder.measure(q0);
  std::tie(q1, c1) = programBuilder.measure(q1);
  std::tie(q2, c2) = programBuilder.measure(q2);

  programBuilder.sink(q0);
  programBuilder.sink(q1);
  programBuilder.sink(q2);
  module = programBuilder.finalize({c0, c1, c2});

  ASSERT_TRUE(succeeded(runQubitReusePass(*module, true)));
  ASSERT_TRUE(succeeded(verifyLinearity(*module)));
  auto main = module->lookupSymbol<func::FuncOp>("main");
  EXPECT_EQ(llvm::range_size(main.getOps<AllocOp>()), 2U);
  EXPECT_EQ(llvm::range_size(main.getOps<ResetOp>()), 1U);

  // The lifted control stays zero whether it runs before or after the pair.
  // Measuring the pair in different bases gives four possible outcomes.
  auto samples = sample(main, 256, 42);
  ASSERT_TRUE(succeeded(samples));
  ASSERT_EQ(samples->size(), 4U);
  for (const auto* outcome : {"000", "001", "010", "011"}) {
    EXPECT_TRUE(samples->contains(outcome)) << outcome;
  }
}

// Test that qubit reuse can be applied with the help of measurement
// lifting.
TEST_F(QCOQubitReuseTest, singleReuseThroughLift) {
  auto q0 = programBuilder.allocQubit();
  auto q1 = programBuilder.allocQubit();

  Value c0;
  Value c1;

  q0 = programBuilder.h(q0);
  std::tie(q0, q1) = programBuilder.cx(q0, q1);

  std::tie(q0, c0) = programBuilder.measure(q0);
  std::tie(q1, c1) = programBuilder.measure(q1);

  programBuilder.sink(q0);
  programBuilder.sink(q1);
  module = programBuilder.finalize({c0, c1});

  auto r0 = referenceBuilder.allocQubit();

  Value cr0;
  Value cr1;

  r0 = referenceBuilder.h(r0);
  std::tie(r0, cr0) = referenceBuilder.measure(r0);

  r0 = referenceBuilder.reset(r0);
  r0 = referenceBuilder.qcoIf(
      cr0, r0, [&](Value qubit) { return referenceBuilder.x(qubit); });
  std::tie(r0, cr1) = referenceBuilder.measure(r0);
  referenceBuilder.sink(r0);

  reference = referenceBuilder.finalize({cr0, cr1});

  ASSERT_TRUE(runQubitReusePass(module.get(), true).succeeded());
  ASSERT_TRUE(runCanonicalizerPass(reference.get()).succeeded());

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(module.get(), reference.get()));
}

// Test that qubit reuse can be applied with the help of multi-step
// measurement lifting.
TEST_F(QCOQubitReuseTest, singleReuseThroughComplexLift) {
  auto q0 = programBuilder.allocQubit();
  auto q1 = programBuilder.allocQubit();

  Value c0;
  Value c1;

  q0 = programBuilder.h(q0);
  std::tie(q0, q1) = programBuilder.cx(q0, q1);
  q0 = programBuilder.x(q0);

  std::tie(q0, c0) = programBuilder.measure(q0);
  std::tie(q1, c1) = programBuilder.measure(q1);

  programBuilder.sink(q0);
  programBuilder.sink(q1);
  module = programBuilder.finalize({c0, c1});

  auto r0 = referenceBuilder.allocQubit();

  Value cr0;
  Value cr1;
  auto trueConstant = referenceBuilder.boolConstant(true);

  r0 = referenceBuilder.h(r0);
  std::tie(r0, cr0) = referenceBuilder.measure(r0);

  r0 = referenceBuilder.reset(r0);
  r0 = referenceBuilder.qcoIf(
      cr0, r0, [&](Value qubit) { return referenceBuilder.x(qubit); });
  std::tie(r0, cr1) = referenceBuilder.measure(r0);
  referenceBuilder.sink(r0);

  auto xorOp = arith::XOrIOp::create(
      referenceBuilder, referenceBuilder.getLoc(), cr0, trueConstant);
  cr0 = xorOp.getResult();
  reference = referenceBuilder.finalize({cr0, cr1});

  ASSERT_TRUE(runQubitReusePass(module.get(), true).succeeded());
  ASSERT_TRUE(runCanonicalizerPass(reference.get()).succeeded());

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(module.get(), reference.get()));
}

// Test that qubit reuse can be applied after lifting measurements over
// controlled gates if the qubit for which reuse should be applied was pulled
// into an if/else block.
TEST_F(QCOQubitReuseTest, multiReuseLiftOutOfIf) {
  // As qubit reuse is built on a heuristic, the order of qubit allocations
  // matters. For this test, we need q0 to be allocated last.
  auto q1 = programBuilder.allocQubit();
  auto q2 = programBuilder.allocQubit();
  auto q0 = programBuilder.allocQubit();

  Value c0;
  Value c1;
  Value c2;

  q0 = programBuilder.h(q0);
  std::tie(q1, q0) = programBuilder.cx(q1, q0);
  std::tie(q0, q2) = programBuilder.cx(q0, q2);

  std::tie(q0, c0) = programBuilder.measure(q0);
  std::tie(q1, c1) = programBuilder.measure(q1);
  std::tie(q2, c2) = programBuilder.measure(q2);

  programBuilder.sink(q0);
  programBuilder.sink(q1);
  programBuilder.sink(q2);
  module = programBuilder.finalize({c0, c1, c2});

  auto r0 = referenceBuilder.allocQubit();

  Value cr0;
  Value cr1;
  Value cr2;

  std::tie(r0, cr1) = referenceBuilder.measure(r0);
  r0 = referenceBuilder.reset(r0);
  r0 = referenceBuilder.h(r0);
  r0 = referenceBuilder.qcoIf(
      cr1, r0, [&](Value qubit) { return referenceBuilder.x(qubit); });
  std::tie(r0, cr0) = referenceBuilder.measure(r0);
  r0 = referenceBuilder.reset(r0);
  r0 = referenceBuilder.qcoIf(
      cr0, r0, [&](Value qubit) { return referenceBuilder.x(qubit); });
  std::tie(r0, cr2) = referenceBuilder.measure(r0);

  referenceBuilder.sink(r0);

  reference = referenceBuilder.finalize({cr0, cr1, cr2});

  ASSERT_TRUE(runQubitReusePass(module.get(), true).succeeded());
  ASSERT_TRUE(runCanonicalizerPass(reference.get()).succeeded());

  EXPECT_TRUE(
      areModulesEquivalentWithPermutations(module.get(), reference.get()));
}
