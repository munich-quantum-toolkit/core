/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Support/Passes.h"

#include "VerificationTest.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <numbers>
#include <tuple>
#include <utility>

using namespace mlir;
using namespace mlir::qco;

namespace {
class CombineControlledGatesTest : public testing::Test {
protected:
  MLIRContext context;

  void SetUp() override {
    context.loadDialect<QCODialect, arith::ArithDialect, func::FuncDialect>();
  }

  static size_t countControls(ModuleOp moduleOp) {
    size_t count = 0;
    moduleOp.walk([&](CtrlOp) { ++count; });
    return count;
  }

  void combine(ModuleOp moduleOp, bool cleanup = true) {
    ASSERT_TRUE(succeeded(verify(moduleOp)));
    ASSERT_TRUE(succeeded(verifyLinearity(moduleOp)));
    PassManager pm(&context);
    pm.addPass(createCombineControlledGates());
    if (cleanup) {
      pm.addPass(mlir::mqt::createSimplifyQuantum());
      pm.addPass(createCanonicalizerPass());
    }
    ASSERT_TRUE(succeeded(pm.run(moduleOp)));
    ASSERT_TRUE(succeeded(verify(moduleOp)));
    ASSERT_TRUE(succeeded(verifyLinearity(moduleOp)));
  }
};
} // namespace

TEST_F(CombineControlledGatesTest, PropagatesResetControlsInWireOrder) {
  for (const bool input : {false, true}) {
    SCOPED_TRACE(input);
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto zero = b.ry(0., b.reset(b.x(b.staticQubit(0))));
          auto data = b.staticQubit(1);
          if (input) {
            data = b.x(data);
          }
          auto [controls, target] = b.ctrl({data, zero}, b.staticQubit(2),
                                           [&](Value q) { return b.h(q); });
          auto one = b.t(b.y(controls[1]));
          auto [forwarded, flipped] =
              b.ctrl(one, target, [&](Value q) { return b.h(b.z(b.h(q))); });
          auto result = b.mcx({forwarded, controls[0]}, flipped).second;
          return SmallVector<Value>{b.measure(result).second};
        });
    ASSERT_TRUE(moduleOp);
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    EXPECT_EQ(countControls(*moduleOp), 1U);
    moduleOp->walk([](CtrlOp ctrl) { EXPECT_TRUE(isCX(ctrl)); });
    auto counts = sample(mlir::mqt::getEntryPoint(*moduleOp), 1, 42);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 1U);
    EXPECT_EQ(counts->begin()->first, input ? "0" : "1");
  }
}

TEST_F(CombineControlledGatesTest, UsesCorrelatedControlsAfterReset) {
  for (const bool opposite : {false, true}) {
    SCOPED_TRACE(opposite);
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto [source, copy] =
              b.cx(b.h(b.staticQubit(0)), b.reset(b.x(b.staticQubit(1))));
          if (opposite) {
            copy = b.x(copy);
          }
          // With a |−⟩ target, equal controls kick a phase back onto the
          // source. Uncompute the copy and read that phase in the X basis.
          auto controls =
              b.mcx({copy, source}, b.h(b.x(b.staticQubit(2)))).first;
          auto restored = b.cx(controls[1], controls[0]).first;
          return SmallVector<Value>{b.measure(b.h(restored)).second};
        });
    ASSERT_TRUE(moduleOp);
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    // Opposite controls disable the body, so the copy and its inverse
    // cancel across the intervening X.
    EXPECT_EQ(countControls(*moduleOp), opposite ? 0U : 3U);
    moduleOp->walk([](CtrlOp ctrl) { EXPECT_TRUE(isCX(ctrl)); });
    auto counts = sample(mlir::mqt::getEntryPoint(*moduleOp), 1, 42);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 1U);
    EXPECT_EQ(counts->begin()->first, opposite ? "0" : "1");
  }
}

TEST_F(CombineControlledGatesTest, RecoversKnownBitAfterUncomputingCopy) {
  for (const bool opposite : {false, true}) {
    SCOPED_TRACE(opposite);
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto [source, copy] =
              b.cx(b.h(b.staticQubit(0)), b.reset(b.staticQubit(1)));
          if (opposite) {
            copy = b.x(copy);
          }
          auto [control, phased] = b.ctrl(b.x(b.staticQubit(2)), copy,
                                          [&](Value q) { return b.z(q); });
          auto [restored, scratch] = b.cx(source, phased);
          auto result = b.mcx({scratch, control}, b.h(restored)).second;
          return SmallVector<Value>{b.measure(result).second};
        });
    ASSERT_TRUE(moduleOp);
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    moduleOp->walk([](CtrlOp ctrl) { EXPECT_EQ(ctrl.getNumControls(), 1U); });
    auto counts = sample(mlir::mqt::getEntryPoint(*moduleOp), 1, 42);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 1U);
    EXPECT_EQ(counts->begin()->first, opposite ? "0" : "1");
  }
}

TEST_F(CombineControlledGatesTest, PropagatesFlipsExposedByResetControls) {
  auto moduleOp = QCOProgramBuilder::build(&context, [](QCOProgramBuilder& b) {
    auto one = b.x(b.reset(b.staticQubit(0)));
    auto zero = b.reset(b.staticQubit(1));
    auto enabled = b.cx(one, zero).second;
    auto result = b.cx(enabled, b.staticQubit(2)).second;
    return SmallVector<Value>{b.measure(result).second};
  });
  ASSERT_TRUE(moduleOp);
  ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
  EXPECT_EQ(countControls(*moduleOp), 0U);
  auto counts = sample(mlir::mqt::getEntryPoint(*moduleOp), 1, 42);
  ASSERT_TRUE(succeeded(counts));
  ASSERT_EQ(counts->size(), 1U);
  EXPECT_EQ(counts->begin()->first, "1");
}

TEST_F(CombineControlledGatesTest, FoldsMixedFlipsOnlyOnAnUnobservedTarget) {
  for (const bool observe : {false, true}) {
    SCOPED_TRACE(observe);
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto zero = b.reset(b.staticQubit(0));
          auto [control, t] = b.cx(b.staticQubit(1), b.x(zero));
          auto scratch = b.mcx({b.staticQubit(2), b.staticQubit(3)}, t).second;
          Value readout = b.staticQubit(4);
          if (observe) {
            std::tie(scratch, readout) = b.cx(scratch, readout);
          }
          Value result = b.cx(control, b.x(scratch)).second;
          return SmallVector<Value>{
              b.measure(observe ? readout : result).second,
          };
        });
    ASSERT_TRUE(moduleOp);
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    EXPECT_EQ(countControls(*moduleOp), observe ? 4U : 1U);
    auto counts = sample(mlir::mqt::getEntryPoint(*moduleOp), 1, 42);
    ASSERT_TRUE(succeeded(counts));
    ASSERT_EQ(counts->size(), 1U);
    EXPECT_EQ(counts->begin()->first, observe ? "1" : "0");
  }
}

TEST_F(CombineControlledGatesTest, CancelsFlipsAcrossXAxisWithoutReset) {
  for (const bool phase : {false, true}) {
    SCOPED_TRACE(phase);
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto target = b.x(b.staticQubit(1));
          target = b.cx(b.staticQubit(0), target).second;
          target = b.rx(0.37, target);
          if (phase) {
            target = b.z(target);
          }
          b.x(target);
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    auto function = mlir::mqt::getEntryPoint(*moduleOp);
    EXPECT_EQ(llvm::range_size(function.front().getOps<XOp>()),
              phase ? 2U : 0U);
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 2);
  }
}

TEST_F(CombineControlledGatesTest, RequiresAPreservedControlRelation) {
  for (const StringRef boundary : {"no reset", "basis change", "barrier"}) {
    SCOPED_TRACE(boundary.str());
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto target = b.reset(b.staticQubit(2));
          Value input = b.staticQubit(1);
          auto [source, copy] =
              b.cx(b.staticQubit(0),
                   boundary == "no reset" ? input : b.reset(input));
          if (boundary == "basis change") {
            source = b.h(source);
          } else if (boundary == "barrier") {
            copy = b.barrier({copy})[0];
          }
          b.mcx({source, copy}, target);
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    size_t toffolis = 0;
    moduleOp->walk(
        [&](CtrlOp ctrl) { toffolis += ctrl.getNumControls() == 2; });
    EXPECT_EQ(toffolis, 1U);
  }
}

TEST_F(CombineControlledGatesTest, StopsAtSuperpositionAndBarrier) {
  auto moduleOp = QCOProgramBuilder::build(&context, [](QCOProgramBuilder& b) {
    auto superposed = b.h(b.reset(b.staticQubit(0)));
    auto fenced = b.barrier({b.reset(b.staticQubit(1))})[0];
    b.mcx({superposed, fenced}, b.staticQubit(2));
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(moduleOp);
  ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
  EXPECT_EQ(countControls(*moduleOp), 1U);
  moduleOp->walk([](CtrlOp ctrl) { EXPECT_EQ(ctrl.getNumControls(), 2U); });
}

TEST_F(CombineControlledGatesTest, CancelsOnlyAcrossCommutingTargetFlips) {
  for (const StringRef middle : {
           "flips",
           "phase",
           "target as control",
           "changed control",
           "barrier",
       }) {
    SCOPED_TRACE(middle.str());
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto [controls, target] =
              b.mcx({b.staticQubit(0), b.staticQubit(1)}, b.staticQubit(2));
          auto control = controls[0];
          target = b.mcx({b.staticQubit(3), b.staticQubit(4)}, target).second;
          target = b.rx(0.37, b.x(target));
          auto other = b.staticQubit(5);
          target = middle == "target as control" ? b.cx(target, other).first
                                                 : b.cx(other, target).second;
          if (middle == "phase") {
            target = b.z(target);
          } else if (middle == "changed control") {
            control = b.h(control);
          } else if (middle == "barrier") {
            target = b.barrier({target})[0];
          }
          b.mcx({controls[1], b.s(control)}, target);
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    EXPECT_EQ(countControls(*moduleOp), middle == "flips" ? 2U : 4U);
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 6);
  }
}

TEST_F(CombineControlledGatesTest, RemovesOnlyRedundantToffoliControls) {
  for (const StringRef middle : {
           "commuting pair",
           "controlled phase",
           "controlled RZ on shared",
           "compensated RZ",
           "residual RZ",
           "ZZ rotation",
           "balanced phases",
           "residual phase",
           "changed control",
           "controlled swap",
           "overlapping pair",
       }) {
    SCOPED_TRACE(middle.str());
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto [controls, target] =
              b.mcx({b.staticQubit(0), b.staticQubit(1)}, b.staticQubit(2));
          auto shared = controls[0];
          auto other = controls[1];
          if (middle == "commuting pair") {
            // Cancel both Toffolis before either becomes a CX.
            auto [a, c] = b.cz(shared, other);
            b.mcx({c, a}, target);
          } else if (middle == "controlled swap" ||
                     middle == "overlapping pair") {
            auto [next, flipped] = b.mcx({target, shared}, other);
            auto [last, out] = b.mcx({flipped, next[1]}, next[0]);
            if (middle == "overlapping pair") {
              // Cancelling the last pair saves more than reducing the swap.
              b.mcx(last, out);
            }
          } else {
            if (middle == "balanced phases" || middle == "residual phase") {
              target = b.t(target);
            }
            if (middle == "compensated RZ" || middle == "residual RZ") {
              // CRZ differs from CP by a phase on the control.
              std::tie(target, other) = b.crz(0.74, target, other);
              std::tie(other, target) = b.cp(-0.74, other, target);
              if (middle == "compensated RZ") {
                target = b.p(0.37, target);
              }
            } else if (middle == "ZZ rotation") {
              std::tie(shared, target) = b.rzz(0.74, shared, target);
              target = b.rz(-0.74, target);
            }
            // RZ also phases |0>. With a control this is a relative phase.
            std::tie(target, shared) = middle == "controlled RZ on shared"
                                           ? b.crz(0.37, target, shared)
                                           : b.cp(0.37, target, shared);
            if (middle == "balanced phases") {
              target = b.tdg(target);
            } else if (middle == "changed control") {
              shared = b.h(shared);
            }
            b.mcx({other, shared}, target);
          }
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 3);
    if (middle == "commuting pair") {
      EXPECT_EQ(countControls(*moduleOp), 1U);
    } else if (middle == "overlapping pair") {
      EXPECT_LE(countControls(*moduleOp), 2U);
    } else if (middle == "compensated RZ" || middle == "ZZ rotation") {
      moduleOp->walk([](CtrlOp ctrl) { EXPECT_EQ(ctrl.getNumControls(), 1U); });
    } else if (middle == "controlled phase" || middle == "balanced phases" ||
               middle == "controlled swap") {
      size_t toffolis = 0;
      moduleOp->walk([&](CtrlOp op) { toffolis += op.getNumControls() == 2; });
      EXPECT_LE(toffolis, middle == "controlled swap" ? 1U : 0U);
      EXPECT_LE(countControls(*moduleOp), 3U);
    }
  }
}

TEST_F(CombineControlledGatesTest, RestoresControlInAnotherBasis) {
  for (const StringRef basis :
       {"H", "SX", "different axes", "rotations", "residual"}) {
    SCOPED_TRACE(basis.str());
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto [controls, t] =
              b.mcx({b.staticQubit(0), b.staticQubit(1)}, b.staticQubit(2));
          auto shared = controls[0];
          auto other = controls[1];
          if (basis == "H") {
            // CZ changes the bit in the Hadamard basis on control one.
            std::tie(shared, other) = b.cz(shared, b.h(other));
            other = b.h(other);
          } else if (basis == "SX") {
            // SX Z SX is diagonal even though SX is not self-inverse.
            constexpr auto quarter = std::numbers::pi / 4;
            std::tie(shared, other) =
                b.cx(shared, b.rz(3 * quarter, b.sx(other)));
            other = b.sx(b.rz(quarter, other));
          } else if (basis == "different axes") {
            constexpr auto half = std::numbers::pi / 2;
            std::tie(shared, other) = b.cx(shared, b.ry(half, other));
            other = b.rx(half, b.rz(half, other));
          } else {
            std::tie(shared, other) =
                b.cx(shared, b.rz(0.37, b.rx(-0.9, other)));
            const double angle = basis == "residual" ? -0.36 : -0.37;
            other = b.rx(0.9, b.rz(angle, other));
          }
          b.mcx({other, shared}, t);
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 3);
    if (basis != "residual") {
      moduleOp->walk([](CtrlOp ctrl) { EXPECT_EQ(ctrl.getNumControls(), 1U); });
    }
  }
}

TEST_F(CombineControlledGatesTest, FoldsCXChainAcrossReductions) {
  auto moduleOp = QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
    auto [first, y] =
        b.mcx({b.staticQubit(0), b.staticQubit(2)}, b.staticQubit(3));
    auto [next, x] = b.mcx({first[0], b.staticQubit(1)}, first[1]);
    auto [shared, t] = b.cp(0.37, next[0], x);
    auto [left, u] = b.mcx({shared, next[1]}, t);
    auto middle = b.mcx({left[0], u}, y).first;
    auto [right, v] = b.mcx({left[1], middle[0]}, middle[1]);
    auto [control, a] = b.cz(right[1], b.h(right[0]));
    b.mcx({control, b.h(a)}, v);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(moduleOp);
  OwningOpRef<ModuleOp> original(moduleOp->clone());
  ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 4);
  // The six Toffolis need only five CXs in addition to CZ and CP.
  moduleOp->walk([](CtrlOp ctrl) { EXPECT_EQ(ctrl.getNumControls(), 1U); });
  EXPECT_LE(countControls(*moduleOp), 7U);
}

TEST_F(CombineControlledGatesTest, TracksParityAcrossUncontrolledFlips) {
  for (const bool action : {false, true}) {
    SCOPED_TRACE(action);
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto [controls, t] =
              b.mcx({b.staticQubit(0), b.staticQubit(1)}, b.staticQubit(2));
          auto shared = controls[0];
          auto aux = b.h(b.staticQubit(3));
          if (action) {
            std::tie(shared, t) = b.cp(0.37, shared, t);
          }
          // The CX also copies the extra parity into aux. Both flips must
          // be undone, even though the original CX remains in the circuit.
          std::tie(t, aux) = b.cx(t, aux);
          auto next = b.mcx({controls[1], shared}, t).first;
          b.mcx(next, aux);
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 4);
    moduleOp->walk([](CtrlOp ctrl) { EXPECT_EQ(ctrl.getNumControls(), 1U); });
    if (!action) {
      EXPECT_EQ(countControls(*moduleOp), 1U);
    }
  }
}

TEST_F(CombineControlledGatesTest, PreservesSignsAcrossParityChanges) {
  for (const StringRef kind : {"linear", "expanded", "quadratic", "residual"}) {
    SCOPED_TRACE(kind.str());
    const bool linear = kind == "linear" || kind == "expanded";
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto [controls, t] =
              b.mcx({b.staticQubit(0), b.staticQubit(1)}, b.staticQubit(2));
          auto aux = b.staticQubit(3);
          // Dropping the first control flips t by y on the zero branch.
          // CX copies that difference to aux. The first CZ contributes
          // y*y = y in the linear case and y*z otherwise.
          auto z = linear ? controls[1] : Value(b.staticQubit(4));
          if (kind == "expanded") {
            // S(z) S(t) Sdg(z XOR t) implements CZ.
            std::tie(z, t) = b.cx(b.s(z), b.t(b.t(t)));
            std::tie(z, t) = b.cx(z, b.sdg(t));
          } else {
            std::tie(t, z) = b.cz(t, z);
          }
          std::tie(t, aux) = b.cx(t, aux);
          if (kind == "quadratic") {
            std::tie(z, aux) = b.cz(z, aux);
          } else {
            // A Z cancels y, but leaves y*z XOR y in the residual case.
            aux = b.z(aux);
          }
          auto next = b.mcx({linear ? z : controls[1], controls[0]}, t).first;
          b.mcx(next, aux);
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, linear ? 4 : 5);
    if (kind != "residual") {
      moduleOp->walk([](CtrlOp ctrl) { EXPECT_EQ(ctrl.getNumControls(), 1U); });
    }
  }
}

TEST_F(CombineControlledGatesTest, ReleasesRestoredWires) {
  for (const bool restored : {false, true}) {
    SCOPED_TRACE(restored);
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto [first, x] =
              b.mcx({b.staticQubit(0), b.staticQubit(1)}, b.staticQubit(2));
          auto [second, y] = b.mcx({first[0], b.staticQubit(3)}, b.t(x));
          auto [shared, z] = b.cp(0.37, second[0], y);
          auto [third, target] = b.mcx({second[1], shared}, z);
          // The inner pair restores the target parity seen by T. Only
          // the inner control can leave before the outer pair closes.
          if (restored) {
            b.h(third[0]);
          } else {
            target = b.h(target);
          }
          b.mcx({first[1], third[1]}, b.tdg(target));
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 4);
    if (restored) {
      moduleOp->walk([](CtrlOp ctrl) { EXPECT_EQ(ctrl.getNumControls(), 1U); });
    }
  }
}

TEST_F(CombineControlledGatesTest, RecognizesDecomposedToffolisInWireOrder) {
  for (const bool wrongPhase : {false, true}) {
    SCOPED_TRACE(wrongPhase);
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto shared = b.staticQubit(0);
          auto other = b.staticQubit(1);
          auto target = b.staticQubit(2);
          const auto toffoli = [&](bool changePhase) {
            target = b.h(target);
            std::tie(other, target) = b.cx(other, target);
            target = b.tdg(target);
            std::tie(shared, target) = b.cx(shared, target);
            target = b.t(target);
            std::tie(other, target) = b.cx(other, target);
            target = b.tdg(target);
            std::tie(shared, target) = b.cx(shared, target);
            other = b.t(other);
            target = b.t(target);
            // The final H can follow a CX on the two controls.
            std::tie(shared, other) = b.cx(shared, other);
            target = b.h(target);
            shared = b.t(shared);
            other = changePhase ? b.t(other) : b.tdg(other);
            std::tie(shared, other) = b.cx(shared, other);
          };
          // The second pair consumes the first pair's rewritten outputs.
          for (const bool changePhase : {false, wrongPhase}) {
            toffoli(false);
            std::tie(shared, target) = b.cp(0.37, shared, b.rx(0., target));
            toffoli(changePhase);
          }
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 3);
    if (!wrongPhase) {
      EXPECT_LE(countControls(*moduleOp), 6U);
      moduleOp->walk([](CtrlOp ctrl) { EXPECT_EQ(ctrl.getNumControls(), 1U); });
    }
  }
}

TEST_F(CombineControlledGatesTest, ExposesOnlyExactControlledInverses) {
  for (const double angle : {0., 1.e-16, 2 * std::numbers::pi}) {
    SCOPED_TRACE(angle);
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          // Leave inverses outside the control run to rotation fusion.
          auto q = b.ry(-0.31, b.ry(0.31, b.staticQubit(0)));
          auto [x, y] = b.cx(q, b.staticQubit(1));
          std::tie(x, y) = b.rzz(-0., b.id(x), b.p(0., y));
          std::tie(x, y) = b.cx(b.rx(0., x), b.rz(angle, y));
          auto [c, t] = b.cs(b.h(x), y);
          b.csdg(b.ry(-0.31, b.ry(0.31, c)), b.h(b.h(t)));
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 2);
    size_t rotations = 0;
    moduleOp->walk([&](RYOp) { ++rotations; });
    EXPECT_EQ(rotations, 2U);
    EXPECT_EQ(countControls(*moduleOp), angle == 0. ? 0U : 2U);
  }
}

TEST_F(CombineControlledGatesTest, PreservesControlFanoutBeforeRouting) {
  using Connectivity = CompilerTarget::Connectivity;
  using Capability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      5, Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 3}, {3, 4}}),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("u", 1, 3)),
      })));
  for (const bool chained : {false, true}) {
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& b) {
          auto a = b.staticQubit(0);
          auto c = b.staticQubit(1);
          if (chained) {
            auto [controls, t] = b.mcx({a, b.staticQubit(4)}, c);
            a = controls[0];
            c = t;
          }
          auto [controls, t] = b.mcx({c, a}, b.staticQubit(2));
          auto shared = b.cx(controls[0], b.staticQubit(3)).first;
          b.mcx({controls[1], shared}, t);
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    PassManager pm(&context);
    pm.addPass(createCombineControlledGates(target));
    ASSERT_TRUE(succeeded(pm.run(*moduleOp)));
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, chained ? 5 : 4);
    // Keep the chain available for joint decomposition on the line.
    size_t toffolis = 0;
    moduleOp->walk([&](CtrlOp op) { toffolis += op.getNumControls() == 2; });
    EXPECT_EQ(toffolis, chained ? 3U : 0U);
  }
}

TEST_F(CombineControlledGatesTest, PreservesSiteSpecificToffolis) {
  context.loadDialect<mlir::mqt::MQTDialect>();
  using Capability = CompilerTarget::OperationCapability;
  // A synthesis basis exists, but only one triple supports CCX.
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Capability::create(
              "ccx", 3, 0,
              {llvm::cantFail(CompilerTarget::SiteTuple::create({0, 1, 2}))})),
          llvm::cantFail(Capability::create("cz", 2, 0)),
          llvm::cantFail(Capability::create("u", 1, 3)),
      })));
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::create(
                  PayloadFormat{.id = "mqt.test.payload"})));
  auto moduleOp = QCOProgramBuilder::build(&context, [](QCOProgramBuilder& b) {
    auto [controls, targetWire] =
        b.mcx({b.staticQubit(0), b.staticQubit(1)}, b.staticQubit(2));
    auto [shared, phased] = b.cz(controls[0], targetWire);
    b.mcx({shared, controls[1]}, phased);
    return SmallVector<Value>{};
  });
  ASSERT_TRUE(moduleOp);
  OwningOpRef<ModuleOp> original(moduleOp->clone());
  attachTargetEnvironment(*moduleOp, environment);
  PassManager pm(&context);
  pm.addPass(createCombineControlledGates(target));
  pm.addPass(createVerifyTargetConformance());
  ASSERT_TRUE(succeeded(pm.run(*moduleOp)));
  EXPECT_TRUE(succeeded(verifyLinearity(*moduleOp)));
  ::mqt::test::expectStaticUnitaryEqual(*original, *moduleOp, 3);
}

TEST_F(CombineControlledGatesTest, TargetOptionPreservesNativeControls) {
  context.loadDialect<mlir::mqt::MQTDialect>();
  using OperationCapability = CompilerTarget::OperationCapability;
  const auto target = llvm::cantFail(CompilerTarget::create(
      3, CompilerTarget::Connectivity::allToAll(),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(OperationCapability::create(
              "rz", OperationCapability::Arity::variadic(2), 1)),
          llvm::cantFail(OperationCapability::create(
              "x", OperationCapability::Arity::variadic(3), 0)),
          llvm::cantFail(OperationCapability::create("cz", 2, 0)),
      })));
  const TargetEnvironment environment(
      target, llvm::cantFail(PayloadSpecification::create(
                  PayloadFormat{.id = "mqt.test.payload"})));
  auto original =
      QCOProgramBuilder::build(&context, [](QCOProgramBuilder& builder) {
        auto [control, qubit] =
            builder.ctrl(builder.staticQubit(0), builder.staticQubit(1),
                         [&](Value q) { return builder.rz(0.2, q); });
        auto [c, t] = builder.ctrl(control, qubit,
                                   [&](Value q) { return builder.rz(0.3, q); });
        auto [next, flipped] =
            builder.mcx({c, builder.staticQubit(2)}, builder.x(t));
        auto [last, output] = builder.mcx(next, builder.x(flipped));
        auto [a, b] = builder.cx(last[1], output);
        std::tie(a, b) = builder.cx(a, b);
        auto [u, v] = builder.cz(last[0], a);
        builder.cz(u, v);
        return SmallVector<Value>{};
      });
  ASSERT_TRUE(original);
  for (const llvm::StringRef mode : {"generic", "target", "environment"}) {
    SCOPED_TRACE(mode.str());
    OwningOpRef<ModuleOp> moduleOp = original->clone();
    attachTargetEnvironment(*moduleOp, environment);
    PassManager pm(&context);
    pm.addPass(mode == "target"
                   ? createCombineControlledGates(target)
                   : createCombineControlledGates(CombineControlledGatesOptions{
                         .useTarget = mode == "environment",
                     }));
    ASSERT_TRUE(succeeded(pm.run(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
    EXPECT_EQ(countControls(*moduleOp), mode == "generic" ? 1U : 6U);
    ::mqt::test::expectStaticUnitaryEqual(*original, *moduleOp, 3);
  }
}

TEST_F(CombineControlledGatesTest, DefaultPipelineMergesParameterizedBodies) {
  auto moduleOp =
      QCOProgramBuilder::build(&context, [](QCOProgramBuilder& builder) {
        auto control = builder.staticQubit(0);
        auto target = builder.staticQubit(1);
        auto [c, t] = builder.ctrl(control, target,
                                   [&](Value q) { return builder.rz(0.2, q); });
        builder.ctrl(c, t, [&](Value q) { return builder.rz(0.3, q); });
        return SmallVector<Value>{};
      });
  ASSERT_TRUE(moduleOp);
  OwningOpRef<ModuleOp> original(moduleOp->clone());
  PassManager pm(&context);
  populateDefaultQCOOptimizationPipeline(pm);
  pm.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(pm.run(*moduleOp)));
  ASSERT_TRUE(succeeded(verify(*moduleOp)));
  ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
  EXPECT_EQ(countControls(*moduleOp), 1U);
  moduleOp->walk([](CtrlOp op) {
    EXPECT_TRUE(
        mlir::mqt::getSoleBodyUnitary<UnitaryOpInterface>(*op.getBody()));
  });
  ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 2);
}

TEST_F(CombineControlledGatesTest,
       DefaultPipelineExposesModifiersBeforeFusion) {
  for (bool power : {false, true}) {
    SCOPED_TRACE(power);
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& builder) {
          auto q = builder.staticQubit(0);
          if (power) {
            q = builder.pow(0.5, q,
                            [&](Value target) { return builder.x(target); });
          } else {
            q = builder.inv(q, [&](Value target) { return builder.s(target); });
          }
          builder.h(q);
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    PassManager pm(&context);
    populateDefaultQCOOptimizationPipeline(pm);
    ASSERT_TRUE(succeeded(pm.run(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
    size_t gates = 0;
    moduleOp->walk([&](UnitaryOpInterface op) {
      if (op.getNumTargets() != 0) {
        ++gates;
      }
    });
    EXPECT_EQ(gates, 1U);
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 1);
  }
}

TEST_F(CombineControlledGatesTest, RespectsWireOrderPartitionAndUses) {
  for (const auto* boundary : {
           "control order",
           "target order",
           "partition",
           "target gate",
           "control gate",
           "barrier",
       }) {
    SCOPED_TRACE(boundary);
    auto moduleOp =
        QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& builder) {
          SmallVector<Value> wires;
          for (size_t i = 0; i < 4; ++i) {
            wires.push_back(builder.staticQubit(i));
          }
          const auto body = [&](ValueRange args) {
            SmallVector<Value> outputs;
            for (auto q : args) {
              outputs.push_back(builder.h(q));
            }
            return outputs;
          };
          auto [controlsOut, targetsOut] =
              builder.ctrl(ValueRange(wires).take_front(2),
                           ValueRange(wires).slice(2, 2), body);
          llvm::copy(controlsOut, wires.begin());
          llvm::copy(targetsOut, wires.begin() + 2);
          const StringRef kind(boundary);
          if (kind == "control order") {
            std::swap(wires[0], wires[1]);
          } else if (kind == "target order") {
            std::swap(wires[2], wires[3]);
          } else if (kind == "target gate") {
            wires[2] = builder.x(wires[2]);
          } else if (kind == "control gate") {
            wires[0] = builder.x(wires[0]);
          } else if (kind == "barrier") {
            wires[2] = builder.barrier(ValueRange{wires[2]}).front();
          }
          const size_t controls = kind == "partition" ? 1 : 2;
          builder.ctrl(ValueRange(wires).take_front(controls),
                       ValueRange(wires).slice(controls, 4 - controls), body);
          return SmallVector<Value>{};
        });
    ASSERT_TRUE(moduleOp);
    OwningOpRef<ModuleOp> original(moduleOp->clone());
    ASSERT_NO_FATAL_FAILURE(combine(*moduleOp, false));
    EXPECT_EQ(countControls(*moduleOp), 2U);
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 4);
  }
}

TEST_F(CombineControlledGatesTest, PreservesPhaseWiresAndParameterDominance) {
  Value parameter;
  auto moduleOp =
      QCOProgramBuilder::build(&context, [&](QCOProgramBuilder& builder) {
        parameter = builder.floatConstant(0.2);
        auto [controls, targets] = builder.ctrl(
            ValueRange{builder.staticQubit(0)},
            ValueRange{builder.staticQubit(1), builder.staticQubit(2)},
            [&](ValueRange args) {
              builder.gphase(0.125);
              return SmallVector<Value>{
                  builder.rx(parameter, args[0]),
                  builder.h(args[1]),
              };
            });
        builder.barrier(ValueRange{builder.x(builder.staticQubit(3))});
        auto opposite = arith::NegFOp::create(builder, parameter);
        builder.ctrl(controls, targets, [&](ValueRange args) {
          builder.gphase(0.125);
          return SmallVector<Value>{
              builder.ry(opposite, args[0]),
              builder.h(args[1]),
          };
        });
        return SmallVector<Value>{};
      });
  ASSERT_TRUE(moduleOp);
  auto function = *moduleOp->getOps<func::FuncOp>().begin();
  ASSERT_TRUE(succeeded(function.insertArgument(0, Float64Type::get(&context),
                                                {}, function.getLoc())));
  parameter.replaceAllUsesWith(function.getArgument(0));
  OwningOpRef<ModuleOp> original(moduleOp->clone());
  ASSERT_NO_FATAL_FAILURE(combine(*moduleOp));
  EXPECT_EQ(countControls(*moduleOp), 1U);
  moduleOp->walk([](HOp) { ADD_FAILURE() << "uncancelled Hadamard"; });
  for (const double theta : {0.73, -2.9, 6.28}) {
    OwningOpRef<ModuleOp> expected(original->clone());
    OwningOpRef<ModuleOp> actual(moduleOp->clone());
    for (auto mod : {expected.get(), actual.get()}) {
      auto func = *mod.getOps<func::FuncOp>().begin();
      OpBuilder builder(&func.getBody().front(),
                        func.getBody().front().begin());
      auto value = arith::ConstantOp::create(builder, func.getLoc(),
                                             builder.getF64FloatAttr(theta));
      func.getArgument(0).replaceAllUsesWith(value);
      PassManager fold(&context);
      fold.addPass(mlir::mqt::createSimplifyQuantum());
      fold.addPass(createCanonicalizerPass());
      ASSERT_TRUE(succeeded(fold.run(mod)));
    }
    ::mqt::test::expectFullUnitaryEqual(*expected, *actual, 4);
  }
}
