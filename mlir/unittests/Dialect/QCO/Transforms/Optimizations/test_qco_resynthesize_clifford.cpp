/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Builder/QCOProgramBuilder.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"

#include "VerificationTest.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <numbers>
#include <tuple>

namespace {
using namespace mlir;
using namespace mlir::qco;

class CliffordResynthesis : public testing::Test {
protected:
  MLIRContext context;
  QCOProgramBuilder builder{&context};
  SmallVector<Value> wires;

  void SetUp() override {
    context.loadDialect<QCODialect, func::FuncDialect, arith::ArithDialect,
                        qtensor::QTensorDialect>();
    builder.initialize();
    for (unsigned i = 0; i < 4; ++i) {
      wires.push_back(builder.staticQubit(i));
    }
  }

  void check(size_t maxControls) {
    auto moduleOp = builder.finalize();
    OwningOpRef<ModuleOp> original = moduleOp->clone();
    PassManager pm(&context);
    pm.addPass(createResynthesizeClifford());
    ASSERT_TRUE(succeeded(pm.run(*moduleOp)));
    ASSERT_TRUE(succeeded(verify(*moduleOp)));
    ASSERT_TRUE(succeeded(verifyLinearity(*moduleOp)));
    size_t controls = 0;
    moduleOp->walk([&](CtrlOp) { ++controls; });
    EXPECT_LE(controls, maxControls);
    ::mqt::test::expectFullUnitaryEqual(*original, *moduleOp, 4);
  }
};

TEST_F(CliffordResynthesis, ControlledScalarIsObservable) {
  builder.ctrl(ValueRange{wires[3]}, ValueRange{wires[0], wires[1], wires[2]},
               [&](ValueRange inputs) {
                 SmallVector<Value> q(inputs);
                 // The nine rounds give -i I, observable on the control.
                 for (unsigned i = 0; i < 9; ++i) {
                   q[0] = builder.h(q[0]);
                   q[1] = builder.s(q[1]);
                   std::tie(q[0], q[1]) = builder.cx(q[0], q[1]);
                   std::tie(q[1], q[2]) = builder.cx(q[1], q[2]);
                   q[2] = builder.h(q[2]);
                   std::tie(q[2], q[0]) = builder.cx(q[2], q[0]);
                 }
                 return q;
               });
  check(1);
}

TEST_F(CliffordResynthesis, MixedBlocksRespectWiresAndPhase) {
  auto& a = wires[2];
  auto& b = wires[0];
  auto& c = wires[3];
  for (unsigned block = 0; block < 2; ++block) {
    for (unsigned i = 0; i < 7; ++i) {
      std::tie(a, c) = builder.cy(a, c);
      wires[1] = builder.t(wires[1]); // Disjoint spectator.
      b = builder.y(b);
      std::tie(b, a) = builder.cz(b, a);
      a = builder.sxdg(a);
      std::tie(c, b) = builder.cx(c, b);
    }
    b = builder.rx(-std::numbers::pi / 2, b);
    a = builder.ry(0.13, a);
    std::tie(a, c) = builder.cx(a, c);
    c = builder.rz(-0.2, c);
    std::tie(c, b) = builder.cz(c, b);
    b = builder.t(b); // The next block must start on this result.
  }
  check(20);
}

TEST_F(CliffordResynthesis, SparsePermutationKeepsItsCost) {
  for (unsigned i = 0; i < 3; ++i) {
    std::tie(wires[i], wires[i + 1]) = builder.swap(wires[i], wires[i + 1]);
  }
  check(0);
}
} // namespace
