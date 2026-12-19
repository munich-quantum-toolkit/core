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
#include "mqt/Dialect/QCO/Utils/VerificationVerdict.h"
#include "mqt/Dialect/ZX/IR/ZXDialect.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"
#include "mqt/Dialect/ZX/Transforms/Simplify.h"
#include "mqt/Dialect/ZX/Verification/Verification.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <limits>

namespace {
using namespace mlir;
using enum qco::VerificationVerdict;

TEST(ZXVerification, ContractsOutputsAndConjugatesTheLeftScalar) {
  MLIRContext context;
  context.loadDialect<zx::ZXDialect>();
  auto rhs = parseSourceString<ModuleOp>(R"mlir(
    zx.diagram params ["x", "y"] sqrt2_pow -1 phase(x/2) half_rad 0.25 {
      %a = zx.output 0
      %b = zx.output 1
      zx.edge %a - H - %b
    }
  )mlir",
                                         &context);
  ASSERT_TRUE(rhs);
  auto right = *rhs->getOps<zx::DiagramOp>().begin();
  OwningOpRef<zx::DiagramOp> miter;
  {
    MLIRContext other;
    other.loadDialect<zx::ZXDialect>();
    auto lhs = parseSourceString<ModuleOp>(R"mlir(
      zx.diagram params ["y", "x"] sqrt2_pow -1 phase(pi/8 + x/2 - y) half_rad 1.0 {
        zx.edge %b - H - %a
        %b = zx.output 1
        %a = zx.output 0
      }
    )mlir",
                                           &other);
    ASSERT_TRUE(lhs);
    auto left = *lhs->getOps<zx::DiagramOp>().begin();
    miter = zx::buildMiter(left, right);
    ASSERT_TRUE(miter);
    EXPECT_TRUE(succeeded(verify(left)));
  }
  EXPECT_TRUE(succeeded(verify(right)));
  EXPECT_EQ(right.getSqrt2Power(), -1);
  ASSERT_TRUE(succeeded(verify(*miter)));
  ASSERT_TRUE(succeeded(zx::simplifyZX(*miter, 10)));
  // The two normalized H edges close to tr(H H) = 2.
  EXPECT_TRUE(miter->getBody().getOps().empty());
  EXPECT_EQ(miter->getSqrt2Power(), 0);
  EXPECT_EQ(miter->getScalarPiEighths(), -1);
  auto terms = miter->getScalarCoefficients();
  EXPECT_EQ(terms.size(), 1U);
  EXPECT_EQ(terms.get("y"), Builder(&context).getI64IntegerAttr(2));
  EXPECT_EQ(miter->getScalarRadianOffsetAttr(),
            Builder(&context).getF64FloatAttr(-0.75));

  // A scalar product outside the representable range must not wrap.
  right.setSqrt2Power(std::numeric_limits<int64_t>::max());
  ScopedDiagnosticHandler silence(&context, [](Diagnostic&) {});
  EXPECT_FALSE(zx::buildMiter(right, right));
  EXPECT_FALSE(zx::buildMiter(*miter, right));
}

TEST(ZXVerification, ComparesAllBindingsByIdAndPreservesGlobalPhase) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, mqt::MQTDialect, qco::QCODialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @rotate(%q: !qco.qubit, %x: f64 {mqt.input_name = "x", mqt.input_id = 17 : i128},
                      %y: f64 {mqt.input_name = "y"}) -> !qco.qubit {
      %a = qco.h %q : !qco.qubit
      %b = qco.rz(%x) %a : !qco.qubit
      %c = qco.h %b : !qco.qubit
      return %c : !qco.qubit
    }
    func.func @rx(%y: f64 {mqt.input_name = "y"}, %q: !qco.qubit,
                  %t: f64 {mqt.input_name = "renamed", mqt.input_id = 17 : i128}) -> !qco.qubit {
      %r = qco.rx(%t) %q : !qco.qubit
      return %r : !qco.qubit
    }
    func.func @phase(%q: !qco.qubit, %x: f64 {mqt.input_name = "x", mqt.input_id = 17 : i128},
                     %y: f64 {mqt.input_name = "y"}) -> !qco.qubit {
      %a = qco.h %q : !qco.qubit
      %b = qco.p(%x) %a : !qco.qubit
      %c = qco.h %b : !qco.qubit
      return %c : !qco.qubit
    }
    func.func @scaled(%q: !qco.qubit, %x: f64 {mqt.input_name = "x", mqt.input_id = 17 : i128},
                      %y: f64 {mqt.input_name = "y"}) -> !qco.qubit {
      %n = arith.constant 8.0 : f64
      %delta = arith.mulf %n, %y : f64
      %angle = arith.addf %x, %delta : f64
      %r = qco.rx(%angle) %q : !qco.qubit
      return %r : !qco.qubit
    }
    func.func @different(%q: !qco.qubit, %x: f64 {mqt.input_name = "x", mqt.input_id = 17 : i128},
                         %z: f64 {mqt.input_name = "z"}) -> !qco.qubit {
      %r = qco.rx(%x) %q : !qco.qubit
      return %r : !qco.qubit
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  auto get = [&](StringRef name) {
    return moduleOp->lookupSymbol<func::FuncOp>(name);
  };
  EXPECT_EQ(zx::verify(get("rotate"), get("rx")), Equivalent);
  EXPECT_EQ(zx::verify(get("rx"), get("phase")), EquivalentUpToGlobalPhase);
  // On the entire pi/4 grid the additional rotation is only a global phase.
  EXPECT_EQ(zx::verify(get("rx"), get("scaled")), NotEquivalent);
  EXPECT_EQ(zx::verify(get("rx"), get("different")), Unsupported);
  EXPECT_EQ(zx::verify(get("rotate"), get("rx"), 1), Inconclusive);
}

TEST(ZXVerification, DistinguishesRefutationsFromUnresolvedGraphs) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, qco::QCODialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @id(%a: !qco.qubit, %b: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
      return %a, %b : !qco.qubit, !qco.qubit
    }
    func.func @swap(%a: !qco.qubit, %b: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
      %l, %r = qco.swap %a, %b : !qco.qubit, !qco.qubit
      return %l, %r : !qco.qubit, !qco.qubit
    }
    func.func @h(%a: !qco.qubit, %b: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
      %x = qco.h %a : !qco.qubit
      return %x, %b : !qco.qubit, !qco.qubit
    }
    func.func @cz(%a: !qco.qubit, %b: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
      %c, %t = qco.ctrl(%a) targets(%arg = %b) {
        %z = qco.z %arg : !qco.qubit
        qco.yield %z : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      return %c, %t : !qco.qubit, !qco.qubit
    }
    func.func @tiny(%a: !qco.qubit, %b: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
      %t = arith.constant 0x3C90000000000000 : f64
      %x = qco.p(%t) %a : !qco.qubit
      return %x, %b : !qco.qubit, !qco.qubit
    }
    func.func @internal(%a: !qco.qubit, %b: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
      %x = qco.t %a : !qco.qubit
      %y = qco.h %x : !qco.qubit
      %z = qco.t %y : !qco.qubit
      return %z, %b : !qco.qubit, !qco.qubit
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  auto get = [&](StringRef name) {
    return moduleOp->lookupSymbol<func::FuncOp>(name);
  };
  for (const auto* name : {"swap", "h", "cz", "tiny"}) {
    EXPECT_EQ(zx::verify(get("id"), get(name)), NotEquivalent) << name;
  }
  EXPECT_EQ(zx::verify(get("cz"), get("cz")), Equivalent);
  EXPECT_EQ(zx::verify(get("id"), get("internal")), Inconclusive);
}
} // namespace
