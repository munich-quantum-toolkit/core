/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCOToZX/QCOToZX.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>

namespace {
using namespace mlir;

TEST(QCOToZX, PreservesOrderedAmplitudesIncludingTheScalar) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, qco::QCODialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @apply(%a: !qco.qubit, %b: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
      %h = qco.h %a : !qco.qubit
      %y = qco.y %b : !qco.qubit
      %c, %t = qco.ctrl(%h) targets(%arg = %y) {
        %x = qco.x %arg : !qco.qubit
        qco.yield %x : !qco.qubit
      } : ({!qco.qubit}, {!qco.qubit})
      %l, %r = qco.swap %c, %t : !qco.qubit, !qco.qubit
      return %l, %r : !qco.qubit, !qco.qubit
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  auto diagram = zx::convertToZX(moduleOp->lookupSymbol<func::FuncOp>("apply"));
  ASSERT_TRUE(diagram);
  ASSERT_TRUE(succeeded(verify(*diagram)));

  // Contract the graph directly. Each node carries one binary index.
  auto& body = diagram->getBody().front();
  DenseMap<Value, unsigned> indices;
  for (auto& op : body) {
    for (auto node : op.getResults()) {
      indices.try_emplace(node, indices.size());
    }
  }
  ASSERT_LT(indices.size(), 16U);
  constexpr double pi = std::numbers::pi;
  constexpr double root = std::numbers::sqrt2;
  const auto scalar =
      std::polar(std::pow(root, diagram->getSqrt2Power()),
                 pi * static_cast<double>(diagram->getScalarPiEighths()) / 8);
  std::array<std::complex<double>, 16> actual{};
  for (unsigned bits = 0; bits < (1U << indices.size()); ++bits) {
    auto bit = [&](Value node) { return (bits >> indices.lookup(node)) & 1U; };
    auto amplitude = scalar;
    for (auto edge : body.getOps<zx::EdgeOp>()) {
      auto a = bit(edge.getLhs());
      auto b = bit(edge.getRhs());
      amplitude *= edge.getHadamard() ? (a != 0 && b != 0 ? -1. : 1.) / root
                                      : static_cast<double>(a == b);
    }
    for (auto z : body.getOps<zx::ZSpiderOp>()) {
      if (bit(z.getNode()) != 0) {
        amplitude *=
            std::polar(1., pi * static_cast<double>(z.getPiEighths()) / 8);
      }
    }
    unsigned index = 0;
    for (auto input : body.getOps<zx::InputOp>()) {
      index |= bit(input.getNode()) << input.getIndex();
    }
    for (auto output : body.getOps<zx::OutputOp>()) {
      index |= bit(output.getNode()) << (2 + output.getIndex());
    }
    actual.at(index) += amplitude;
  }

  // |a,b> maps to i (-1)^b sum_c (-1)^(ac) |1 xor b xor c,c> / sqrt(2).
  for (unsigned i = 0; i < actual.size(); ++i) {
    const auto a = i & 1U;
    const auto b = (i >> 1U) & 1U;
    const auto c = i >> 3U;
    const bool present = ((i >> 2U) & 1U) == (1U ^ b ^ c);
    const double sign = (b ^ (a & c)) != 0 ? -1. : 1.;
    EXPECT_NEAR(actual[i].real(), 0., 1e-14);
    EXPECT_NEAR(actual[i].imag(), present ? sign / root : 0., 1e-14);
  }
}

TEST(QCOToZX, FusesNamedPhasesWithoutRounding) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, mqt::MQTDialect, qco::QCODialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @apply(%theta: f64 {mqt.input_name = "theta"}, %q: !qco.qubit,
                     %phi: f64 {mqt.input_name = "renamed", mqt.input_id = 17 : i128},
                     %idle: f64 {mqt.input_name = "idle"}) -> !qco.qubit {
      %half = arith.constant 0.5 : f64
      %two = arith.constant 2.0 : f64
      %tiny = arith.constant 0x3C90000000000000 : f64
      %one = arith.mulf %half, %two : f64
      %twice = arith.mulf %phi, %two : f64
      %angle = arith.subf %theta, %twice : f64
      %t = qco.t %q : !qco.qubit
      %r = qco.rz(%angle) %t : !qco.qubit
      %s = qco.rz(%one) %r : !qco.qubit
      %z = qco.rz(%tiny) %s : !qco.qubit
      qco.gphase(%theta)
      return %z : !qco.qubit
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  auto diagram = zx::convertToZX(moduleOp->lookupSymbol<func::FuncOp>("apply"));
  ASSERT_TRUE(diagram);
  ASSERT_TRUE(succeeded(verify(*diagram)));
  EXPECT_TRUE(llvm::is_contained(diagram->getSignature(),
                                 StringAttr::get(&context, "idle")));
  auto spiders = diagram->getBody().getOps<zx::ZSpiderOp>();
  ASSERT_TRUE(llvm::hasSingleElement(spiders));
  auto z = *spiders.begin();
  EXPECT_EQ(z.getPiEighths(), 2);
  Builder builder(&context);
  const auto terms = z.getCoefficients();
  EXPECT_EQ(terms.get("theta"), builder.getI64IntegerAttr(2));
  EXPECT_EQ(terms.get("mqt:11"), builder.getI64IntegerAttr(-4));
  const auto scalar = diagram->getScalarCoefficients();
  EXPECT_EQ(scalar.get("theta"), builder.getI64IntegerAttr(1));
  EXPECT_EQ(scalar.get("mqt:11"), builder.getI64IntegerAttr(2));

  // The exact dyadic sum is 1 + 2^-54, which rounds to 1 in binary64.
  auto sum = llvm::APInt::getOneBitSet(2176, 1074);
  sum.setBit(1020);
  auto type = builder.getIntegerType(2176);
  EXPECT_EQ(z.getRadianOffsetAttr(), builder.getIntegerAttr(type, sum.shl(1)));
  EXPECT_EQ(diagram->getScalarRadianOffsetAttr(),
            builder.getIntegerAttr(type, -sum));
}

TEST(QCOToZX, KeepsSeparateSpidersWhenOnlyTheirSumOverflows) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, mqt::MQTDialect, qco::QCODialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @apply(%x: f64 {mqt.input_name = "x"}, %q: !qco.qubit) -> !qco.qubit {
      %n = arith.constant 4.611686018427388e+18 : f64
      %angle = arith.mulf %n, %x : f64
      %a = qco.rz(%angle) %q : !qco.qubit
      %b = qco.p(%angle) %a : !qco.qubit
      qco.gphase(%angle)
      return %b : !qco.qubit
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  auto diagram = zx::convertToZX(moduleOp->lookupSymbol<func::FuncOp>("apply"));
  ASSERT_TRUE(diagram);
  ASSERT_TRUE(succeeded(verify(*diagram)));

  // In half units the scalar is -n + 2n. Computing 2n first would overflow.
  auto n = Builder(&context).getI64IntegerAttr(static_cast<int64_t>(0x1p62));
  EXPECT_EQ(diagram->getScalarCoefficients().get("x"), n);
  auto spiders = diagram->getBody().getOps<zx::ZSpiderOp>();
  ASSERT_EQ(llvm::range_size(spiders), 4U);
  for (auto z : spiders) {
    EXPECT_EQ(z.getCoefficients().get("x"), n);
  }
}

TEST(QCOToZX, RejectsUnsupportedMapsAndInvalidWireOrder) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, mqt::MQTDialect, qco::QCODialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @nonlinear(%x: f64 {mqt.input_name = "x"}) {
      %square = arith.mulf %x, %x : f64
      qco.gphase(%square)
      return
    }
    func.func @overflow(%x: f64 {mqt.input_name = "x"}) {
      %n = arith.constant 4.611686018427388e+18 : f64
      %angle = arith.mulf %n, %x : f64
      qco.gphase(%angle)
      return
    }
    func.func @reset(%q: !qco.qubit) -> !qco.qubit {
      %r = qco.reset %q : !qco.qubit
      return %r : !qco.qubit
    }
    func.func @permuted(%q: !qco.qubit, %r: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
      return %r, %q : !qco.qubit, !qco.qubit
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  bool diagnosed = false;
  ScopedDiagnosticHandler handler(&context,
                                  [&](Diagnostic&) { diagnosed = true; });
  for (auto function : moduleOp->getOps<func::FuncOp>()) {
    SCOPED_TRACE(function.getName().str());
    diagnosed = false;
    EXPECT_FALSE(zx::convertToZX(function));
    EXPECT_TRUE(diagnosed);
  }
}
} // namespace
