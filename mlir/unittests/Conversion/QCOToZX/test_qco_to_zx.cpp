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
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <vector>

using namespace mlir;

// Contract concrete test graphs independently of ZX simplification. Ordinary
// edges tie binary indices, so enumerate only the distinct labels.
static std::vector<std::complex<double>> contract(zx::DiagramOp diagram,
                                                  unsigned width) {
  auto& body = diagram.getBody().front();
  DenseMap<Value, unsigned> indices;
  for (auto& op : body) {
    for (auto node : op.getResults()) {
      indices.try_emplace(node, indices.size());
    }
  }
  llvm::IntEqClasses labels(indices.size());
  for (auto edge : body.getOps<zx::EdgeOp>()) {
    if (!edge.getHadamard()) {
      labels.join(indices.lookup(edge.getLhs()), indices.lookup(edge.getRhs()));
    }
  }
  labels.compress();
  for (auto& [node, index] : indices) {
    index = labels[index];
  }
  if (labels.getNumClasses() > 19) {
    ADD_FAILURE() << "test graph too large for exact enumeration";
    return {};
  }
  const auto radians = [](int64_t pi, Attribute offset) {
    auto literal = dyn_cast_if_present<FloatAttr>(offset);
    EXPECT_TRUE(!offset || literal);
    return std::numbers::pi * static_cast<double>(pi) / 8 +
           (literal ? literal.getValue().convertToDouble() / 2 : 0.);
  };
  constexpr double root = std::numbers::sqrt2;
  auto scalar = std::polar(std::pow(root, diagram.getSqrt2Power()),
                           radians(diagram.getScalarPiEighths(),
                                   diagram.getScalarRadianOffsetAttr()));
  SmallVector<std::pair<unsigned, unsigned>> hadamards;
  for (auto edge : body.getOps<zx::EdgeOp>()) {
    if (edge.getHadamard()) {
      scalar /= root;
      hadamards.emplace_back(indices.lookup(edge.getLhs()),
                             indices.lookup(edge.getRhs()));
    }
  }
  SmallVector<std::pair<unsigned, std::complex<double>>> phases;
  for (auto z : body.getOps<zx::ZSpiderOp>()) {
    EXPECT_TRUE(z.getCoefficients().empty());
    phases.emplace_back(
        indices.lookup(z.getNode()),
        std::polar(1., radians(z.getPiEighths(), z.getRadianOffsetAttr())));
  }
  SmallVector<unsigned> inputs(width), outputs(width);
  for (auto input : body.getOps<zx::InputOp>()) {
    inputs[input.getIndex()] = indices.lookup(input.getNode());
  }
  for (auto output : body.getOps<zx::OutputOp>()) {
    outputs[output.getIndex()] = indices.lookup(output.getNode());
  }
  const auto dimension = size_t{1} << width;
  std::vector<std::complex<double>> actual(dimension * dimension);
  for (unsigned bits = 0; bits < (1U << labels.getNumClasses()); ++bits) {
    auto bit = [&](unsigned index) { return (bits >> index) & 1U; };
    auto amplitude = scalar;
    for (auto [a, b] : hadamards) {
      if (bit(a) != 0 && bit(b) != 0) {
        amplitude = -amplitude;
      }
    }
    for (auto [index, phase] : phases) {
      if (bit(index) != 0) {
        amplitude *= phase;
      }
    }
    unsigned row = 0, col = 0;
    for (unsigned i = 0; i < width; ++i) {
      row = (row << 1U) | bit(outputs[i]);
      col = (col << 1U) | bit(inputs[i]);
    }
    actual[row * dimension + col] += amplitude;
  }
  return actual;
}

namespace {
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

  const auto actual = contract(*diagram, 2);
  ASSERT_EQ(actual.size(), 16U);
  // |a,b> maps to i (-1)^b sum_c (-1)^(ac) |1 xor b xor c,c> / sqrt(2).
  for (unsigned i = 0; i < actual.size(); ++i) {
    const auto a = (i >> 1U) & 1U;
    const auto b = i & 1U;
    const auto c = (i >> 2U) & 1U;
    const bool present = ((i >> 3U) & 1U) == (1U ^ b ^ c);
    const double sign = (b ^ (a & c)) != 0 ? -1. : 1.;
    EXPECT_NEAR(actual[i].real(), 0., 1e-14);
    EXPECT_NEAR(actual[i].imag(), present ? sign / std::numbers::sqrt2 : 0.,
                1e-14);
  }
}

TEST(QCOToZX, MatchesEveryStandardGateMatrixAndControlledForms) {
  MLIRContext context;
  context
      .loadDialect<arith::ArithDialect, func::FuncDialect, qco::QCODialect>();
  OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  const auto qubit = qco::QubitType::get(&context);
  struct Gate {
    StringRef name;
    unsigned targets;
    unsigned params;
  };
  const std::array gates = {
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  Gate{qco::KEY##Op::getOperationName(), TARGETS, PARAMS},
#include "mqt/Conversion/GateTable.def"
      Gate{qco::GPhaseOp::getOperationName(), 0, 1},
  };
  for (auto gate : gates) {
    for (unsigned controls : {0U, 1U, 2U}) {
      if ((controls == 2 && gate.name != qco::XOp::getOperationName() &&
           gate.name != qco::ZOp::getOperationName()) ||
          (controls == 1 && gate.targets > 1 &&
           gate.name != qco::SWAPOp::getOperationName() &&
           gate.name != qco::RXXOp::getOperationName())) {
        continue;
      }
      SCOPED_TRACE(gate.name.str());
      SCOPED_TRACE(controls);
      const auto width = gate.targets + controls;
      // A one-gate function provides independent ordered inputs to the graph.
      SmallVector<Type> types(width, qubit);
      OwningOpRef<ModuleOp> moduleOp{ModuleOp::create(loc)};
      builder.setInsertionPointToStart(moduleOp->getBody());
      auto fn = func::FuncOp::create(builder, loc, "apply",
                                     builder.getFunctionType(types, types));
      auto* block = fn.addEntryBlock();
      builder.setInsertionPointToStart(block);
      SmallVector<Value> params;
      for (unsigned i = 0; i < gate.params; ++i) {
        const double value = std::array{0.375, -0.625, 0.875}[i];
        params.push_back(arith::ConstantFloatOp::create(
            builder, loc, builder.getF64Type(), llvm::APFloat(value)));
      }
      qco::DynamicMatrix reference;
      const auto create = [&](ValueRange args) {
        OperationState state(loc, gate.name);
        state.addOperands(args);
        state.addOperands(params);
        state.addTypes(args.getTypes());
        auto op = cast<qco::UnitaryOpInterface>(builder.create(state));
        EXPECT_TRUE(op.getUnitaryMatrixDynamic(reference));
        return SmallVector<Value>(op.getOutputQubits());
      };
      SmallVector<Value> outputs;
      if (controls == 0) {
        outputs = create(block->getArguments());
      } else {
        auto modifier = qco::CtrlOp::create(
            builder, loc, block->getArguments().take_front(controls),
            block->getArguments().drop_front(controls), create);
        outputs.assign(modifier->getResults().begin(),
                       modifier->getResults().end());
      }
      func::ReturnOp::create(builder, loc, outputs);
      ASSERT_TRUE(succeeded(verify(*moduleOp)));
      auto diagram = zx::convertToZX(fn);
      ASSERT_TRUE(diagram);
      ASSERT_TRUE(succeeded(verify(*diagram)));
      const auto actual = contract(*diagram, width);
      const auto dimension = size_t{1} << width;
      const auto offset = dimension - (1U << gate.targets);
      ASSERT_EQ(reference.rows(), 1U << gate.targets);
      ASSERT_EQ(actual.size(), dimension * dimension);
      for (unsigned row = 0; row < dimension; ++row) {
        for (unsigned col = 0; col < dimension; ++col) {
          auto expected = row >= offset && col >= offset
                              ? reference(static_cast<int64_t>(row - offset),
                                          static_cast<int64_t>(col - offset))
                              : std::complex<double>{row == col ? 1. : 0.};
          EXPECT_NEAR(std::abs(actual[row * dimension + col] - expected), 0.,
                      2e-13);
        }
      }
    }
  }
}

TEST(QCOToZX, PreservesIntegralPowers) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, qco::QCODialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @apply(%q: !qco.qubit) -> !qco.qubit {
      %angle = arith.constant 0.375 : f64
      %n = arith.constant -2.0 : f64
      %r = qco.pow(%n) (%arg = %q) {
        %y = qco.inv (%a = %arg) {
          %p = qco.rz(%angle) %a : !qco.qubit
          qco.yield %p : !qco.qubit
        } : {!qco.qubit} -> {!qco.qubit}
        qco.yield %y : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      %large = arith.constant -1099511627777.0 : f64
      %s = qco.pow(%large) (%a = %r) {
        %t = qco.t %a : !qco.qubit
        qco.yield %t : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      return %s : !qco.qubit
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  auto fn = moduleOp->lookupSymbol<func::FuncOp>("apply");
  auto diagram = zx::convertToZX(fn);
  ASSERT_TRUE(diagram);
  const auto actual = contract(*diagram, 1);
  ASSERT_EQ(actual.size(), 4U);
  EXPECT_NEAR(std::abs(actual[0] - std::polar(1., -0.375)), 0., 1e-14);
  EXPECT_NEAR(std::abs(actual[1]), 0., 1e-14);
  EXPECT_NEAR(std::abs(actual[2]), 0., 1e-14);
  EXPECT_NEAR(
      std::abs(actual[3] - std::polar(1., 0.375 - std::numbers::pi / 4)), 0.,
      1e-14);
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
      %sum = arith.addf %one, %tiny : f64
      // Division by one folds the exact sum just above a binary64 midpoint.
      %min = arith.constant 0x0000000000000001 : f64
      %mid = arith.addf %sum, %tiny : f64
      %above = arith.addf %mid, %min : f64
      %rounded = arith.divf %above, %one : f64
      %expected = arith.constant 0x3FF0000000000001 : f64
      %error = arith.subf %rounded, %expected : f64
      qco.gphase(%error)
      %offset = arith.mulf %sum, %half : f64
      %s = qco.rz(%offset) %r : !qco.qubit
      %z = qco.rz(%offset) %s : !qco.qubit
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
      %neg = arith.negf %angle : f64
      %p = qco.p(%neg) %q : !qco.qubit
      %cancel = qco.p(%angle) %p : !qco.qubit
      %a = qco.rz(%angle) %cancel : !qco.qubit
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

  // The first phases cancel (-2n + 2n). The scalar is -n + 2n.
  // Neither needs a split even though 2n alone overflows.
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
  context.loadDialect<func::FuncDialect, math::MathDialect, mqt::MQTDialect,
                      qco::QCODialect, tensor::TensorDialect>();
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
    func.func @out_of_bounds() {
      %table = arith.constant dense<1.0> : tensor<1xf64>
      %i = arith.constant 1 : index
      %a = tensor.extract %table[%i] : tensor<1xf64>
      qco.gphase(%a)
      return
    }
    func.func @poison() {
      %a = arith.constant 127 : i8
      %b = arith.addi %a, %a overflow<nsw> : i8
      %c = arith.sitofp %b : i8 to f64
      qco.gphase(%c)
      return
    }
    func.func @lost_turn(%q: !qco.qubit) -> !qco.qubit {
      %a = arith.constant 2.0 : f64
      %four = arith.constant 4.0 : f64
      %t = math.tan %a : f64
      %w = math.atan %t : f64
      %n = arith.mulf %w, %four : f64
      %half = arith.divf %n, %a : f64
      %r = qco.rz(%half) %q : !qco.qubit
      return %r : !qco.qubit
    }
    func.func @wrapped_power(%q: !qco.qubit) -> !qco.qubit {
      %a = arith.constant 2.0 : f64
      %four = arith.constant 4.0 : f64
      %t = math.tan %a : f64
      %w = math.atan %t : f64
      %n = arith.mulf %w, %four : f64
      %p = qco.pow(%n) (%arg = %q) {
        %x = qco.x %arg : !qco.qubit
        qco.yield %x : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      return %p : !qco.qubit
    }
    func.func @eager_parameters(%theta: f64 {mqt.input_name = "theta"}, %q: !qco.qubit) -> !qco.qubit {
      %zero = arith.constant 0.0 : f64
      %p = qco.pow(%zero) (%t = %q) {
        %u = qco.inv (%a = %t) {
          %bad = arith.divf %theta, %theta : f64
          %r = qco.rz(%bad) %a : !qco.qubit
          qco.yield %r : !qco.qubit
        } : {!qco.qubit} -> {!qco.qubit}
        qco.yield %u : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      return %p : !qco.qubit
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
