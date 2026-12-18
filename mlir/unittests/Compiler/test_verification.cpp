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
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Compiler/Verification.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/Verification.h"

#include "CompilerPipelineTest.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"

#include <array>
#include <cmath>
#include <stop_token>
#include <utility>
#include <vector>

namespace mqt::test::compiler {
namespace {
using namespace mlir;
using Verdict = qco::VerificationVerdict;
using Method = qco::VerificationMethod;

class CoherentVerification : public testing::TestWithParam<Method> {};

INSTANTIATE_TEST_SUITE_P(Methods, CoherentVerification,
                         testing::Values(Method::Construction,
                                         Method::Alternating));

TEST_P(CoherentVerification, ChecksCompilationAndDetectsReversedOutputs) {
  auto qc = QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[3] q;
    x q[0]; h q[2]; cx q[0], q[1]; cx q[1], q[2]; cx q[2], q[0];
  )");
  MQT_ASSERT_SUCCESS(qc);
  auto original = std::move(*qc).intoQCO();
  ASSERT_TRUE(succeeded(original));
  auto compiled = original->copy();
  ASSERT_TRUE(succeeded(compiled.compileForTarget(TargetEnvironment(
      makeSparseUCZTarget(false), makePayloadSpecification()))));
  const auto before = compiled.str();
  auto result = verify(*original, compiled, {.method = GetParam()});
  ASSERT_TRUE(succeeded(result));
  // The target provides U and CZ, with no global-phase instruction.
  EXPECT_TRUE(result->verdict == Verdict::Equivalent ||
              result->verdict == Verdict::EquivalentUpToGlobalPhase);
  EXPECT_EQ(compiled.str(), before);

  auto moduleOp = compiled.module();
  auto layout = mlir::mqt::QubitLayout::fromAttr(
      moduleOp->getAttr(mlir::mqt::kLayoutAttr),
      [&] { return moduleOp.emitError(); });
  ASSERT_TRUE(succeeded(layout));
  if (!layout->routing) {
    layout->routing = {0, 1, 2};
  }
  std::swap(layout->routing->front(), layout->routing->back());
  moduleOp->setAttr(mlir::mqt::kLayoutAttr,
                    layout->toAttr(moduleOp.getContext()));
  result = verify(*original, compiled, {.method = GetParam()});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
  ASSERT_TRUE(result->distance);
  // A SWAP fixes half the basis states.
  EXPECT_NEAR(*result->distance, 1., 1e-12);
}

TEST_P(CoherentVerification, ResolvesTinyDistancesAndSeparatesGlobalPhase) {
  auto program = QCOProgram::fromMLIRString(R"(
    module {
      func.func @main() attributes {mqt.entry_point} { return }
      func.func private @identity(%q: !qco.qubit) -> !qco.qubit {
        return %q : !qco.qubit
      }
      func.func private @rotate(%q: !qco.qubit, %angle: f64, %phase: f64) -> !qco.qubit {
        qco.gphase(%phase)
        %r = qco.rz(%angle) %q : !qco.qubit
        return %r : !qco.qubit
      }
    })");
  MQT_ASSERT_SUCCESS(program);
  auto identity = program->module().lookupSymbol<func::FuncOp>("identity");
  auto rotate = program->module().lookupSymbol<func::FuncOp>("rotate");
  auto missing = qco::verify(identity, rotate, {.method = GetParam()});
  ASSERT_TRUE(succeeded(missing));
  EXPECT_EQ(missing->verdict, Verdict::Unsupported);
  Builder builder(program->context().get());
  // ||I - Rz(theta)||_F / sqrt(2) = 2 sin(theta/4) for small positive theta.
  for (const auto [angle, expected] : std::array{
           std::pair{1e-10, Verdict::Equivalent},
           std::pair{2e-10, Verdict::Inconclusive},
           std::pair{3e-10, Verdict::NotEquivalent},
       }) {
    for (double phase : {0., 0.5}) {
      qco::DDArgumentBindings bindings{
          {rotate.getArgument(1), builder.getF64FloatAttr(angle)},
          {rotate.getArgument(2), builder.getF64FloatAttr(phase)},
      };
      const auto result = qco::verify(identity, rotate, {.method = GetParam()},
                                      qco::DDArgumentBindings{}, bindings);
      ASSERT_TRUE(succeeded(result));
      EXPECT_EQ(result->verdict, phase != 0. && expected == Verdict::Equivalent
                                     ? Verdict::EquivalentUpToGlobalPhase
                                     : expected);
      ASSERT_TRUE(result->distance);
      EXPECT_NEAR(*result->distance, 2. * std::sin(angle / 4.), 1e-15);
    }
  }
}

TEST(CompilerVerification, RequiresCleanWorkspaceForEveryAllowedInput) {
  auto program = QCOProgram::fromMLIRString(R"(
    module attributes {mqt.layout = {initial = array<i64: 0, 1>, input_count = 1 : i64}} {
      func.func @main(%n: index) attributes {mqt.entry_point} {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %a = qco.alloc : !qco.qubit
        %b = qco.alloc : !qco.qubit
        %x, %y = scf.for %i = %zero to %n step %one
            iter_args(%c = %a, %t = %b) -> (!qco.qubit, !qco.qubit) {
          %u, %v = qco.ctrl(%c) targets(%arg = %t) {
            %not = qco.x %arg : !qco.qubit
            qco.yield %not : !qco.qubit
          } : ({!qco.qubit}, {!qco.qubit})
          scf.yield %u, %v : !qco.qubit, !qco.qubit
        }
        qco.sink %x : !qco.qubit
        qco.sink %y : !qco.qubit
        return
      }
      func.func private @identity(%q: !qco.qubit) -> !qco.qubit {
        return %q : !qco.qubit
      }
    })");
  MQT_ASSERT_SUCCESS(program);
  auto entry = mlir::mqt::getEntryPoint(program->module());
  auto identity = program->module().lookupSymbol<func::FuncOp>("identity");
  Builder builder(program->context().get());
  qco::DDArgumentBindings bindings{
      {entry.getArgument(0), builder.getIndexAttr(2)},
  };
  auto result = qco::verify(entry, identity, {}, bindings);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Equivalent);

  // Even an identity miter cannot certify each side's workspace.
  result = qco::verify(entry, entry, {.method = Method::Alternating}, bindings,
                       bindings);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Unsupported);

  bindings[entry.getArgument(0)] = builder.getIndexAttr(1);
  result = qco::verify(entry, entry, {}, bindings, bindings);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Unsupported);
  result = qco::verify(entry, identity, {.zeroInputs = {0}}, bindings);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Equivalent);
  result = qco::verify(entry, identity, {.limits = {.maxSteps = 2}}, bindings);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
}

TEST(CompilerVerification, FixedInputsStillHaveObservableOutputs) {
  auto identity = QCOProgram::fromMLIRString(R"(
    module { func.func @main() attributes {mqt.entry_point} {
      %a = qco.static 1 : !qco.qubit
      qco.sink %a : !qco.qubit
      return
    } })");
  auto flipped = QCOProgram::fromMLIRString(R"(
    module { func.func @main() attributes {mqt.entry_point} {
      %a = qco.static 1 : !qco.qubit
      %b = qco.x %a : !qco.qubit
      qco.sink %b : !qco.qubit
      return
    } })");
  MQT_ASSERT_SUCCESS(identity);
  MQT_ASSERT_SUCCESS(flipped);
  auto result = verify(*identity, *flipped, {.zeroInputs = {1}});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
  ASSERT_TRUE(result->distance);
  EXPECT_NEAR(*result->distance, std::sqrt(2.), 1e-14);

  EXPECT_TRUE(failed(verify(*identity, *flipped, {.zeroInputs = {1, 1}})));
  result = verify(*identity, *flipped, {.limits = {.maxQubits = 1}});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
  std::stop_source stop;
  stop.request_stop();
  result = verify(*identity, *flipped, {.limits = {.stop = stop.get_token()}});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
}

TEST(CompilerVerification, AlternatingProjectsAtTheInput) {
  auto left = QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[2] q; x q[0];
  )");
  auto right = QCProgram::fromOpenQASMString(R"(
    OPENQASM 3.0; include "stdgates.inc";
    qubit[2] q;
    ry(1.979e-10) q[1]; cx q[0], q[1]; ry(4e-13) q[1]; x q[0];
  )");
  MQT_ASSERT_SUCCESS(left);
  MQT_ASSERT_SUCCESS(right);
  auto a = std::move(*left).intoQCO();
  auto b = std::move(*right).intoQCO();
  ASSERT_TRUE(succeeded(a));
  ASSERT_TRUE(succeeded(b));
  // The control is off at the input, on at the output. The two rotations
  // give distance 2 sin(1.983e-10 / 4), just inside the uncertainty band.
  // Dropping the small one without charging it would report equivalence.
  qco::VerificationOptions options{
      .zeroInputs = {0},
      .method = Method::Alternating,
  };
  auto result = verify(*a, *b, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
  ASSERT_TRUE(result->distance);
  EXPECT_NEAR(*result->distance, 9.915e-11, 3e-13);

  options.zeroInputs.clear();
  result = verify(*a, *b, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
  ASSERT_TRUE(result->distance);
  EXPECT_NEAR(*result->distance, 1., 1e-12);
}

TEST(CompilerVerification, AccountsForUnitarityOfResolvedPowers) {
  auto program = QCOProgram::fromMLIRString(R"(
    module { func.func @main(%n: f64) attributes {mqt.entry_point} {
      %q = qco.alloc : !qco.qubit
      %r = qco.pow(%n) (%a = %q) {
        %b = qco.unitary dense<[[(1.00000000002, 0.0), (0.0, 0.0)],
                                [(0.0, 0.0), (1.0, 0.0)]]>
            : tensor<2x2xcomplex<f64>> %a : !qco.qubit
        qco.yield %b : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      qco.sink %r : !qco.qubit
      return
    } })");
  MQT_ASSERT_SUCCESS(program);
  auto entry = mlir::mqt::getEntryPoint(program->module());
  Builder builder(program->context().get());
  const auto power = [&](double n) {
    return qco::DDArgumentBindings{
        {entry.getArgument(0), builder.getF64FloatAttr(n)},
    };
  };
  auto result = qco::verify(entry, entry, {}, power(32.), power(32.));
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Unsupported);

  // Both powers pass separately. Their RMS distance is 6e-11 / sqrt(2),
  // but using the adjoint as the inverse would give 2e-11 / sqrt(2).
  qco::VerificationOptions options{.tolerance = 3e-11};
  result = qco::verify(entry, entry, options, power(1.), power(-2.));
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
  options.method = Method::Alternating;
  result = qco::verify(entry, entry, options, power(1.), power(-2.));
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
}
} // namespace
} // namespace mqt::test::compiler
