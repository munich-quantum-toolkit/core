/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/DDDefinitions.hpp"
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

#include "llvm/Support/Error.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <stop_token>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace mqt::test::compiler {

static mlir::FailureOr<mlir::QCOProgram> fromQASM(const std::string& body) {
  auto qc = llvm::cantFail(mlir::QCProgram::fromOpenQASMString(
      "OPENQASM 3.0; include \"stdgates.inc\"; " + body));
  return std::move(qc).intoQCO();
}

namespace {
using namespace mlir;
using Verdict = qco::VerificationVerdict;
using Method = qco::VerificationMethod;

class CoherentVerification : public testing::TestWithParam<Method> {};

INSTANTIATE_TEST_SUITE_P(Methods, CoherentVerification,
                         testing::Values(Method::Construction,
                                         Method::Alternating));

TEST_P(CoherentVerification, ChecksCompilationAndDetectsReversedOutputs) {
  auto source = fromQASM(R"(
    qubit[3] q;
    x q[0]; h q[2]; cx q[0], q[1]; cx q[1], q[2]; cx q[2], q[0];
  )");
  ASSERT_TRUE(succeeded(source));
  auto compiled = source->copy();
  ASSERT_TRUE(succeeded(compiled.compileForTarget(
      TargetEnvironment(makeSparseUCZTarget(false), makePayloadSpecification()),
      {.verify = true})));
  const auto before = compiled.str();
  auto result = verify(*source, compiled, {.method = GetParam()});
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
  result = verify(compiled, *source, {.method = GetParam()});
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

TEST(CompilerVerification, BoundsPhaseRoundingForAllBindings) {
  const std::string decl = "input float[64] a; qubit q; ";
  auto direct = fromQASM(decl + "p(a) q; z q;");
  auto shifted = fromQASM(decl + "p(a + 7*pi) q;");
  ASSERT_TRUE(succeeded(direct) && succeeded(shifted));
  EXPECT_EQ(value(verify(*direct, *shifted)).verdict, Verdict::Equivalent);
  EXPECT_EQ(value(verify(*direct, *shifted, {.tolerance = 0.})).verdict,
            Verdict::NotEquivalent);
  auto changed = fromQASM(decl + "p(a + 0.00021) q; z q;");
  ASSERT_TRUE(succeeded(changed));
  EXPECT_EQ(value(verify(*direct, *changed, {.tolerance = 1e-4})).verdict,
            Verdict::NotEquivalent);
  auto nearby = fromQASM(decl + "p(a + 1e-5) q; z q;");
  ASSERT_TRUE(succeeded(nearby));
  EXPECT_NE(value(verify(*direct, *nearby, {.tolerance = 1e-4})).verdict,
            Verdict::NotEquivalent);
  EXPECT_EQ(value(verify(*direct, *nearby)).verdict, Verdict::NotEquivalent);
}

TEST(CompilerVerification, MatchesNearbyPhasesWithinTolerance) {
  // The difference is 2^-34. Rounding up to a power of two would double it.
  auto a = fromQASM("qubit q; p(0.125) q;");
  auto b = fromQASM("qubit q; p(0.12500000005820766) q;");
  ASSERT_TRUE(succeeded(a) && succeeded(b));
  EXPECT_EQ(value(verify(*a, *b, {.method = Method::ZX})).verdict,
            Verdict::Equivalent);
  EXPECT_EQ(
      value(verify(*a, *b, {.tolerance = 0., .method = Method::ZX})).verdict,
      Verdict::NotEquivalent);
}

TEST(CompilerVerification, CancelsNearbyPhasesAfterBasisChanges) {
  // The phases only meet after the two Hadamards cancel.
  auto source =
      fromQASM("qubit q; p(0.1) q; h q; h q; p(-0.10000000000000002) q;");
  auto identity = fromQASM("qubit q;");
  ASSERT_TRUE(succeeded(source) && succeeded(identity));
  EXPECT_EQ(value(verify(*source, *identity, {.method = Method::ZX})).verdict,
            Verdict::Equivalent);
}

TEST(CompilerVerification, MatchesFusedPhasesModuloAFullTurn) {
  auto separate = fromQASM("qubit q; p(0.3) q; p(0.3) q; t q;");
  auto fused = fromQASM("qubit q; p(0.6 + pi/4 - 2*pi) q;");
  ASSERT_TRUE(succeeded(separate) && succeeded(fused));
  EXPECT_EQ(value(verify(*separate, *fused, {.method = Method::ZX})).verdict,
            Verdict::Equivalent);
}

TEST(CompilerVerification, AccumulatesDifferencesBetweenAlignedPhases) {
  const auto repeated = [](const std::string& phase) {
    return fromQASM("qubit[2] q; for int i in [0:7] { p(" + phase +
                    ") q[0]; cz q[0], q[1]; }");
  };
  auto a = repeated("0.125");
  auto b = repeated("0.12500000004");
  ASSERT_TRUE(succeeded(a) && succeeded(b));
  // The CZs commute and cancel. The accumulated phase is 3.2e-10 radians.
  EXPECT_NE(value(verify(*a, *b, {.method = Method::ZX})).verdict,
            Verdict::Equivalent);
}

TEST(CompilerVerification, MatchesControlledPhasesWithTheirHalfAngles) {
  const std::string decl = "qubit[2] q; ";
  auto source = fromQASM(
      decl + "cp(pi/4) q[0], q[1]; cp(pi/8) q[1], q[0]; cp(1.112) q[0], q[1];");
  auto expanded = fromQASM(decl + R"(
    p(pi/8) q[0]; cx q[0], q[1]; p(-pi/8) q[1]; cx q[0], q[1]; p(pi/8) q[1];
    p(pi/16) q[1]; cx q[1], q[0]; p(-pi/16) q[0]; cx q[1], q[0]; p(pi/16) q[0];
    p(0.556) q[0]; cx q[0], q[1]; p(-0.556) q[1]; cx q[0], q[1]; p(0.556) q[1];
  )");
  ASSERT_TRUE(succeeded(source) && succeeded(expanded));
  EXPECT_EQ(value(verify(*source, *expanded, {.method = Method::ZX})).verdict,
            Verdict::Equivalent);
}

TEST(CompilerVerification, VerifiesAnExcitationPreservingLayer) {
  const auto layer = [](const std::string& gates) {
    return fromQASM("input float[64] param; gate f(theta) a,b { " + gates +
                    R"( } qubit[5] q;
      f(param) q[0], q[1]; f(param) q[0], q[2]; f(param) q[0], q[3]; f(param) q[0], q[4];
      f(param) q[1], q[2]; f(param) q[1], q[3]; f(param) q[1], q[4];
      f(param) q[2], q[3]; f(param) q[2], q[4]; f(param) q[3], q[4];
    )");
  };
  auto exchange = layer(R"(
    sdg b; sx b; s b; s a; cx b,a; ry(-theta) b; ry(-theta) a;
    cx b,a; sdg a; sdg b; sxdg b; s b;
  )");
  auto rotations = layer(R"(
    h a; h b; cx a,b; rz(theta) b; cx a,b; h a; h b;
    sx a; sx b; cx a,b; rz(theta) b; cx a,b; sxdg a; sxdg b;
  )");
  ASSERT_TRUE(succeeded(exchange) && succeeded(rotations));
  EXPECT_EQ(value(verify(*exchange, *rotations)).verdict, Verdict::Equivalent);
}

TEST(CompilerVerification, PreservesTheRelativeSignOfAFullTurn) {
  auto program = QCOProgram::fromMLIRString(R"(
    module {
      func.func @main() attributes {mqt.entry_point} { return }
      func.func private @id(%a: !qco.qubit, %b: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
        return %a, %b : !qco.qubit, !qco.qubit
      }
      func.func private @zz(%a: !qco.qubit, %b: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
        %x = qco.z %a : !qco.qubit
        %y = qco.z %b : !qco.qubit
        return %x, %y : !qco.qubit, !qco.qubit
      }
      func.func private @rotate(%a: !qco.qubit, %b: !qco.qubit) -> (!qco.qubit, !qco.qubit) {
        %theta = arith.constant 6.283185307179586 : f64
        %zero = arith.constant 0.0 : f64
        %x, %y = qco.xx_plus_yy(%theta, %zero) %a, %b : !qco.qubit, !qco.qubit
        return %x, %y : !qco.qubit, !qco.qubit
      }
    })");
  MQT_ASSERT_SUCCESS(program);
  auto id = program->module().lookupSymbol<func::FuncOp>("id");
  auto rotate = program->module().lookupSymbol<func::FuncOp>("rotate");
  auto zz = program->module().lookupSymbol<func::FuncOp>("zz");
  const qco::VerificationOptions options{.method = Method::ZX};
  auto match = qco::verify(zz, rotate, options);
  ASSERT_TRUE(succeeded(match));
  EXPECT_EQ(match->verdict, Verdict::Equivalent);
  auto result = qco::verify(id, rotate, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
}

TEST(CompilerVerification, SeparatesExactAnglesFromBoundNumericalInputs) {
  auto program = QCOProgram::fromMLIRString(R"(
    module {
      func.func @main() attributes {mqt.entry_point} { return }
      func.func private @id(%q: !qco.qubit, %a: f64 {mqt.input_name = "a"}) -> !qco.qubit {
        return %q : !qco.qubit
      }
      func.func private @rotate(%q: !qco.qubit, %a: f64 {mqt.input_name = "a"}) -> !qco.qubit {
        %r = qco.p(%a) %q : !qco.qubit
        return %r : !qco.qubit
      }
    })");
  MQT_ASSERT_SUCCESS(program);
  auto id = program->module().lookupSymbol<func::FuncOp>("id");
  auto rotate = program->module().lookupSymbol<func::FuncOp>("rotate");
  auto exact = qco::verify(id, rotate, {.tolerance = 0.});
  ASSERT_TRUE(succeeded(exact));
  EXPECT_EQ(exact->verdict, Verdict::NotEquivalent);
  EXPECT_FALSE(exact->distance);

  auto tiny = Builder(program->context().get()).getF64FloatAttr(1e-14);
  qco::DDArgumentBindings left{{id.getArgument(1), tiny}};
  qco::DDArgumentBindings right{{rotate.getArgument(1), tiny}};
  auto bound = qco::verify(id, rotate, {}, left, right);
  ASSERT_TRUE(succeeded(bound));
  EXPECT_EQ(bound->verdict, Verdict::Equivalent);
  EXPECT_TRUE(bound->distance);
  auto forced = qco::verify(id, rotate, {.method = Method::ZX}, left, right);
  ASSERT_TRUE(succeeded(forced));
  EXPECT_EQ(forced->verdict, Verdict::Unsupported);
}

TEST(CompilerVerification, ChecksSymbolicRotationsInProgramOrder) {
  const std::string decl = "input float[64] a; qubit[3] q; ";
  auto source = fromQASM(decl + "rz(a) q[0]; swap q[0], q[2];");
  auto placed = fromQASM(decl + "rz(a) q[1];");
  ASSERT_TRUE(succeeded(source));
  ASSERT_TRUE(succeeded(placed));
  auto moduleOp = placed->module();
  mlir::mqt::QubitLayout layout{
      .initial = {1, 2, 0},
      .routing = {{1, 0, 2}},
      .inputCount = 3,
  };
  moduleOp->setAttr(mlir::mqt::kLayoutAttr,
                    layout.toAttr(moduleOp.getContext()));
  auto check = [&](const qco::VerificationOptions& options = {}) {
    return value(verify(*source, *placed, options)).verdict;
  };
  EXPECT_EQ(check(), Verdict::Equivalent);
  EXPECT_EQ(check({.method = Method::Construction}), Verdict::Unsupported);
  EXPECT_EQ(check({.zeroInputs = {0}}), Verdict::Equivalent);
  EXPECT_EQ(
      errorCode([&] { return verify(*source, *placed, {.zeroInputs = {3}}); }),
      std::errc::invalid_argument);
  EXPECT_EQ(check({.tolerance = 1e-8}), Verdict::Equivalent);
  EXPECT_EQ(check({.limits = {.maxQubits = 2}}), Verdict::Inconclusive);
  EXPECT_EQ(check({.limits = {.maxSteps = 2}}), Verdict::Inconclusive);
  moduleOp->removeAttr(mlir::mqt::kLayoutAttr);
  EXPECT_EQ(check(), Verdict::NotEquivalent);
}

TEST(CompilerVerification, PreservesWrappedRotationsAndTheirScalar) {
  auto program = fromQASM(R"(
    input float[64] a; input float[64] b; qubit[2] q;
    rz(a) q[0]; rz(b) q[0];
    h q[1]; p(a) q[1]; h q[1];
  )");
  ASSERT_TRUE(succeeded(program));
  auto optimized = program->copy();
  ASSERT_TRUE(succeeded(optimized.runPassPipeline("mqt-qco-default")));
  auto result = verify(*program, optimized);
  ASSERT_TRUE(succeeded(result));
  // H P(a) H = exp(ia/2) RX(a). Dropping the scalar would change the verdict.
  EXPECT_EQ(result->verdict, Verdict::Equivalent);
}

TEST(CompilerVerification, RequiresTheFullPeriodAtEachUse) {
  const std::string decl = "input float[64] a; qubit q; ";
  auto source = fromQASM(decl + "gphase(a); rz(a) q;");
  ASSERT_TRUE(succeeded(source));
  const auto check = [&](const std::string& gates, Verdict expected) {
    auto other = fromQASM(decl + gates);
    ASSERT_TRUE(succeeded(other));
    auto result = verify(*source, *other);
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(result->verdict, expected) << gates;
  };
  // A 2π shift preserves a global phase but flips the sign of RZ.
  check("gphase(2.*arctan(tan(a/2.))); rz(a) q;", Verdict::Equivalent);
  check("gphase(a); rz(2.*arctan(tan(a/2.))) q;", Verdict::Unsupported);
  check("gphase(arctan(tan(a))); rz(a) q;", Verdict::Unsupported);
  check("gphase(a); rz(4.*tan(a/4.)) q;", Verdict::Unsupported);
  check("gphase(a); rz(4.*arctan(a/4.)) q;", Verdict::Unsupported);
}

TEST(CompilerVerification, ChecksCleanAncillasInLogicalOrder) {
  const std::string decl = "input float[64] a; ";
  auto direct = fromQASM(decl + "qubit q; rz(a) q;");
  ASSERT_TRUE(succeeded(direct));
  // Data starts on wire 1 and leaves on wire 0. Copying its bit into a
  // clean ancilla, rotating the copy and uncomputing implements RZ(a).
  const auto routed = [&](const std::string& gates) {
    return fromQASM(decl + "qubit[2] q; " + gates + " swap q[0], q[1];");
  };
  auto clean = routed("cx q[1], q[0]; rz(a) q[0]; cx q[1], q[0];");
  auto phase = routed("rz(a) q[1]; rz(a) q[0];");
  auto wrong = routed("rz(-a) q[1];");
  auto dirty = routed("cx q[1], q[0];");
  auto half = routed("h q[0];");
  auto leak = routed("ry(1e-10) q[0];");
  auto shifted = routed("rz(a) q[1]; p(2*pi) q[1];");
  auto rounded = routed("rz(a) q[1]; rx(2*pi) q[0];");
  const mlir::mqt::QubitLayout layout{
      .initial = {1, 0},
      .routing = {{1, 0}},
      .inputCount = 1,
  };
  for (auto* circuit :
       {&clean, &phase, &wrong, &dirty, &half, &leak, &shifted, &rounded}) {
    ASSERT_TRUE(succeeded(*circuit));
    auto moduleOp = (*circuit)->module();
    moduleOp->setAttr(mlir::mqt::kLayoutAttr,
                      layout.toAttr(moduleOp.getContext()));
  }
  const auto check = [](QCOProgram& a, QCOProgram& b) {
    return value(verify(a, b)).verdict;
  };
  EXPECT_EQ(check(*direct, *clean), Verdict::Equivalent);
  EXPECT_EQ(check(*phase, *direct), Verdict::EquivalentUpToGlobalPhase);
  EXPECT_EQ(check(*clean, *wrong), Verdict::NotEquivalent);
  // The copy only leaks on the excluded input |1>. On |0>, RZ(a)
  // contributes a global phase and the ancilla stays in zero.
  auto fixed = verify(*direct, *dirty, {.zeroInputs = {0}});
  ASSERT_TRUE(succeeded(fixed));
  EXPECT_EQ(fixed->verdict, Verdict::EquivalentUpToGlobalPhase);
  // Matching dirty outputs and a smaller projected norm both violate cleanup.
  EXPECT_EQ(check(*dirty, *dirty), Verdict::Unsupported);
  EXPECT_EQ(check(*clean, *half), Verdict::Unsupported);
  // A residual above the numerical guard violates ancilla restoration.
  EXPECT_EQ(check(*leak, *leak), Verdict::Unsupported);
  // Rounding a full turn can hide ancilla leakage.
  EXPECT_EQ(check(*direct, *shifted), Verdict::Equivalent);
  EXPECT_EQ(check(*direct, *rounded), Verdict::Unsupported);
  clean->module()->removeAttr(mlir::mqt::kLayoutAttr);
  EXPECT_EQ(check(*direct, *clean), Verdict::Unsupported);
}

TEST(CompilerVerification, FollowsSymbolicCallsAndRegisterIndices) {
  const std::string decl = "input float[64] theta; ";
  auto source = fromQASM(decl + R"(
    def twice(float[64] a) -> float[64] { return a + a; }
    gate g(a) p { h p; rz(a) p; h p; }
    qubit[4] q;
    for int i in [1:2:3] { g(twice(theta)) q[i]; }
  )");
  auto flat =
      fromQASM(decl + "qubit[4] q; rx(2.*theta) q[1]; rx(2.*theta) q[3];");
  ASSERT_TRUE(succeeded(source));
  ASSERT_TRUE(succeeded(flat));
  auto result = verify(*source, *flat);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Equivalent);
  result = verify(*source, *flat, {.limits = {.maxCallDepth = 1}});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
}

TEST(CompilerVerification, ResolvesLoopCarriedBoundsAndPhaseTables) {
  auto program = QCOProgram::fromMLIRString(R"(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %three = arith.constant 3 : index
        %start = arith.constant 1.0 : f64
        %half = arith.constant 0.5 : f64
        %mask = arith.constant dense<[true, false, true]> : tensor<3xi1>
        %q = qco.alloc : !qco.qubit
        %r:3 = scf.for %i = %zero to %three step %one
            iter_args(%p = %q, %n = %one, %a = %start) -> (!qco.qubit, index, f64) {
          %active = tensor.extract %mask[%i] : tensor<3xi1>
          %count, %next = qco.if %active args(%t = %p) -> (index, !qco.qubit) {
            %out = scf.for %j = %zero to %n step %one iter_args(%u = %t) -> !qco.qubit {
              %root = math.sqrt %a : f64
              %v = qco.p(%root) %u : !qco.qubit
              scf.yield %v : !qco.qubit
            }
            %inc = arith.addi %n, %one : index
            qco.yield %inc, %out : index, !qco.qubit
          } else args(%t = %p) {
            %inc = arith.addi %n, %n : index
            qco.yield %inc, %t : index, !qco.qubit
          }
          %angle = arith.mulf %a, %half : f64
          scf.yield %next, %count, %angle : !qco.qubit, index, f64
        }
        qco.sink %r#0 : !qco.qubit
        return
      }
    })");
  MQT_ASSERT_SUCCESS(program);
  // One phase of 1, skip the second iteration, then four times sqrt(1/4).
  auto flat = value(fromQASM("qubit q; p(3.0) q;"));
  const auto before = program->str();
  qco::VerificationOptions options{.tolerance = 0., .method = Method::ZX};
  EXPECT_EQ(value(verify(*program, flat, options)).verdict,
            Verdict::Equivalent);
  EXPECT_EQ(program->str(), before);
  options.limits.maxSteps = 20;
  EXPECT_EQ(value(verify(*program, flat, options)).verdict,
            Verdict::Inconclusive);
}

TEST(CompilerVerification, RejectsAliasedLoopSlots) {
  // The two indices refer to the same slot only in the second iteration.
  auto program = QCOProgram::fromMLIRString(R"(
    module {
      func.func @main() attributes {mqt.entry_point} {
        %zero = arith.constant 0 : index
        %one = arith.constant 1 : index
        %two = arith.constant 2 : index
        %q = qtensor.alloc(%two) : tensor<2x!qco.qubit>
        %r = scf.for %i = %zero to %two step %one
            iter_args(%t = %q) -> tensor<2x!qco.qubit> {
          %a, %x = qtensor.extract %t[%i] : tensor<2x!qco.qubit>
          %b, %y = qtensor.extract %a[%one] : tensor<2x!qco.qubit>
          %c = qtensor.insert %y into %b[%one] : tensor<2x!qco.qubit>
          %d = qtensor.insert %x into %c[%i] : tensor<2x!qco.qubit>
          scf.yield %d : tensor<2x!qco.qubit>
        }
        qtensor.dealloc %r : tensor<2x!qco.qubit>
        return
      }
    })");
  MQT_ASSERT_SUCCESS(program);
  auto result = verify(*program, *program, {.method = Method::ZX});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Unsupported);
}

TEST(CompilerVerification, AutomaticChecksPreserveTheInputDomainAndPhase) {
  auto idle = fromQASM("qubit[8] q;");
  auto controlled = fromQASM("qubit[8] q; cx q[0], q[7];");
  ASSERT_TRUE(succeeded(idle));
  ASSERT_TRUE(succeeded(controlled));
  auto fixed = verify(*idle, *controlled, {.zeroInputs = {0}});
  ASSERT_TRUE(succeeded(fixed));
  EXPECT_EQ(fixed->verdict, Verdict::Equivalent);

  // The RZ phase on |0> must cancel the global phase on the same side.
  auto balanced = fromQASM("qubit[8] q; gphase(0.5); rz(1.) q[0];");
  ASSERT_TRUE(succeeded(balanced));
  EXPECT_EQ(value(verify(*idle, *balanced, {.zeroInputs = {0}})).verdict,
            Verdict::Equivalent);

  auto a = fromQASM("qubit[8] q; h q[0]; for int i in [0:3] { h q; }");
  auto b = fromQASM("qubit[8] q; gphase(0.5); z q[0]; h q[0]; "
                    "for int i in [0:3] { x q; }");
  ASSERT_TRUE(succeeded(a));
  ASSERT_TRUE(succeeded(b));
  EXPECT_EQ(errorCode([&] { return verify(*a, *b, {.workers = 0}); }),
            std::errc::invalid_argument);
  for (size_t workers : {1U, 2U}) {
    qco::VerificationOptions options{.workers = workers};
    auto result = verify(*a, *b, options);
    ASSERT_TRUE(succeeded(result));
    ASSERT_EQ(result->verdict, Verdict::NotEquivalent);
    if (result->counterexample) {
      ASSERT_EQ(result->counterexample->input.size(), 8);
      EXPECT_EQ(result->counterexample->input.front(), dd::BasisStates::plus);
    } else {
      ASSERT_TRUE(result->distance);
      EXPECT_NEAR(*result->distance, std::sqrt(2.), 1e-12);
    }

    // On |0> the Z has no effect, but the scalar phase must survive.
    options.zeroInputs = {0};
    result = verify(*a, *b, options);
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(result->verdict, Verdict::EquivalentUpToGlobalPhase);

    // A loose tolerance skips probing. Construction must still apply Z first.
    auto fallback = verify(
        *a, *b, {.tolerance = 0.25, .zeroInputs = {0}, .workers = workers});
    ASSERT_TRUE(succeeded(fallback));
    EXPECT_EQ(fallback->verdict, Verdict::EquivalentUpToGlobalPhase);

    // Fixing a different wire leaves the phase fault observable. The first
    // two probes are basis states, so a complete check must find it.
    options.zeroInputs = {1};
    options.maxSimulationSamples = 2;
    result = verify(*a, *b, options);
    ASSERT_TRUE(succeeded(result));
    ASSERT_EQ(result->verdict, Verdict::NotEquivalent);
    ASSERT_TRUE(result->distance);
    EXPECT_NEAR(*result->distance, std::sqrt(2.), 1e-12);
  }
}

TEST(CompilerVerification, SimulationResolvesRelativePhaseOnActiveInputs) {
  auto a = fromQASM("qubit[80] q; gphase(0.5); h q;");
  auto b = fromQASM("qubit[80] q; rz(1e-8) q[79]; h q;");
  ASSERT_TRUE(succeeded(a));
  ASSERT_TRUE(succeeded(b));
  qco::VerificationOptions options{
      .method = Method::Simulation,
      .maxSimulationSamples = 2,
  };
  // The common H layer leaves just one active wire. The basis outputs
  // agree up to phase. A superposition exposes the relative phase.
  auto result = verify(*a, *b, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
  EXPECT_FALSE(result->counterexample);
  options.maxSimulationSamples = 3;
  result = verify(*a, *b, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
  EXPECT_FALSE(result->distance);
  ASSERT_TRUE(result->counterexample);
  const auto& witness = *result->counterexample;
  ASSERT_EQ(witness.input.size(), 80);
  EXPECT_EQ(witness.input[79], dd::BasisStates::plus);
  EXPECT_NEAR(witness.lowerBound, 5e-9 / std::sqrt(2.), 1e-14);

  options.tolerance = witness.lowerBound;
  result = verify(*a, *b, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
}

TEST(CompilerVerification, SimulationBoundsLocalizedPhaseErrors) {
  auto a = fromQASM("qubit[3] q;");
  auto b = fromQASM("qubit[3] q; h q[2]; ccx q[0], q[1], q[2]; h q[2];");
  ASSERT_TRUE(succeeded(a));
  ASSERT_TRUE(succeeded(b));
  // CCZ changes only |111>. The all-plus probe gives a bound of 1/4.
  // An edge incident on |111> gives orthogonal outputs and a bound of 1/2.
  qco::VerificationOptions options{
      .tolerance = 0.35,
      .method = Method::Simulation,
      .maxSimulationSamples = 3,
  };
  auto result = verify(*a, *b, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
  ++options.maxSimulationSamples;
  result = verify(*a, *b, options);
  ASSERT_TRUE(succeeded(result));
  ASSERT_EQ(result->verdict, Verdict::NotEquivalent);
  ASSERT_TRUE(result->counterexample);
  EXPECT_NEAR(result->counterexample->lowerBound, 0.5, 1e-14);

  // The full distance is 2 / sqrt(8). A large error on a particular
  // input cannot refute a larger whole-program tolerance.
  options.tolerance = 0.75;
  result = verify(*a, *b, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
  options.tolerance = 1e-10;
  options.zeroInputs = {0};
  result = verify(*a, *b, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
}

TEST(CompilerVerification, ChecksScratchAtEachLoopIteration) {
  auto identity = fromQASM("qubit q;");
  ASSERT_TRUE(succeeded(identity));
  const auto loop = [](const std::string& release) {
    return QCOProgram::fromMLIRString(R"(
      module attributes {mqt.layout = {initial = array<i64: 0>, input_count = 1 : i64}} {
        func.func @main() attributes {mqt.entry_point} {
          %zero = arith.constant 0 : index
          %one = arith.constant 1 : index
          %two = arith.constant 2 : index
          %a = qco.alloc : !qco.qubit
          %out = scf.for %i = %zero to %two step %one
              iter_args(%c = %a) -> !qco.qubit {
            %s = qco.alloc : !qco.qubit
            %u, %v = qco.ctrl(%c) targets(%arg = %s) {
              %not = qco.x %arg : !qco.qubit
              qco.yield %not : !qco.qubit
            } : ({!qco.qubit}, {!qco.qubit})
            )" + release + R"(
          }
          qco.sink %out : !qco.qubit
          return
        }
      })");
  };
  // Three scratch lifetimes overlap at most two at a time.
  auto clean = loop(R"(
    %x, %y = qco.ctrl(%u) targets(%arg = %v) {
      %not = qco.x %arg : !qco.qubit
      qco.yield %not : !qco.qubit
    } : ({!qco.qubit}, {!qco.qubit})
    %tmp = qco.alloc : !qco.qubit
    qco.sink %y : !qco.qubit
    %next = qco.alloc : !qco.qubit
    qco.sink %tmp : !qco.qubit
    qco.sink %next : !qco.qubit
    scf.yield %x : !qco.qubit)");
  MQT_ASSERT_SUCCESS(clean);
  EXPECT_EQ(
      value(verify(*clean, *identity, {.limits = {.maxQubits = 3}})).verdict,
      Verdict::Equivalent);
  EXPECT_EQ(
      value(verify(*clean, *identity, {.limits = {.maxQubits = 2}})).verdict,
      Verdict::Inconclusive);

  // Reusing a dirty wire would let the two flips cancel across iterations.
  for (const auto* release : {
           R"(qco.sink %v : !qco.qubit)",
           R"(%r = qco.reset %v : !qco.qubit
                          qco.sink %r : !qco.qubit)",
       }) {
    auto dirty = loop(std::string(release) + "\n scf.yield %u : !qco.qubit");
    MQT_ASSERT_SUCCESS(dirty);
    EXPECT_EQ(value(verify(*dirty, *identity)).verdict, Verdict::Unsupported);
  }
}

TEST(CompilerVerification, RequiresCleanAncillasForEveryAllowedInput) {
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

  // Neither an identity miter nor samples certify clean ancillas.
  for (auto method : {Method::Alternating, Method::Simulation}) {
    result = qco::verify(entry, entry, {.method = method}, bindings, bindings);
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(result->verdict, Verdict::Unsupported);
  }

  bindings[entry.getArgument(0)] = builder.getIndexAttr(1);
  result = qco::verify(entry, entry, {}, bindings, bindings);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Unsupported);
  // A single allowed input is exhaustive, including ancillas.
  for (auto method : {Method::Construction, Method::Simulation}) {
    result = qco::verify(entry, identity, {.zeroInputs = {0}, .method = method},
                         bindings);
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(result->verdict, Verdict::Equivalent);
    EXPECT_EQ(result->distance, 0.);
  }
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

  result =
      verify(*identity, *flipped, {.zeroInputs = {1}, .method = Method::ZX});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
  EXPECT_FALSE(result->distance);

  EXPECT_EQ(errorCode([&] {
              return verify(*identity, *flipped, {.zeroInputs = {1, 1}});
            }),
            std::errc::invalid_argument);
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
  auto left = fromQASM("qubit[2] q; x q[0];");
  auto right = fromQASM(R"(
    qubit[2] q;
    ry(1.979e-10) q[1]; cx q[0], q[1]; ry(4e-13) q[1]; x q[0];
  )");
  ASSERT_TRUE(succeeded(left));
  ASSERT_TRUE(succeeded(right));
  // The control is off at the input, on at the output. The two rotations
  // give distance 2 sin(1.983e-10 / 4), just inside the uncertainty band.
  // Dropping the small one without charging it would report equivalence.
  qco::VerificationOptions options{
      .zeroInputs = {0},
      .method = Method::Alternating,
  };
  auto result = verify(*left, *right, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Inconclusive);
  ASSERT_TRUE(result->distance);
  EXPECT_NEAR(*result->distance, 9.915e-11, 3e-13);

  options.zeroInputs.clear();
  result = verify(*left, *right, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
  ASSERT_TRUE(result->distance);
  EXPECT_NEAR(*result->distance, 1., 1e-12);

  // The shared H turns |0> into |+>, where the extra Z is observable.
  auto a = fromQASM("qubit[4] q; h q[0]; cx q[1], q[0];");
  auto b = fromQASM("qubit[4] q; h q[0]; z q[0]; cx q[1], q[0];");
  ASSERT_TRUE(succeeded(a));
  ASSERT_TRUE(succeeded(b));
  auto fixed = verify(*a, *b, {.zeroInputs = {0}});
  ASSERT_TRUE(succeeded(fixed));
  EXPECT_EQ(fixed->verdict, Verdict::NotEquivalent);
  ASSERT_TRUE(fixed->distance);
  EXPECT_NEAR(*fixed->distance, std::sqrt(2.), 1e-12);
}

TEST(CompilerVerification, AccountsForUnitarityOfResolvedPowers) {
  auto program = QCOProgram::fromMLIRString(R"(
    module { func.func @main(%n: f64) attributes {mqt.entry_point} {
      %q = qco.static 7 : !qco.qubit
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

constexpr auto READOUT = qco::VerificationRelation::TerminalProbabilities;

TEST(CompilerVerification, LocalizedPhaseAfterRepeatedBasisChanges) {
  // Each pair of T gates implements S, and S H S H S = exp(i pi/4) H.
  const std::string pairs = "for int i in [0:11] { h q; h q; } ";
  const auto prefix =
      "qubit[49] q; for int j in [0:48] { t q[j]; t q[j]; h q[j]; "
      "t q[j]; t q[j]; h q[j]; t q[j]; t q[j]; } " +
      pairs;
  std::string phase = "ctrl(48) @ z q[0]";
  for (size_t i = 1; i < 49; ++i) {
    phase += ", q[" + std::to_string(i) + "]";
  }
  phase += ';';
  auto a = fromQASM("qubit[49] q; h q; " + pairs + phase);
  auto b = fromQASM(prefix + phase);
  ASSERT_TRUE(succeeded(a));
  ASSERT_TRUE(succeeded(b));
  const qco::VerificationOptions options{.method = Method::Alternating};
  EXPECT_EQ(value(verify(*a, *b, options)).verdict,
            Verdict::EquivalentUpToGlobalPhase);
  // Moving the phase flips the sign of two diagonal entries.
  auto changed = fromQASM(prefix + "x q[0]; " + phase + " x q[0];");
  ASSERT_TRUE(succeeded(changed));
  const auto result = value(verify(*a, *changed, options));
  ASSERT_EQ(result.verdict, Verdict::NotEquivalent);
  ASSERT_TRUE(result.distance);
  EXPECT_NEAR(*result.distance, std::sqrt(8. / std::exp2(49.)), 1e-12);
}

TEST(CompilerVerification, KeepsExactPhasesWhenRoundingWouldExceedTolerance) {
  const std::string readout = "h q; bit b; b = measure q;";
  const auto circuit = "qubit q; p(1e-13) q; p(1e-13) q; " + readout;
  auto source = fromQASM(circuit);
  auto copy = fromQASM(circuit);
  auto changed = fromQASM("qubit q; " + readout);
  ASSERT_TRUE(succeeded(source) && succeeded(copy) && succeeded(changed));
  // Both phases would round to zero, hiding a detectable change in readout.
  qco::VerificationOptions options{
      .tolerance = 5e-14,
      .method = Method::ZX,
      .relation = READOUT,
  };
  EXPECT_EQ(value(verify(*source, *copy, options)).verdict,
            Verdict::Equivalent);
  EXPECT_EQ(value(verify(*source, *changed, options)).verdict,
            Verdict::NotEquivalent);
  options.tolerance = 4.1e-13;
  EXPECT_EQ(value(verify(*source, *changed, options)).verdict,
            Verdict::Equivalent);
}

TEST(CompilerVerification, ChecksReadoutAfterRepeatedHadamards) {
  // Each pair acts as identity. Rounding affects only the diagonal of H†H.
  auto source = fromQASM("qubit q; bit c; c = measure q;");
  auto pairs = fromQASM("qubit q; bit c; for int i in [0:255] { h q; h q; } "
                        "c = measure q;");
  ASSERT_TRUE(succeeded(source));
  ASSERT_TRUE(succeeded(pairs));
  auto result = verify(
      *source, *pairs,
      {.zeroInputs = {0}, .method = Method::Alternating, .relation = READOUT});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Equivalent);
}

TEST(CompilerVerification, CommonPrefixesMustPreserveFixedInputs) {
  // The CX would be invisible if we also cancelled the common H on q[0].
  for (const bool readout : {false, true}) {
    std::string prefix = "qubit[4] q; x q[2]; cz q[0], q[2]; h q[0]; ";
    const std::string tail = readout ? "bit c; c = measure q[1];" : "";
    auto a = fromQASM(prefix + tail);
    prefix += "cx q[0], q[1]; ";
    auto b = fromQASM(prefix + tail);
    ASSERT_TRUE(succeeded(a));
    ASSERT_TRUE(succeeded(b));
    qco::VerificationOptions options{.zeroInputs = {0}};
    if (readout) {
      options.relation = READOUT;
    } else {
      auto probe = options;
      probe.method = Method::Simulation;
      probe.maxSimulationSamples = 1;
      const auto result = value(verify(*a, *b, probe));
      ASSERT_TRUE(result.counterexample);
      // The sampled outputs differ by norm 1 over four input columns.
      EXPECT_NEAR(result.counterexample->lowerBound, 0.5, 1e-14);
    }
    EXPECT_EQ(value(verify(*a, *b, options)).verdict, Verdict::NotEquivalent);
  }
}

TEST(CompilerVerification, ChecksSymbolicReadoutByDestination) {
  const std::string decl = "input float[64] a; qubit[3] q; bit[3] c; h q; ";
  auto source = fromQASM(decl + "for int i in [0:2] { c[i] = measure q[i]; }");
  ASSERT_TRUE(succeeded(source));
  const auto check = [&](const std::string& tail,
                         qco::VerificationOptions options = {}) {
    auto other = value(fromQASM(decl + tail));
    options.relation = READOUT;
    auto result = value(verify(*source, other, options));
    EXPECT_FALSE(result.distance);
    return result.verdict;
  };
  EXPECT_EQ(check("for int i in [0:2] { c[2-i] = measure q[2-i]; }"),
            Verdict::Equivalent);
  EXPECT_EQ(check("for int i in [0:2] { c[2-i] = measure q[i]; }"),
            Verdict::NotEquivalent);
  // Starting with control |0> and target |+>, the CNOT correlates
  // two uniform bits without changing their individual distributions.
  const std::string controlled = "cx q[0], q[1]; c = measure q;";
  EXPECT_EQ(check(controlled, {.method = Method::ZX}), Verdict::NotEquivalent);
  EXPECT_EQ(
      check(controlled, {.method = Method::ZX, .observedOutputs = {{0, 0}}}),
      Verdict::Equivalent);
  EXPECT_EQ(
      check(
          "rz(a) q[0]; swap q[0], q[1]; swap q[1], q[2]; c[1] = measure q[0]; "
          "c[2] = measure q[1]; c[0] = measure q[2];"),
      Verdict::Equivalent);
  EXPECT_EQ(check("rx(a) q[0]; c = measure q;"), Verdict::NotEquivalent);
  EXPECT_EQ(check("c = measure q; x q[0];"), Verdict::Unsupported);
}

TEST(CompilerVerification, ChecksAlignedReadoutUpToGlobalPhase) {
  const std::string gates =
      "input float[64] a; qubit[5] q; bit[5] c; ry(a) q; "
      "cx q[3], q[4]; cx q[2], q[3]; cx q[1], q[2]; cx q[0], q[1]; ry(a) q; ";
  auto source = fromQASM(gates + "c = measure q;");
  ASSERT_TRUE(succeeded(source));
  const auto check = [&](const std::string& tail, Verdict expected) {
    auto other = fromQASM(gates + tail);
    ASSERT_TRUE(succeeded(other));
    auto result = verify(*source, *other, {.relation = READOUT});
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(result->verdict, expected);
  };
  check("gphase(a); c = measure q;", Verdict::Equivalent);
  // At a = 0 the CNOT chain can produce any basis string.
  check("c[1] = measure q[0]; c[0] = measure q[1]; "
        "for int i in [2:4] { c[i] = measure q[i]; }",
        Verdict::NotEquivalent);
}

TEST(CompilerVerification, ChecksSymbolicReadoutOnFixedInputs) {
  const std::string gates =
      "input float[64] a; qubit q; bit[2] c; h q; p(a) q; h q; ";
  const std::string copied = "c[0] = measure q; c[1] = c[0];";
  auto source = fromQASM(gates + copied);
  ASSERT_TRUE(succeeded(source));
  auto rounded = fromQASM(gates + "rx(2*pi) q; " + copied);
  ASSERT_TRUE(succeeded(rounded));
  const qco::VerificationOptions options{
      .zeroInputs = {0},
      .relation = READOUT,
  };
  EXPECT_EQ(value(verify(*source, *rounded, options)).verdict,
            Verdict::Equivalent);
  // A final phase preserves Pr(0) = cos²(a/2). X changes it to sin²(a/2).
  for (const auto& [tail, expected] : {
           std::pair{"p(a) q; " + copied, Verdict::Equivalent},
           std::pair{std::string{"delay[32dt] q; c[0] = measure q; barrier q; "
                                 "c[1] = measure q;"},
                     Verdict::Equivalent},
           std::pair{"x q; " + copied, Verdict::NotEquivalent},
           std::pair{std::string{"c[0] = measure q;"}, Verdict::NotEquivalent},
       }) {
    auto other = fromQASM(gates + tail);
    ASSERT_TRUE(succeeded(other));
    auto result =
        verify(*source, *other, {.zeroInputs = {0}, .relation = READOUT});
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(result->verdict, expected);
    EXPECT_FALSE(result->distance);
  }
}

TEST(CompilerVerification, ChecksReadoutWithRoutedAncilla) {
  // The unwritten bit starts at zero. The routed program measures its
  // ancilla into that bit instead.
  auto direct = fromQASM("qubit q; bit[2] c; c[0] = measure q;");
  ASSERT_TRUE(succeeded(direct));
  const mlir::mqt::QubitLayout layout{
      .initial = {0, 1},
      .routing = {{1, 0}},
      .inputCount = 1,
  };
  for (const auto& [gate, verdict] : {
           std::pair{"", Verdict::Equivalent},
           std::pair{"x q[0];", Verdict::NotEquivalent},
           std::pair{"x q[1];", Verdict::Unsupported},
       }) {
    auto other =
        fromQASM(std::string("qubit[2] q; bit[2] c; ") + gate +
                 " swap q[0], q[1]; c[0] = measure q[1]; c[1] = measure q[0];");
    ASSERT_TRUE(succeeded(other));
    auto moduleOp = other->module();
    moduleOp->setAttr(mlir::mqt::kLayoutAttr,
                      layout.toAttr(moduleOp.getContext()));
    qco::VerificationOptions options{.method = Method::ZX, .relation = READOUT};
    auto result = verify(*direct, *other, options);
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(result->verdict, verdict);
    EXPECT_FALSE(result->distance);
    options.zeroInputs = {0};
    result = verify(*direct, *other, options);
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(result->verdict, verdict);
    if (verdict == Verdict::Unsupported) {
      // Both projected maps vanish. Matching them does not prove cleanup.
      result = verify(*other, *other, options);
      ASSERT_TRUE(succeeded(result));
      EXPECT_EQ(result->verdict, Verdict::Unsupported);
    }
  }
}

TEST(CompilerVerification, RemovesPhasesOnlyOnFullyMeasuredSupports) {
  const TargetEnvironment environment(makeSparseUCZTarget(true),
                                      makePayloadSpecification());
  for (const auto& [gates, expected] : {
           std::pair{"cz q[0], q[1]; rzz(0.37) q[1], q[2]; x q[0];", 0U},
           std::pair{"cp(0.35) q[1], q[2]; cx q[0], q[1]; cz q[0], q[2];", 1U},
           std::pair{"cz q[0], q[1]; h q[1];", 1U},
       }) {
    SCOPED_TRACE(gates);
    auto program = fromQASM(std::string("qubit[3] q; bit[3] c; h q; ") + gates +
                            " c = measure q;");
    ASSERT_TRUE(succeeded(program));
    ASSERT_TRUE(
        succeeded(program->compileForTarget(environment, {.verify = true})));
    EXPECT_EQ(program->inspect().numTwoQubitGates, expected);
  }

  auto partial =
      fromQASM("qubit[3] q; bit c; h q; cz q[0], q[1]; c = measure q[0];");
  ASSERT_TRUE(succeeded(partial));
  ASSERT_TRUE(succeeded(partial->compileForTarget(environment)));
  EXPECT_NE(partial->inspect().numTwoQubitGates, 0U);
}

TEST(CompilerVerification, DropsFinalRotationIntroducedBySynthesis) {
  const TargetEnvironment environment(makeCZTarget({{"sx", 0}, {"rz", 1}}),
                                      makePayloadSpecification());
  auto program = fromQASM("qubit q; bit c; h q; c = measure q;");
  ASSERT_TRUE(succeeded(program));
  ASSERT_TRUE(
      succeeded(program->compileForTarget(environment, {.verify = true})));
  // Count the initial Z rotation, the quarter turn and the measurement.
  EXPECT_LE(program->inspect().numGates, 3U);
}

TEST(CompilerVerification, ChecksRoutedReadoutByDestination) {
  auto original = fromQASM("qubit[3] q; bit[3] c; h q[0]; cx q[0], q[2]; cx "
                           "q[1], q[2]; c = measure q;");
  ASSERT_TRUE(succeeded(original));
  auto compiled = original->copy();
  ASSERT_TRUE(succeeded(compiled.compileForTarget(
      TargetEnvironment(makeSparseUCZTarget(true), makePayloadSpecification()),
      {.verify = true})));
  qco::VerificationOptions options{
      .method = Method::Alternating,
      .relation = READOUT,
  };
  auto result = verify(*original, compiled, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Equivalent);

  auto swapped = fromQASM(
      "qubit[3] q; bit[3] c; h q[0]; cx q[0], q[2]; cx q[1], q[2]; "
      "c[2] = measure q[0]; c[1] = measure q[1]; c[0] = measure q[2];");
  ASSERT_TRUE(succeeded(swapped));
  result = verify(*original, *swapped, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
  ASSERT_TRUE(result->distance);
  EXPECT_NEAR(*result->distance, std::sqrt(0.5), 1e-14);

  options.observedOutputs = {{0, 1}};
  result = verify(*original, *swapped, options);
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Equivalent);
  options.observedOutputs.emplace_back(0, 1);
  EXPECT_EQ(errorCode([&] { return verify(*original, *swapped, options); }),
            std::errc::invalid_argument);
}

TEST(CompilerVerification, OnlySelectedReadoutBitsMustBeDefined) {
  auto partial = QCOProgram::fromMLIRString(R"(
    module { func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %c = cbit.alloc(#cbit.init<undefined>) {mqt.register_name = "c"} : !cbit.reg<2>
      %q = qco.static 0 : !qco.qubit
      %out, %bit = qco.measure %q : !qco.qubit
      %one = arith.constant 1 : index
      cbit.store %bit, %c[%one] : !cbit.reg<2>
      qco.sink %out : !qco.qubit
      return %c : !cbit.reg<2>
    } })");
  MQT_ASSERT_SUCCESS(partial);
  auto full = fromQASM("qubit q; bit[2] c; c[1] = measure q;");
  ASSERT_TRUE(succeeded(full));
  for (auto method : {Method::Auto, Method::ZX}) {
    qco::VerificationOptions options{.method = method, .relation = READOUT};
    EXPECT_EQ(value(verify(*partial, *full, options)).verdict,
              Verdict::Unsupported);
    options.observedOutputs = {{0, 1}};
    EXPECT_EQ(value(verify(*partial, *full, options)).verdict,
              Verdict::Equivalent);
    options.observedOutputs = {{0, 0}};
    EXPECT_EQ(value(verify(*partial, *full, options)).verdict,
              Verdict::Unsupported);
  }
}

TEST(CompilerVerification, DistinguishesCorrelationsWithUniformMarginals) {
  auto bell =
      fromQASM("qubit[2] q; bit[2] c; h q[0]; cx q[0], q[1]; c = measure q;");
  auto product = fromQASM("qubit[2] q; bit[2] c; h q; c = measure q;");
  ASSERT_TRUE(succeeded(bell));
  ASSERT_TRUE(succeeded(product));
  qco::VerificationOptions options{.zeroInputs = {0, 1}, .relation = READOUT};
  for (auto method : {Method::Auto, Method::Alternating, Method::ZX}) {
    options.method = method;
    options.observedOutputs.clear();
    auto result = verify(*bell, *product, options);
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
    if (method != Method::ZX) {
      ASSERT_TRUE(result->distance);
      // Four joint probabilities differ by 1/4 each.
      EXPECT_NEAR(*result->distance, std::sqrt(0.125), 1e-14);
    }
    for (size_t i : {0U, 1U}) {
      options.observedOutputs = {{0, i}};
      result = verify(*bell, *product, options);
      ASSERT_TRUE(succeeded(result));
      EXPECT_EQ(result->verdict, Verdict::Equivalent);
    }
  }
  options.method = Method::Simulation;
  EXPECT_EQ(value(verify(*bell, *product, options)).verdict,
            Verdict::Unsupported);
}

TEST(CompilerVerification, MatchesFixedControlToConstantBit) {
  auto idle = fromQASM("qubit[10] q; bit[10] c; c = measure q;");
  // The untouched control disables all nine gates. The unwritten bit is zero.
  auto copied =
      fromQASM("qubit[10] q; bit[10] c; "
               "for int i in [1:9] { cx q[0], q[i]; c[i] = measure q[i]; }");
  ASSERT_TRUE(succeeded(idle));
  ASSERT_TRUE(succeeded(copied));
  auto result =
      verify(*idle, *copied,
             {.zeroInputs = {0}, .method = Method::ZX, .relation = READOUT});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Equivalent);
}

TEST(CompilerVerification, ScalesFixedReadoutByTheEffectNorm) {
  const std::string decl = "qubit[32] q; bit[32] c; ";
  qco::VerificationOptions options{
      .tolerance = 1e-4,
      .method = Method::ZX,
      .relation = READOUT,
  };
  for (size_t i = 0; i < 32; ++i) {
    options.zeroInputs.push_back(i);
  }
  for (const std::string gates : {"", "for int i in [1:31] { h q[i]; }"}) {
    auto left = fromQASM(decl + gates + "c = measure q;");
    auto right = fromQASM(decl + gates + "x q[0]; c = measure q;");
    ASSERT_TRUE(succeeded(left) && succeeded(right));
    // The distributions have disjoint support. Their normalized distance
    // is one for deterministic outcomes but only 2^(-31/2) after the H gates.
    const auto verdict = value(verify(*left, *right, options)).verdict;
    if (gates.empty()) {
      EXPECT_EQ(verdict, Verdict::NotEquivalent);
    } else {
      EXPECT_NE(verdict, Verdict::NotEquivalent);
    }
  }
}

TEST(CompilerVerification, ComparesWideReadoutOnEveryFreeInput) {
  auto a = fromQASM("qubit[64] q; bit[64] c; h q; c = measure q;");
  auto b =
      fromQASM("qubit[64] q; bit[64] c; h q; z q[1]; x q[0]; c = measure q;");
  ASSERT_TRUE(succeeded(a));
  ASSERT_TRUE(succeeded(b));
  // An output Z preserves probabilities. X after H preserves them on |0>
  // but flips the deterministic readout of |+>.
  auto result = verify(*a, *b, {.zeroInputs = {0}, .relation = READOUT});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Equivalent);
  result = verify(
      *a, *b, {.zeroInputs = {0}, .method = Method::ZX, .relation = READOUT});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::Equivalent);
  result = verify(*a, *b, {.relation = READOUT});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
  EXPECT_EQ(result->distance, 1.);
}

TEST(CompilerVerification, PreservesPhasesBeforeABasisChange) {
  // The final CX changes only the discarded wire. The CZ between Hadamards
  // flips the measured wire when the other input is one.
  auto a = fromQASM("qubit[2] q; bit c; h q[0]; cz q[0], q[1]; h q[0]; "
                    "cx q[0], q[1]; c = measure q[0];");
  auto b = fromQASM("qubit[2] q; bit c; cx q[1], q[0]; c = measure q[0];");
  ASSERT_TRUE(succeeded(a));
  ASSERT_TRUE(succeeded(b));
  EXPECT_EQ(
      value(verify(*a, *b, {.zeroInputs = {0}, .relation = READOUT})).verdict,
      Verdict::Equivalent);
  auto idle = fromQASM("qubit[2] q; bit c; c = measure q[0];");
  ASSERT_TRUE(succeeded(idle));
  EXPECT_EQ(value(verify(*a, *idle, {.relation = READOUT})).verdict,
            Verdict::NotEquivalent);
}

TEST(CompilerVerification, TracesTerminalCopiesAndDiscardsAncillas) {
  auto program = QCOProgram::fromMLIRString(R"(
    module attributes {mqt.layout = {initial = array<i64: 0, 1>, input_count = 1 : i64}} {
      func.func @main() -> (i1, i1) attributes {mqt.entry_point} {
        %q = qco.alloc : !qco.qubit
        %w = qco.alloc : !qco.qubit
        %dirty = qco.x %w : !qco.qubit
        %bit, %out = func.call @read(%q) : (!qco.qubit) -> (i1, !qco.qubit)
        qco.sink %dirty : !qco.qubit
        qco.sink %out : !qco.qubit
        return %bit, %bit : i1, i1
      }
      func.func private @read(%q: !qco.qubit) -> (i1, !qco.qubit) {
        %out, %bit = qco.measure %q : !qco.qubit
        return %bit, %out : i1, !qco.qubit
      }
    })");
  MQT_ASSERT_SUCCESS(program);
  auto other = QCOProgram::fromMLIRString(R"(
    module { func.func @main() -> (i1, i1) attributes {mqt.entry_point} {
      %a = qco.static 0 : !qco.qubit
      %b, %bit = qco.measure %a : !qco.qubit
      qco.sink %b : !qco.qubit
      %zero = arith.constant false
      return %bit, %zero : i1, i1
    } })");
  MQT_ASSERT_SUCCESS(other);
  for (auto method : {Method::Auto, Method::Alternating}) {
    qco::VerificationOptions options{.method = method, .relation = READOUT};
    auto result = value(verify(*program, *other, options));
    EXPECT_EQ(result.verdict, Verdict::NotEquivalent);
    ASSERT_TRUE(result.distance);
    EXPECT_NEAR(*result.distance, std::sqrt(0.5), 1e-14);
    options.zeroInputs = {0};
    EXPECT_EQ(value(verify(*program, *other, options)).verdict,
              Verdict::Equivalent);
  }
}

TEST(CompilerVerification, RegisterLoadReplacesAnEarlierMeasurement) {
  auto program = QCOProgram::fromMLIRString(R"(
    module { func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
      %a = qco.static 0 : !qco.qubit
      %q, %bit = qco.measure %a : !qco.qubit
      %c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<2>
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %two = arith.constant 2 : index
      cbit.store %bit, %c[%zero] : !cbit.reg<2>
      scf.for %i = %zero to %two step %one {
        %v = cbit.load %c[%i] : !cbit.reg<2>
        cbit.store %v, %c[%zero] : !cbit.reg<2>
      }
      qco.sink %q : !qco.qubit
      return %c : !cbit.reg<2>
    } })");
  auto zero = fromQASM("qubit q; bit[2] c;");
  MQT_ASSERT_SUCCESS(program);
  ASSERT_TRUE(succeeded(zero));
  for (auto method : {Method::Auto, Method::ZX}) {
    EXPECT_EQ(
        value(verify(*program, *zero, {.method = method, .relation = READOUT}))
            .verdict,
        Verdict::Equivalent);
  }
}

TEST(CompilerVerification, DistinguishesBooleanAndUnnamedRegisterResults) {
  auto program = QCOProgram::fromMLIRString(R"(
    module {
      func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
        %out = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
        return %out : !cbit.reg<1>
      }
      func.func private @scalar() -> i1 {
        %zero = arith.constant false
        return %zero : i1
      }
    })");
  MQT_ASSERT_SUCCESS(program);
  auto moduleOp = program->module();
  auto result = qco::verify(mlir::mqt::getEntryPoint(moduleOp),
                            moduleOp.lookupSymbol<func::FuncOp>("scalar"),
                            {.relation = READOUT});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
  EXPECT_FALSE(result->distance);
}

TEST(CompilerVerification, RejectsFeedForwardAndPreservesOutputNames) {
  auto a = fromQASM("qubit q; bit c; c = measure q;");
  auto b = fromQASM("qubit q; bit d; d = measure q;");
  auto branch =
      fromQASM("qubit[2] q; bit c; c = measure q[0]; if (c) { x q[1]; }");
  ASSERT_TRUE(succeeded(a));
  ASSERT_TRUE(succeeded(b));
  ASSERT_TRUE(succeeded(branch));
  for (auto method : {Method::Auto, Method::ZX}) {
    qco::VerificationOptions options{.method = method, .relation = READOUT};
    auto result = verify(*a, *b, options);
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(result->verdict, Verdict::NotEquivalent);
    EXPECT_FALSE(result->distance);
    result = verify(*branch, *branch, options);
    ASSERT_TRUE(succeeded(result));
    EXPECT_EQ(result->verdict, Verdict::Unsupported);
  }
}
} // namespace
} // namespace mqt::test::compiler
