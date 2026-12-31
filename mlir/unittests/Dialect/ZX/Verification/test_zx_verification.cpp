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
#include "mqt/Dialect/QCO/Utils/Verification.h"
#include "mqt/Dialect/QCO/Utils/VerificationTypes.h"
#include "mqt/Dialect/ZX/IR/ZXDialect.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"
#include "mqt/Dialect/ZX/Verification/Verification.h"

#include "QCOProgramBuilder.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>

using namespace mlir;

static void
expectZX(func::FuncOp left, func::FuncOp right,
         qco::VerificationVerdict expected,
         int64_t budget = qco::VerificationOptions{}.maxZXRewrites) {
  const auto result = qco::verify(
      left, right,
      {.method = qco::VerificationMethod::ZX, .maxZXRewrites = budget});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, expected);
}

namespace {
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
  int64_t budget = 10;
  const auto verifyStates = [&] {
    return zx::detail::verifyOverlap(left, right, /*width=*/2,
                                     /*hasAncillas=*/false, budget);
  };

  // A wrapped scalar would look too small and refute equivalence.
  left.setSqrt2Power(1);
  right.setSqrt2Power(std::numeric_limits<int64_t>::max());
  EXPECT_EQ(verifyStates(), Inconclusive);

  left.setSqrt2Power(-1);
  right.setSqrt2Power(-1);
  EXPECT_EQ(verifyStates(), EquivalentUpToGlobalPhase);
  // The two normalized H edges close to tr(H H) = 2.
  EXPECT_TRUE(right.getBody().getOps().empty());
  EXPECT_EQ(right.getSqrt2Power(), 0);
  EXPECT_EQ(right.getScalarPiEighths(), -1);
  auto terms = right.getScalarCoefficients();
  EXPECT_EQ(terms.size(), 1U);
  EXPECT_EQ(terms.get("y"), Builder(&context).getI64IntegerAttr(2));
  EXPECT_EQ(right.getScalarRadianOffsetAttr(),
            Builder(&context).getF64FloatAttr(-0.75));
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
  // Equal lowered graphs need no rewrites, even with renamed inputs.
  expectZX(get("rotate"), get("rx"), Equivalent, 0);
  expectZX(get("rx"), get("phase"), EquivalentUpToGlobalPhase);
  // On the entire pi/4 grid the additional rotation is only a global phase.
  expectZX(get("rx"), get("scaled"), NotEquivalent);
  expectZX(get("rx"), get("different"), Unsupported);
  expectZX(get("rx"), get("scaled"), Inconclusive, 1);
}

TEST(ZXVerification, CarriesAnglesAndWiresThroughNestedCallsAndLoops) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, qco::QCODialect, scf::SCFDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func private @step(%q: !qco.qubit, %a: f64) -> !qco.qubit {
      %r = qco.rz(%a) %q : !qco.qubit
      return %r : !qco.qubit
    }
    func.func @loop(%q: !qco.qubit, %x: f64 {mqt.input_name = "x"},
                    %y: f64 {mqt.input_name = "y"}) -> !qco.qubit {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %s:3 = scf.for %i = %c0 to %c2 step %c1
          iter_args(%a = %x, %b = %y, %p = %q) -> (f64, f64, !qco.qubit) {
        %r = scf.for %j = %c0 to %c2 step %c1 iter_args(%u = %p) -> !qco.qubit {
          %v = func.call @step(%u, %a) : (!qco.qubit, f64) -> !qco.qubit
          scf.yield %v : !qco.qubit
        }
        scf.yield %b, %a, %r : f64, f64, !qco.qubit
      }
      %out = func.call @step(%s#2, %s#0) : (!qco.qubit, f64) -> !qco.qubit
      return %out : !qco.qubit
    }
    func.func @flat(%q: !qco.qubit, %x: f64 {mqt.input_name = "x"},
                    %y: f64 {mqt.input_name = "y"}) -> !qco.qubit {
      %sum = arith.addf %x, %y : f64
      %twice = arith.addf %sum, %sum : f64
      %angle = arith.addf %twice, %x : f64
      %r = qco.rz(%angle) %q : !qco.qubit
      return %r : !qco.qubit
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  expectZX(moduleOp->lookupSymbol<func::FuncOp>("loop"),
           moduleOp->lookupSymbol<func::FuncOp>("flat"), Equivalent);
}

TEST(ZXVerification, DistinguishesRecursionFromExpansionLimits) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, qco::QCODialect, scf::SCFDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    func.func @empty() { return }
    func.func @recursive() {
      func.call @recursive() : () -> ()
      return
    }
    func.func @large() {
      %a = arith.constant -9223372036854775808 : i64
      %b = arith.constant 9223372036854775807 : i64
      %step = arith.constant 1 : i64
      scf.for %i = %a to %b step %step : i64 { }
      return
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  auto get = [&](StringRef name) {
    return moduleOp->lookupSymbol<func::FuncOp>(name);
  };
  ScopedDiagnosticHandler silence(&context, [](Diagnostic&) {});
  expectZX(get("empty"), get("recursive"), Unsupported);
  expectZX(get("empty"), get("large"), Inconclusive);
}

TEST(ZXVerification, RefutesNonScalarMiters) {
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
        %z = qco.inv (%in = %arg) {
          %p = qco.z %in : !qco.qubit
          qco.yield %p : !qco.qubit
        } : {!qco.qubit} -> {!qco.qubit}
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
  for (const auto* name : {"swap", "h", "cz", "internal"}) {
    SCOPED_TRACE(name);
    expectZX(get("id"), get(name), NotEquivalent);
  }
  expectZX(get("id"), get("tiny"), Equivalent);
  auto exact =
      qco::verify(get("id"), get("tiny"),
                  {.tolerance = 0., .method = qco::VerificationMethod::ZX});
  ASSERT_TRUE(succeeded(exact));
  EXPECT_EQ(exact->verdict, NotEquivalent);
  expectZX(get("cz"), get("cz"), Equivalent);
  ScopedDiagnosticHandler silence(&context, [](Diagnostic&) {});
  auto result = qco::verify(
      get("id"), get("cz"),
      {.limits = {.maxCallDepth = 1}, .method = qco::VerificationMethod::ZX});
  ASSERT_TRUE(succeeded(result));
  EXPECT_EQ(result->verdict, Inconclusive);
}

TEST(ZXVerification, ClosesTheTraceOfASymbolicParityRotation) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, arith::ArithDialect>();
  qco::QCOProgramBuilder b(&context);
  auto q = qco::QubitType::get(&context);
  auto circuit = [&](StringRef name, auto body) {
    auto f = b.createFunction(name, TypeRange{q, q, q, b.getF64Type()}, body);
    f.setArgAttr(3, "mqt.input_name", b.getStringAttr("theta"));
    return f;
  };
  // Either CX direction computes the same parity. Conjugating the ZZ
  // rotation by X negates its angle. The middle wire stays idle.
  auto left = circuit("left", [&](ValueRange v) {
    auto [c, a] = b.cx(v[2], b.x(v[0]));
    std::tie(c, a) = b.cx(c, b.rz(v[3], a));
    return SmallVector<Value>{b.x(a), v[1], c};
  });
  auto reference = [&](StringRef name, auto rotate) {
    return circuit(name, [&](ValueRange v) {
      auto [a, c] = b.cx(v[0], v[2]);
      std::tie(a, c) = b.cx(a, rotate(v[3], c));
      return SmallVector<Value>{a, v[1], c};
    });
  };
  auto same = reference("same", [&](Value t, Value c) {
    return b.rz(arith::NegFOp::create(b, t), c);
  });
  auto phase = reference("phase", [&](Value t, Value c) {
    return b.p(arith::NegFOp::create(b, t), c);
  });
  auto wrong = reference("wrong", [&](Value t, Value c) { return b.rz(t, c); });
  auto moduleOp = b.finalize();
  expectZX(left, same, Equivalent);
  expectZX(left, phase, EquivalentUpToGlobalPhase);
  expectZX(left, wrong, NotEquivalent);
  // Each stage fits separately, but they share the budget.
  expectZX(left, same, Inconclusive, 10);
}

TEST(ZXVerification, RefutesScaledAndCancellingAngles) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, arith::ArithDialect>();
  qco::QCOProgramBuilder b(&context);
  auto f64 = b.getF64Type();
  auto circuit = [&](StringRef name, double factor, bool difference = false) {
    auto f = b.createFunction(
        name, TypeRange{qco::QubitType::get(&context), f64, f64},
        [&](ValueRange args) {
          auto q = args[0];
          if (factor != 0.) {
            auto scale =
                arith::ConstantOp::create(b, b.getF64FloatAttr(factor));
            Value angle = args[1];
            if (difference) {
              angle = arith::SubFOp::create(b, angle, args[2]);
            }
            auto t = arith::MulFOp::create(b, scale, angle);
            q = b.ry(t, b.rz(t, b.ry(t, q)));
            q = b.rz(t, b.rx(t, q));
          }
          return SmallVector<Value>{q};
        });
    f.setArgAttr(1, "mqt.input_name", b.getStringAttr("theta"));
    f.setArgAttr(2, "mqt.input_name", b.getStringAttr("phi"));
    return f;
  };
  auto id = circuit("id", 0.);
  auto four = circuit("four", 4.);
  auto eight = circuit("eight", 8.);
  auto negative = circuit("negative", -128.);
  auto difference = circuit("difference", 1., true);
  auto moduleOp = b.finalize();
  // At θ = π/4 the five rotations by 4θ give -iX. At multiples of
  // π/2 they differ from the identity only by a global phase.
  expectZX(id, four, NotEquivalent);
  // All π/4 samples match for 8θ, but θ = π/8 still gives -iX.
  expectZX(id, eight, NotEquivalent);
  expectZX(id, negative, NotEquivalent);
  // Equal bindings hide θ − φ. Its extreme frequencies still differ.
  expectZX(id, difference, NotEquivalent);
}

TEST(ZXVerification, ReordersOverlappingParityRotations) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, arith::ArithDialect>();
  qco::QCOProgramBuilder b(&context);
  SmallVector<Type> types(9, qco::QubitType::get(&context));
  types.push_back(b.getF64Type());
  auto layer = [&](StringRef name, ArrayRef<unsigned> order) {
    auto f = b.createFunction(name, types, [&](ValueRange args) {
      auto wires = llvm::to_vector(args.drop_back());
      for (auto [i, a] : llvm::enumerate(order)) {
        for (auto other : order.drop_front(i + 1)) {
          auto [l, r] = std::minmax(a, other);
          std::tie(wires[l], wires[r]) = b.rzz(args.back(), wires[l], wires[r]);
        }
      }
      return wires;
    });
    f.setArgAttr(9, "mqt.input_name", b.getStringAttr("theta"));
    return f;
  };
  // Each pair receives the same ZZ rotation once. All of them commute.
  auto left = layer("left", {0, 1, 2, 3, 4, 5, 6, 7, 8});
  auto right = layer("right", {8, 7, 6, 5, 4, 3, 2, 1, 0});
  auto moduleOp = b.finalize();
  expectZX(left, right, Equivalent);
}

TEST(ZXVerification, SumsControlledPhasesOverIndependentParities) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect>();
  qco::QCOProgramBuilder b(&context);
  auto q = qco::QubitType::get(&context);
  auto circuit = [&](StringRef name, auto body) {
    auto f = b.createFunction(name, TypeRange{q, q, q, b.getF64Type()}, body);
    f.setArgAttr(3, "mqt.input_name", b.getStringAttr("theta"));
    return f;
  };
  // The phase on |111> is symmetric in all three wires.
  auto left = circuit("left", [&](ValueRange v) {
    auto [c, t] = b.mcp(v[3], {v[0], v[2]}, v[1]);
    return SmallVector<Value>{c[0], t, c[1]};
  });
  auto permuted = [&](ValueRange v) {
    auto [c, t] = b.mcp(v[3], {v[1], v[0]}, v[2]);
    return SmallVector<Value>{c[1], c[0], t};
  };
  auto same = circuit("permuted", permuted);
  auto phase = circuit("phase", [&](ValueRange v) {
    b.gphase(v[3]);
    return permuted(v);
  });
  auto missing = circuit("missing", [&](ValueRange v) {
    auto [c, t] = b.cp(v[3], v[2], v[1]);
    return SmallVector<Value>{v[0], t, c};
  });

  // XX−YY mixes |00> and |11>, so swapping operands preserves its action.
  auto forward = circuit("forward", [&](ValueRange v) {
    auto [a, d] = b.xx_minus_yy(v[3], v[3], v[0], v[1]);
    return SmallVector<Value>{a, d, v[2]};
  });
  auto reverse = circuit("reverse", [&](ValueRange v) {
    auto [d, a] = b.xx_minus_yy(v[3], v[3], v[1], v[0]);
    return SmallVector<Value>{a, d, v[2]};
  });

  auto literal = circuit("literal", [&](ValueRange v) {
    auto [a, d] = b.xx_minus_yy(0.375, 0.37, v[0], v[1]);
    return SmallVector<Value>{a, d, v[2]};
  });
  auto swapped = circuit("swapped", [&](ValueRange v) {
    auto [d, a] = b.xx_minus_yy(0.375, 0.37, v[1], v[0]);
    return SmallVector<Value>{a, d, v[2]};
  });

  // The product of these Fredkin gates fixes five of eight basis states.
  auto first = circuit("first", [&](ValueRange v) {
    auto [c, t] = b.cswap(v[0], v[1], v[2]);
    return SmallVector<Value>{c, t.first, t.second};
  });
  auto second = circuit("second", [&](ValueRange v) {
    auto [c, t] = b.cswap(v[1], v[0], v[2]);
    return SmallVector<Value>{t.first, c, t.second};
  });
  auto moduleOp = b.finalize();
  expectZX(left, same, Equivalent);
  expectZX(left, phase, EquivalentUpToGlobalPhase);
  expectZX(left, missing, NotEquivalent);
  expectZX(left, same, Inconclusive, 256);
  expectZX(forward, reverse, Equivalent);
  expectZX(literal, swapped, Equivalent);
  expectZX(first, second, NotEquivalent);
}

TEST(ZXVerification, BoundsTheTraceOfNonCliffordCycles) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect>();
  qco::QCOProgramBuilder b(&context);
  auto q = qco::QubitType::get(&context);
  auto chain = [&](Value x, unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
      x = b.h(b.t(x));
    }
    return x;
  };
  auto cycles = [&](StringRef name, unsigned first, unsigned second) {
    return b.createFunction(name, TypeRange{q, q}, [&](ValueRange v) {
      return SmallVector<Value>{chain(v[0], first), chain(v[1], second)};
    });
  };
  auto id = cycles("id", 0, 0);
  auto parallel = cycles("parallel", 2, 0);
  auto triangle = cycles("triangle", 3, 0);
  auto squares = cycles("squares", 4, 4);
  auto mixed = cycles("mixed", 3, 5);
  // Z has zero trace even when the other cycle exceeds the bit mask.
  auto wide = b.createFunction("wide", TypeRange{q, q}, [&](ValueRange v) {
    return SmallVector<Value>{chain(v[0], 65), b.z(v[1])};
  });
  auto moduleOp = b.finalize();
  // Closing (HT)^n gives a cycle. A triangle supplies one independent
  // parity, a square two. A pentagon would need three, but supplies two.
  expectZX(id, parallel, NotEquivalent);
  expectZX(id, triangle, NotEquivalent);
  expectZX(id, squares, NotEquivalent);
  expectZX(id, mixed, Inconclusive);
  expectZX(id, wide, NotEquivalent);
}
} // namespace
