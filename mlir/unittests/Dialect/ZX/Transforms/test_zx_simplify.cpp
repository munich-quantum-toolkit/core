/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/ZX/IR/ZXDialect.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"
#include "mqt/Dialect/ZX/Transforms/Simplify.h"

#include "gtest/gtest.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"

#include <array>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stop_token>

namespace {
using namespace mlir;

TEST(ZXSimplify, ClosedCliffordTensors) {
  MLIRContext context;
  context.loadDialect<zx::ZXDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    zx.diagram sqrt2_pow -2 phase(pi/8) {
      %u = zx.z(pi/2)
      %a = zx.z(pi/2)
      %b = zx.z(pi/2)
      %c = zx.z(pi/2)
      zx.edge %u - H - %a
      zx.edge %u - H - %b
      zx.edge %u - H - %c
      zx.edge %b - H - %a
      zx.edge %a - H - %c
      zx.edge %b - H - %c
    }
    zx.diagram {
      %u = zx.z(pi)
      %v = zx.z(pi)
      %a = zx.z(pi)
      %b = zx.z(pi)
      %c = zx.z(pi)
      zx.edge %u - H - %a
      zx.edge %u - H - %c
      zx.edge %v - H - %b
      zx.edge %v - H - %c
      zx.edge %u - H - %v
      zx.edge %b - H - %a
      zx.edge %a - H - %c
      zx.edge %b - H - %c
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  // The complete four-vertex graph sums to 1+i before its scalar.
  // Summing the two pi centers with a shared neighbor gives -1 in the second.
  auto diagrams = moduleOp->getOps<zx::DiagramOp>();
  for (auto diagram : diagrams) {
    ASSERT_TRUE(succeeded(zx::simplifyZX(diagram, 100)));
    ASSERT_TRUE(succeeded(verify(diagram)));
    EXPECT_TRUE(diagram.getBody().getOps().empty());
  }
  auto first = *diagrams.begin();
  EXPECT_EQ(first.getSqrt2Power(), -1);
  EXPECT_EQ(first.getScalarPiEighths(), 3);
  auto second = *std::next(diagrams.begin());
  EXPECT_EQ(second.getSqrt2Power(), 0);
  EXPECT_EQ(second.getScalarPiEighths(), 8);
}

TEST(ZXSimplify, CommutesAnExactAffinePhaseThroughX) {
  MLIRContext context;
  context.loadDialect<zx::ZXDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    zx.diagram params ["theta"] sqrt2_pow 1 phase(pi/8 - theta/2) half_rad 1.0 : f64 {
      %in = zx.input 0
      %a = zx.z(theta) half_rad 0x3C90000000000000 : f64
      %x = zx.z(pi)
      %b = zx.z(theta) half_rad 0x3C90000000000000 : f64
      %c = zx.z(pi)
      %out = zx.output 0
      zx.edge %in - %a
      zx.edge %a - H - %x
      zx.edge %x - H - %b
      zx.edge %a - H - %b
      zx.edge %b - H - %c
      zx.edge %c - %out
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  auto diagram = *moduleOp->getOps<zx::DiagramOp>().begin();
  ASSERT_TRUE(succeeded(zx::simplifyZX(diagram, 100)));
  ASSERT_TRUE(succeeded(verify(diagram)));
  // X enforces opposite labels, so H[a,b] cancels the initial √2.
  // The equal phases contribute once, giving 1 + 2^-54 half-radians.
  EXPECT_EQ(diagram.getSqrt2Power(), 0);
  EXPECT_EQ(diagram.getScalarPiEighths(), 1);
  auto theta = diagram.getScalarCoefficients().getAs<IntegerAttr>("theta");
  ASSERT_TRUE(theta);
  EXPECT_EQ(theta.getInt(), 1);
  auto exact = llvm::APInt::getOneBitSet(2176, 1074);
  exact.setBit(1020);
  auto literal =
      dyn_cast_if_present<IntegerAttr>(diagram.getScalarRadianOffsetAttr());
  ASSERT_TRUE(literal);
  EXPECT_EQ(literal.getValue(), exact);
  auto edges = diagram.getBody().getOps<zx::EdgeOp>();
  ASSERT_TRUE(llvm::hasSingleElement(edges));
  EXPECT_TRUE((*edges.begin()).getHadamard());
  EXPECT_TRUE(diagram.getBody().getOps<zx::ZSpiderOp>().empty());
}

TEST(ZXSimplify, OppositePhasesOnTheSameParityCancel) {
  MLIRContext context;
  context.loadDialect<zx::ZXDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    zx.diagram params ["theta"] sqrt2_pow 2 {
      %x = zx.z
      %y = zx.z
      %u = zx.z
      %v = zx.z
      %a = zx.z(theta)
      %b = zx.z(-theta)
      %i = zx.input 0
      %j = zx.input 1
      %k = zx.output 0
      %l = zx.output 1
      zx.edge %u - H - %x
      zx.edge %u - H - %y
      zx.edge %u - H - %a
      zx.edge %v - H - %x
      zx.edge %v - H - %y
      zx.edge %v - H - %b
      zx.edge %i - %x
      zx.edge %j - %y
      zx.edge %x - %k
      zx.edge %y - %l
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  auto diagram = *moduleOp->getOps<zx::DiagramOp>().begin();
  ASSERT_TRUE(succeeded(zx::simplifyZX(diagram, 100)));
  ASSERT_TRUE(succeeded(verify(diagram)));
  EXPECT_EQ(diagram.getSqrt2Power(), 0);
  EXPECT_EQ(diagram.getScalarPiEighths(), 0);
  EXPECT_TRUE(diagram.getScalarCoefficients().empty());
  EXPECT_TRUE(diagram.getBody().getOps<zx::ZSpiderOp>().empty());
  auto inputs = diagram.getBody().getOps<zx::InputOp>();
  ASSERT_EQ(llvm::range_size(inputs), 2);
  for (auto input : inputs) {
    auto edge = cast<zx::EdgeOp>(*input.getNode().user_begin());
    EXPECT_FALSE(edge.getHadamard());
    auto end = edge.getLhs() == input.getNode() ? edge.getRhs() : edge.getLhs();
    auto output = end.getDefiningOp<zx::OutputOp>();
    ASSERT_TRUE(output);
    EXPECT_EQ(output.getIndex(), input.getIndex());
  }
}

TEST(ZXSimplify, ComplementaryParitiesContributeOneGlobalPhase) {
  MLIRContext context;
  context.loadDialect<zx::ZXDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    zx.diagram params ["theta"] sqrt2_pow 2 {
      %u = zx.z(pi)
      %v = zx.z
      %a = zx.z(theta)
      %b = zx.z(theta)
      %x = zx.z(pi/4)
      %y = zx.z(pi/4)
      zx.edge %u - H - %x
      zx.edge %u - H - %y
      zx.edge %u - H - %a
      zx.edge %v - H - %x
      zx.edge %v - H - %y
      zx.edge %v - H - %b
    }
    // No pair alone fixes a and b. XOR all three rows to get a xor b = 1.
    zx.diagram params ["theta"] sqrt2_pow 4 {
      %u = zx.z
      %v = zx.z(pi)
      %w = zx.z
      %a = zx.z(theta)
      %b = zx.z(theta)
      %c = zx.z(pi/4)
      %d = zx.z(pi/4)
      %e = zx.z(pi/4)
      %x = zx.z(pi/4)
      %y = zx.z(pi/4)
      zx.edge %u - H - %x
      zx.edge %u - H - %y
      zx.edge %u - H - %c
      zx.edge %u - H - %d
      zx.edge %v - H - %x
      zx.edge %v - H - %y
      zx.edge %v - H - %e
      zx.edge %v - H - %a
      zx.edge %w - H - %c
      zx.edge %w - H - %d
      zx.edge %w - H - %e
      zx.edge %w - H - %b
    }
    // Each pair shares just one bit. Every first XOR grows its target.
    // Adding all four rows leaves a xor b = 1.
    zx.diagram params ["theta"] sqrt2_pow 3 {
      %p = zx.z
      %q = zx.z(pi)
      %r = zx.z
      %s = zx.z
      %a = zx.z(theta)
      %b = zx.z(theta)
      %y = zx.z(pi/4)
      %z = zx.z(pi/4)
      %t = zx.z(pi/4)
      %u = zx.z(pi/4)
      %v = zx.z(pi/4)
      %x = zx.z(pi/4)
      zx.edge %p - H - %x
      zx.edge %p - H - %y
      zx.edge %p - H - %z
      zx.edge %p - H - %a
      zx.edge %q - H - %x
      zx.edge %q - H - %t
      zx.edge %q - H - %u
      zx.edge %q - H - %b
      zx.edge %r - H - %y
      zx.edge %r - H - %t
      zx.edge %r - H - %v
      zx.edge %s - H - %z
      zx.edge %s - H - %u
      zx.edge %s - H - %v
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  for (auto [i, diagram] : llvm::enumerate(moduleOp->getOps<zx::DiagramOp>())) {
    int64_t budget = 100;
    ASSERT_TRUE(
        succeeded(zx::detail::simplifyWithBudget(diagram, budget, {}, true)));
    ASSERT_TRUE(succeeded(verify(diagram)));
    // Exactly one of a and b contributes theta.
    auto theta = diagram.getScalarCoefficients().getAs<IntegerAttr>("theta");
    ASSERT_TRUE(theta);
    EXPECT_EQ(theta.getInt(), 2);
    EXPECT_EQ(diagram.getSqrt2Power(), 0);
    EXPECT_EQ(diagram.getScalarPiEighths(), 0);
    constexpr std::array remaining{2, 6, 8};
    EXPECT_EQ(llvm::range_size(diagram.getBody().getOps<zx::ZSpiderOp>()),
              remaining[i]);
  }
}

TEST(ZXSimplify, ResumesAfterExhaustionAndRetriesOverflow) {
  MLIRContext context;
  context.loadDialect<zx::ZXDialect>();
  auto moduleOp = parseSourceString<ModuleOp>(R"mlir(
    zx.diagram params ["theta"] {
      %z = zx.z
      %a = zx.z(9223372036854775807*theta/2)
      %b = zx.z(theta/2)
      %c = zx.z(-9223372036854775808*theta/2)
      zx.edge %a - %b
      zx.edge %b - %c
    }
    zx.diagram sqrt2_pow -9223372036854775808 {
      %a = zx.z(pi/4)
      %b = zx.z(pi/4)
      zx.edge %a - H - %b
      zx.edge %b - H - %a
      %c = zx.z
    }
  )mlir",
                                              &context);
  ASSERT_TRUE(moduleOp);
  auto diagrams = moduleOp->getOps<zx::DiagramOp>();
  auto diagram = *diagrams.begin();
  std::stop_source stop;
  stop.request_stop();
  int64_t remaining = 10;
  EXPECT_TRUE(failed(
      zx::detail::simplifyWithBudget(diagram, remaining, stop.get_token())));
  EXPECT_EQ(remaining, 10);
  // a + b overflows. Once b + c fuses the remaining sum fits.
  EXPECT_TRUE(failed(zx::simplifyZX(diagram, 2)));
  ASSERT_TRUE(succeeded(verify(diagram)));
  EXPECT_EQ(diagram.getSqrt2Power(), 2);
  EXPECT_TRUE(llvm::hasSingleElement(diagram.getBody().getOps<zx::EdgeOp>()));
  for (auto z : diagram.getBody().getOps<zx::ZSpiderOp>()) {
    auto theta = z.getCoefficients().getAs<IntegerAttr>("theta");
    ASSERT_TRUE(theta);
    EXPECT_NE(theta.getInt(), std::numeric_limits<int64_t>::min());
  }
  ASSERT_TRUE(succeeded(zx::simplifyZX(diagram, 10)));
  ASSERT_TRUE(succeeded(verify(diagram)));
  EXPECT_TRUE(diagram.getBody().getOps().empty());
  EXPECT_EQ(diagram.getSqrt2Power(), 4);
  EXPECT_EQ(diagram.getScalarPiEighths(), 0);
  EXPECT_TRUE(diagram.getScalarCoefficients().empty());

  // Removing the isolated spider makes room to cancel the two H edges.
  auto parallel = *std::next(diagrams.begin());
  ASSERT_TRUE(succeeded(zx::simplifyZX(parallel, 10)));
  EXPECT_TRUE(parallel.getBody().getOps<zx::EdgeOp>().empty());
  EXPECT_EQ(parallel.getSqrt2Power(), std::numeric_limits<int64_t>::min());
}
} // namespace
