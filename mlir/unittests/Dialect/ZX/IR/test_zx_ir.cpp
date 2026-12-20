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

#include "Support/IRVerification.h"

#include "gtest/gtest.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/Passes.h" // IWYU pragma: keep

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

namespace {

using namespace mlir;

TEST(ZXIR, GraphConnectivitySurvivesRoundTripAndGenericCleanup) {
  MLIRContext context;
  context.loadDialect<zx::ZXDialect>();
  constexpr auto source = R"mlir(
    zx.diagram params ["phi", "theta", "pi", "mqt:1", "idle", "true"]
        sqrt2_pow -1 phase(pi/8 - theta/2) {
      %extra = zx.input 1
      %in = zx.input 0
      zx.edge %extra - %b
      zx.edge %in - %a
      %a = zx.z(pi/4 + theta - 2*phi)
      %b = zx.z(theta/2 - 2*phi + pi/8)
      zx.edge %a - H - %b
      zx.edge %a - H - %b
      zx.edge %b - %out
      %out = zx.output 0
      %isolated = zx.z("pi" + "true" - 9223372036854775808*"mqt:1"/2) half_rad -1.0
    }
  )mlir";
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);
  auto diagram = *moduleOp->getOps<zx::DiagramOp>().begin();
  EXPECT_EQ(diagram.getScalarPiEighths(), 1);
  EXPECT_EQ(
      diagram.getScalarCoefficients().getAs<IntegerAttr>("theta").getInt(), -1);
  auto spider = *diagram.getBody().getOps<zx::ZSpiderOp>().begin();
  EXPECT_EQ(spider.getPiEighths(), 2);
  EXPECT_EQ(spider.getCoefficients().getAs<IntegerAttr>("phi").getInt(), -4);

  // The scalar of two rotations needs the exact sum 1 + 2^-54 before halving.
  auto sum = llvm::APInt::getOneBitSet(2176, 1074);
  sum.setBit(1020);
  diagram.setScalarRadianOffsetAttr(
      IntegerAttr::get(IntegerType::get(&context, 2176), sum));

  std::string printed;
  llvm::raw_string_ostream stream(printed);
  moduleOp->print(stream);
  EXPECT_NE(printed.find("zx.z(pi/4 + theta - 2*phi)"), std::string::npos);
  auto roundTripOp = parseSourceString<ModuleOp>(printed, &context);
  ASSERT_TRUE(roundTripOp) << printed;

  PassManager manager(&context);
  manager.addPass(createCSEPass());
  manager.addPass(createCanonicalizerPass());
  ASSERT_TRUE(succeeded(manager.run(*roundTripOp)));
  EXPECT_TRUE(areModulesStructurallyEquivalent(*moduleOp, *roundTripOp));
}

TEST(ZXIR, RejectsInvalidGraphContracts) {
  MLIRContext context;
  context.loadDialect<zx::ZXDialect>();
  std::string diagnostic;
  ScopedDiagnosticHandler handler(
      &context, [&](Diagnostic& message) { diagnostic = message.str(); });
  const auto reject = [&](StringRef source, StringRef reason) {
    SCOPED_TRACE(source.str());
    diagnostic.clear();
    EXPECT_FALSE(parseSourceString<ModuleOp>(source, &context));
    EXPECT_NE(diagnostic.find(reason), std::string::npos) << diagnostic;
  };
  reject(R"(zx.diagram params ["a", "a"] {})", "parameter IDs");
  reject("zx.diagram phase(a) {}", "undeclared parameter");
  reject("zx.diagram { %s = zx.z(a) }", "undeclared parameter");
  reject("zx.diagram { %s = zx.z(a - a) }", "duplicate parameter");
  reject("zx.diagram { %s = zx.z(pi + pi) }", "duplicate pi");
  reject("zx.diagram { %s = zx.z(a/4) }", "not representable");
  reject("zx.diagram { %s = zx.z(pi/16) }", "not representable");
  reject("zx.diagram phase(1152921504606846976*pi) {}", "not representable");
  reject("zx.diagram { %s = zx.z half_rad 0.0 }", "finite and nonzero");
  reject("zx.diagram half_rad 0x7FF0000000000000 {}", "finite and nonzero");
  reject("zx.diagram half_rad 0 : i2176 {}", "nonzero");
  reject(R"mlir(zx.diagram params ["a"] {
    %s = "zx.z"() <{pi_eighths = 0 : si64, coefficients = {a = "bad"}}> : () -> !zx.node
  })mlir",
         "nonzero i64 coefficients");
  reject("zx.diagram { %i = zx.input 0 zx.edge %i - %i }", "exactly one wire");
  reject("zx.diagram { %a = zx.input 0 %b = zx.input 0 zx.edge %a - %b }",
         "distinct");
  reject("zx.diagram { %a = zx.output 1 %b = zx.input 0 zx.edge %a - %b }",
         "consecutive");
  reject("zx.diagram { builtin.module {} }", "not permitted");
}

} // namespace
