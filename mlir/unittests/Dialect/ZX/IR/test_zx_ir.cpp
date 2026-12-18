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

#include "Support/IRVerification.h"

#include "gtest/gtest.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/Passes.h" // IWYU pragma: keep

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

namespace {

using namespace mlir;

TEST(ZXIR, GraphConnectivitySurvivesRoundTripAndGenericCleanup) {
  MLIRContext context;
  context.loadDialect<zx::ZXDialect>();
  constexpr auto source = R"mlir(
    zx.diagram {
      %extra = zx.input 1
      %in = zx.input 0
      zx.edge %extra, %b
      zx.edge %in, %a
      %a = zx.spider [0, 1]
      %b = zx.spider [0, 1]
      zx.edge %a, %b hadamard
      zx.edge %a, %b hadamard
      zx.edge %b, %out
      %out = zx.output 0
      %isolated = zx.spider [4, 1] {radian_offset = -1 : i2176}
    } {signature = ["angle-id"], scalar_phase = array<i64: 1, -1>,
       sqrt2_power = -1 : si64, scalar_radian_offset = 1 : i2176}
  )mlir";
  auto moduleOp = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(moduleOp);

  std::string printed;
  llvm::raw_string_ostream stream(printed);
  moduleOp->print(stream);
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
  const auto reject = [&](StringRef body, StringRef reason,
                          StringRef attrs =
                              "signature = [], scalar_phase = array<i64: 0>") {
    const auto source =
        ("zx.diagram {" + body + "} {" + attrs + ", sqrt2_power = 0 : si64}")
            .str();
    SCOPED_TRACE(source);
    diagnostic.clear();
    EXPECT_FALSE(parseSourceString<ModuleOp>(source, &context));
    EXPECT_NE(diagnostic.find(reason), std::string::npos) << diagnostic;
  };
  reject("", "parameter IDs",
         R"(signature = ["a", "a"], scalar_phase = array<i64: 0, 0, 0>)");
  reject("", "scalar phase size",
         R"(signature = ["a"], scalar_phase = array<i64: 0>)");
  reject("%s = zx.spider [0, 1]", "phase size");
  reject("%s = zx.spider [0] {radian_offset = 0 : i2176}", "nonzero");
  reject("%i = zx.input 0 zx.edge %i, %i", "exactly one wire");
  reject("%a = zx.input 0 %b = zx.input 0 zx.edge %a, %b", "distinct");
  reject("%a = zx.output 1 %b = zx.input 0 zx.edge %a, %b", "consecutive");
  reject("builtin.module {}", "not permitted");
}

} // namespace
