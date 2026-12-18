/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "VerificationTest.h"

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/Utils/Verification.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace mqt::test {

static mlir::func::FuncOp entry(mlir::ModuleOp module) {
  if (auto function = mlir::mqt::getEntryPoint(module)) {
    return function;
  }
  auto functions = module.getOps<mlir::func::FuncOp>();
  return llvm::hasSingleElement(functions) ? *functions.begin() : nullptr;
}

void expectFullUnitaryEqual(mlir::ModuleOp expected, mlir::ModuleOp actual,
                            size_t numQubits, double tolerance) {
  const auto result = mlir::qco::verify(entry(expected), entry(actual),
                                        {.limits = {.maxQubits = numQubits}});
  ASSERT_TRUE(mlir::succeeded(result));
  ASSERT_EQ(result->verdict, mlir::qco::VerificationVerdict::Equivalent);
  ASSERT_TRUE(result->distance);
  // Undo the normalization so the norm bounds every matrix entry.
  EXPECT_LE(*result->distance * std::exp2(0.5 * static_cast<double>(numQubits)),
            tolerance);
}

void expectStaticUnitaryEqual(mlir::ModuleOp expected, mlir::ModuleOp actual,
                              size_t numQubits, double tolerance) {
  // These tests start on physical sites and bypass placement. Preserve
  // their input width even when a rewrite removes the last gate on a site.
  mlir::OwningOpRef<mlir::ModuleOp> before(expected.clone());
  mlir::OwningOpRef<mlir::ModuleOp> after(actual.clone());
  for (auto module : {*before, *after}) {
    if (!module->hasAttr(mlir::mqt::kLayoutAttr)) {
      auto layout =
          mlir::mqt::getCircuitLayout(module, static_cast<int64_t>(numQubits));
      ASSERT_TRUE(mlir::succeeded(layout));
      layout->sites = layout->initial;
      module->setAttr(mlir::mqt::kLayoutAttr,
                      layout->toAttr(module.getContext()));
    }
  }
  expectFullUnitaryEqual(*before, *after, numQubits, tolerance);
}

} // namespace mqt::test
