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

#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QCO/Utils/Verification.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iterator>

namespace mqt::test {

static mlir::func::FuncOp entry(mlir::ModuleOp moduleOp) {
  auto functions = moduleOp.getOps<mlir::func::FuncOp>();
  return llvm::hasSingleElement(functions) ? *functions.begin()
                                           : mlir::mqt::getEntryPoint(moduleOp);
}

void expectFullUnitaryEqual(mlir::ModuleOp expected, mlir::ModuleOp actual,
                            size_t numQubits) {
  // The tighter entrywise check below needs the uncompressed full distance.
  const auto result = mlir::qco::verify(
      entry(expected), entry(actual),
      {
          .limits = {.maxQubits = numQubits},
          .method = mlir::qco::VerificationMethod::Construction,
      });
  ASSERT_TRUE(mlir::succeeded(result));
  ASSERT_EQ(result->verdict, mlir::qco::VerificationVerdict::Equivalent);
  ASSERT_TRUE(result->distance);
  // A single bad column must not disappear in the normalized distance.
  const double sqrtDimension = std::exp2(0.5 * static_cast<double>(numQubits));
  EXPECT_LE(*result->distance * sqrtDimension, 1e-12);
}

// Compare each nonzero entry against its counterpart. Check both directions
// so an extra entry on either side fails, and skip common leading identities.
static void expectEntriesNear(dd::MatrixDD a, dd::MatrixDD b,
                              double tolerance) {
  const auto width = std::max(a.minWidth(), b.minWidth());
  llvm::cantFail(dd::traverseMatrix(
      a, 1., 0, 0,
      [&](size_t row, size_t col, std::complex<double> value) {
        const auto other =
            llvm::cantFail(dd::getValueByIndex(b, width, row, col));
        EXPECT_LE(std::abs(value - other), tolerance)
            << "entry (" << row << ", " << col << ")";
      },
      width));
}

void expectStaticUnitaryEqual(mlir::ModuleOp expected, mlir::ModuleOp actual,
                              size_t numQubits, double tolerance,
                              AngleSets angles) {
  auto lhs = entry(expected);
  auto rhs = entry(actual);
  for (auto func : {lhs, rhs}) {
    ASSERT_TRUE(func);
    auto moduleOp = func->getParentOfType<mlir::ModuleOp>();
    ASSERT_FALSE(moduleOp->hasAttr(mlir::mqt::kLayoutAttr));
    ASSERT_FALSE(moduleOp->hasAttr(mlir::mqt::kSourceQubitCountAttr));
    ASSERT_TRUE(mlir::succeeded(mlir::verify(moduleOp)));
    ASSERT_TRUE(mlir::succeeded(mlir::qco::verifyLinearity(moduleOp)));
    ASSERT_EQ(func.getNumResults(), 0U);
    ASSERT_TRUE(func.getOps<mlir::qco::AllocOp>().empty());
    ASSERT_TRUE(func.getOps<mlir::qtensor::AllocOp>().empty());
  }
  auto package = llvm::cantFail(
      dd::Package::create(numQubits, {.exactMatrixWeights = true}));
  ASSERT_FALSE(std::empty(angles));
  for (auto values : angles) {
    SCOPED_TRACE(testing::PrintToString(values));
    if (!std::empty(values)) {
      ASSERT_EQ(lhs.getNumArguments(), values.size());
      ASSERT_EQ(rhs.getNumArguments(), values.size());
    }
    const auto build = [&](mlir::func::FuncOp func) {
      mlir::qco::DDArgumentBindings bindings;
      for (auto [argument, angle] : llvm::zip(func.getArguments(), values)) {
        bindings[argument] =
            mlir::Builder(func.getContext()).getF64FloatAttr(angle);
      }
      return mlir::qco::buildFunctionality(func, *package, bindings,
                                           {.maxQubits = numQubits});
    };
    const auto left = build(lhs);
    ASSERT_TRUE(mlir::succeeded(left));
    const auto right = build(rhs);
    ASSERT_TRUE(mlir::succeeded(right));
    // Edge equality uses the DD tolerance, which can hide a phase error.
    if (left->p != right->p || left->w != right->w) {
      expectEntriesNear(*left, *right, tolerance);
      expectEntriesNear(*right, *left, tolerance);
    }
    package->decRef(*left);
    package->decRef(*right);
  }
}

} // namespace mqt::test
