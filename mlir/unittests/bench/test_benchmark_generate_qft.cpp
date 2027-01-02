/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QFT.hpp"
#include "mqt/bench/Generate.h"

#include "PortableExecution.h"
#include "TestUtils.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <cmath>

namespace mqt::bench {

using namespace mlir;

TEST(GenerateProgramTest, KeepsLargeQFTStructured) {
  for (const auto method : {QFTMethod::Standard, QFTMethod::Semiclassical}) {
    SCOPED_TRACE(static_cast<int>(method));
    auto program = generate(llvm::cantFail(QFT::create(
        {.frequency = test::alternatingBits(1025), .method = method})));
    ASSERT_TRUE(mlir::succeeded(program));
    EXPECT_LT(test::countOperations(program->module()), 100U);
    program->module().walk([&](arith::ConstantOp op) {
      if (const auto value = dyn_cast<FloatAttr>(op.getValue())) {
        EXPECT_TRUE(std::isfinite(value.getValueAsDouble()));
      }
    });
  }
}

TEST(GenerateProgramTest, SamplesQFTAgainstReference) {
  for (const auto method : {QFTMethod::Standard, QFTMethod::Semiclassical}) {
    SCOPED_TRACE(static_cast<int>(method));
    const auto benchmark =
        llvm::cantFail(QFT::create({.frequency = "01011", .method = method}));
    test::expectSamplingMatchesReference(benchmark);
    test::expectPortableExecution(benchmark, 2048);
    test::expectOpenQASMRoundTrip(benchmark, 2048);
    test::expectSamplingMatchesReference(
        llvm::cantFail(QFT::create({.frequency = "10110", .method = method})));
  }
}

} // namespace mqt::bench
