/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/CostEvaluation.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

namespace mqt::bench {

TEST(CostEvaluationTest, ComparesVerifiedCostsWithMinimum) {
  constexpr CostReference ref{
      .metric = CostMetric::NativeCXCount,
      .minimum = 2,
  };
  EXPECT_EQ(llvm::cantFail(ref.evaluate(3)).excess, 1U);
  EXPECT_FALSE(llvm::cantFail(ref.evaluate(2)).fractionClosed);
  EXPECT_FALSE(llvm::cantFail(ref.evaluate(3, 2)).fractionClosed);
  EXPECT_EQ(llvm::cantFail(ref.evaluate(2, 4)).fractionClosed, 1.);
  EXPECT_EQ(llvm::cantFail(ref.evaluate(3, 4)).fractionClosed, 0.5);
  EXPECT_EQ(llvm::cantFail(ref.evaluate(5, 4)).fractionClosed, -0.5);
  auto belowMinimum = ref.evaluate(1);
  EXPECT_FALSE(belowMinimum);
  llvm::consumeError(belowMinimum.takeError());
  auto invalid = ref.evaluate(2, 1);
  EXPECT_FALSE(invalid);
  llvm::consumeError(invalid.takeError());
}

} // namespace mqt::bench
