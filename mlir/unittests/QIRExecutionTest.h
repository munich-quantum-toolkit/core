/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "dd/Package.hpp"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QIR/Execution/JIT/Session.h"
#include "mqt/Dialect/QIR/Execution/Runtime/Runtime.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cmath>
#include <cstddef>
#include <map>
#include <string>

namespace mqt::test {

/// Expect executed QIR to reproduce the outcome distribution of a QCO program.
///
/// Both simulators use fixed seeds, so the comparison is deterministic. The
/// tolerance bounds the difference of each outcome's relative frequency.
inline void expectQIRCountsMatchQCO(llvm::StringRef llvmIR,
                                    mlir::func::FuncOp oracle,
                                    size_t shots = 4096,
                                    double tolerance = 0.05) {
  auto session = ::qir::JitSession::create(
      llvmIR, "qir-counts", ::qir::Execution::Sampling, 42, nullptr);
  ASSERT_TRUE(static_cast<bool>(session))
      << llvm::toString(session.takeError());
  std::map<std::string, size_t> counts;
  auto exitCode = (*session)->sampleCounts(shots, counts);
  ASSERT_TRUE(static_cast<bool>(exitCode))
      << llvm::toString(exitCode.takeError());
  EXPECT_EQ(*exitCode, 0);
  const auto expected = mlir::qco::sample(oracle, shots, 42);
  ASSERT_TRUE(mlir::succeeded(expected));
  // QIR records results in program order; DD strings put the first on the
  // right.
  std::map<std::string, double> difference;
  for (const auto& [outcome, count] : counts) {
    difference[std::string(outcome.rbegin(), outcome.rend())] +=
        static_cast<double>(count);
  }
  for (const auto& [outcome, count] : *expected) {
    difference[outcome] -= static_cast<double>(count);
  }
  for (const auto& [outcome, delta] : difference) {
    EXPECT_LE(std::abs(delta) / static_cast<double>(shots), tolerance)
        << "outcome " << outcome;
  }
}

/// Expect executed QIR to leave the terminal statevector of a QCO program.
///
/// The overlap of the two states must be one. This checks amplitudes, wire
/// order, and global phase without expanding the states.
inline void expectQIRStateMatchesQCO(llvm::StringRef llvmIR,
                                     mlir::func::FuncOp oracle) {
  auto session = ::qir::JitSession::create(
      llvmIR, "qir-state", ::qir::Execution::StateExtraction, 42, nullptr);
  ASSERT_TRUE(static_cast<bool>(session))
      << llvm::toString(session.takeError());
  auto exitCode = (*session)->run();
  ASSERT_TRUE(static_cast<bool>(exitCode))
      << llvm::toString(exitCode.takeError());
  EXPECT_EQ(*exitCode, 0);
  auto state = (*session)->runtime().takeState();
  ASSERT_TRUE(static_cast<bool>(state)) << llvm::toString(state.takeError());
  auto& dd = *state->dd;
  const auto expected = mlir::qco::simulateStatevector(oracle, dd);
  ASSERT_TRUE(mlir::succeeded(expected));
  const auto overlap = dd.innerProduct(*expected, state->edge);
  EXPECT_NEAR(overlap.r, 1., 1e-9);
  EXPECT_NEAR(overlap.i, 0., 1e-9);
  dd.decRef(*expected);
  dd.decRef(state->edge);
}

} // namespace mqt::test
