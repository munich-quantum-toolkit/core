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

#include "bench/CostEvaluation.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace mqt::bench {

/// A native circuit and a minimum-SWAP route on its placement target.
struct RoutingBenchmark {
  mlir::QCProgram program;
  mlir::CompilerTarget target;
  int64_t depth;
  uint64_t seed;
  /// Target site ID for each program qubit in register order.
  std::vector<int64_t> initialLayout;
  /// Each entry gives the number of preceding source gates and two site IDs.
  std::vector<std::tuple<size_t, int64_t, int64_t>> swaps;

  [[nodiscard]] CostReference reference() const {
    return {.metric = CostMetric::InsertedSwaps, .minimum = swaps.size()};
  }
};

/// Generate a circuit of unit-gate depth `depth` with a known routing cost.
///
/// Minimize adjacent SWAP insertions with free initial and final layouts,
/// preserving every gate and the order on each wire. A positive cost requires
/// a triangle-free placement graph and six layers per requested SWAP.
/// With zero insertions the layout also attains minimum depth in this model.
/// Neither bound applies after resynthesis.
[[nodiscard]] llvm::Expected<RoutingBenchmark>
generateRoutingBenchmark(const mlir::CompilerTarget& target, int64_t depth,
                         uint64_t seed = 10, int64_t swaps = 0);

} // namespace mqt::bench
