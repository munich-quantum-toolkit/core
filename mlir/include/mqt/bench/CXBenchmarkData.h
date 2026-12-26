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
#include "mqt/Compiler/Target.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <vector>

namespace mqt::bench::detail {

/// Target and seeded parameters shared by Hopping and MaxCut.
struct CXBenchmarkData {
  mlir::CompilerTarget target;
  uint64_t seed;
  /// Site ID of each program qubit in the reference circuit.
  std::vector<int64_t> initialLayout;
  double angle;

  /// Validate the tree and draw the layout and interaction angle.
  [[nodiscard]] static llvm::Expected<CXBenchmarkData>
  create(llvm::ArrayRef<mlir::CompilerTarget::Coupling> edges, uint64_t seed);

  /// Minimum for adjacent CX gates, free layouts, and no auxiliary sites.
  [[nodiscard]] CostReference reference() const {
    return {
        .metric = CostMetric::NativeCXCount,
        .minimum = 2 * (target.numSites() - 1),
    };
  }
};

} // namespace mqt::bench::detail
