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

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <system_error>

namespace mqt::bench {

/// Cost of a correct implementation under the benchmark's transformation rules.
enum class CostMetric : uint8_t { InsertedSwaps, NativeCXCount };

/// Distance from the minimum cost for a verified implementation.
///
/// The implementation and optional baseline must satisfy the same target
/// and transformation rules as the reference.
struct CostEvaluation {
  /// Number of operations above the minimum.
  size_t excess;
  /// Fraction of the gap between the baseline and the minimum that was closed.
  ///
  /// This is `(baseline - cost) / (baseline - minimum)`. A negative value
  /// indicates a regression. The fraction is absent when the baseline is
  /// omitted or already optimal.
  std::optional<double> fractionClosed;
};

/// An exact minimum under the benchmark's target and cost model.
struct CostReference {
  CostMetric metric;
  size_t minimum;

  /// Score a verified cost against the minimum.
  ///
  /// Return an error if the cost or the optional baseline is below the minimum.
  [[nodiscard]] llvm::Expected<CostEvaluation>
  evaluate(size_t cost, std::optional<size_t> baseline = std::nullopt) const {
    if (cost < minimum || (baseline && *baseline < minimum)) {
      return llvm::createStringError(
          std::errc::invalid_argument,
          "Cost and baseline must be at least the reference minimum");
    }
    CostEvaluation result{
        .excess = cost - minimum,
        .fractionClosed = std::nullopt,
    };
    if (baseline && *baseline > minimum) {
      const double saved = cost <= *baseline
                               ? static_cast<double>(*baseline - cost)
                               : -static_cast<double>(cost - *baseline);
      result.fractionClosed = saved / static_cast<double>(*baseline - minimum);
    }
    return result;
  }
};

} // namespace mqt::bench
