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
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace mqt::bench {

/// Cost of a correct implementation under the benchmark's transformation rules.
enum class CostMetric : uint8_t { InsertedSwaps, NativeCX };

/// Distance from a known minimum. A negative fraction denotes a regression.
struct CostEvaluation {
  size_t excess;
  /// Absent if the baseline is omitted or already optimal.
  std::optional<double> fractionClosed;
};

/// An exact minimum under the benchmark's target and cost model.
struct CostReference {
  CostMetric metric;
  size_t minimum;

  /// Score a verified cost. A value below the minimum violates the model.
  [[nodiscard]] llvm::Expected<CostEvaluation>
  evaluate(size_t cost, std::optional<size_t> baseline = std::nullopt) const {
    if (cost < minimum || (baseline && *baseline < minimum)) {
      return llvm::createStringError(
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

/// Describes one logical classical output register.
struct Output {
  /// Register name used by generated programs and manifests.
  std::string name;
  /// Number of bits, encoded as `width - 1` through `0` in outcome strings.
  size_t width;

  friend bool operator==(const Output&, const Output&) = default;
};

/// Check that a logical outcome is binary and has the requested width.
///
/// Diagnostics refer to the checked value by `name`.
[[nodiscard]] inline llvm::Error validateOutcome(std::string_view outcome,
                                                 size_t width,
                                                 const char* name = "outcome") {
  if (outcome.size() != width) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "%s width does not match the benchmark output", name);
  }
  for (const char bit : outcome) {
    if (bit != '0' && bit != '1') {
      return llvm::createStringError(std::errc::invalid_argument,
                                     "%s must contain only '0' and '1'", name);
    }
  }
  return llvm::Error::success();
}

using Counts = std::map<std::string, size_t>;

/// Comparison of sampled counts with a benchmark's ideal reference.
struct Evaluation {
  /// Total number of evaluated shots.
  size_t shots = 0;
  /// Total variation distance.
  ///
  /// Zero is an exact match.
  double totalVariationDistance = 0.;
  /// Squared Hellinger fidelity.
  ///
  /// One is an exact match.
  double squaredHellingerFidelity = 0.;
  /// Observed success probability when the benchmark defines success.
  std::optional<double> successProbability;
};

} // namespace mqt::bench
