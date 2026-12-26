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
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace mqt::bench {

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
