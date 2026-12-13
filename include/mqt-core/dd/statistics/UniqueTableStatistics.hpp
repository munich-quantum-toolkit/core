/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file UniqueTableStatistics.hpp
/// Statistics for decision-diagram unique tables.

#pragma once

#include "dd/statistics/TableStatistics.hpp"

#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <string>

namespace dd {
/// A class for storing statistics of a unique table
struct UniqueTableStatistics : TableStatistics {
  /// The number of garbage collection runs
  std::size_t gcRuns = 0U;

  /// Reset all statistics (except for the peak values)
  void reset() noexcept;

  /// Get a JSON-formatted string representation of the statistics
  [[nodiscard]] std::string toString() const;
  /// Write the JSON representation to an output stream.
  friend llvm::raw_ostream& operator<<(llvm::raw_ostream& os,
                                       const UniqueTableStatistics& stats) {
    return os << stats.toString();
  }
};

} // namespace dd
