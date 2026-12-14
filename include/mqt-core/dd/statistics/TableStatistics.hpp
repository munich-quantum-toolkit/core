/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file TableStatistics.hpp
/// Statistics for decision-diagram lookup tables.

#pragma once

#include <algorithm>
#include <cstddef>

namespace dd {

/// A utility class for storing statistics of a table
struct TableStatistics {
  /// The size of a single entry
  std::size_t entrySize = 0U;
  /// The number of buckets in the table
  std::size_t numBuckets = 0U;
  /// The number of entries in the table
  std::size_t numEntries = 0U;
  /// The peak number of entries in the table
  std::size_t peakNumEntries = 0U;

  /// The number of collisions
  std::size_t collisions = 0U;
  /// The number of successful lookups
  std::size_t hits = 0U;
  /// The number of lookups
  std::size_t lookups = 0U;
  /// The number of inserts
  std::size_t inserts = 0U;

  /// Track a new insert
  void trackInsert() noexcept {
    ++inserts;
    ++numEntries;
    peakNumEntries = std::max(peakNumEntries, numEntries);
  }

  /// Reset all statistics (except for peak values)
  void reset() noexcept { numEntries = 0U; }
};

} // namespace dd
