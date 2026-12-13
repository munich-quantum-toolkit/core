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

#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstddef>
#include <string>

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
  void reset() noexcept;

  /// Get the hit ratio of the table.
  ///
  /// The hit ratio is the ratio of lookups that were successful.
  /// @returns The hit ratio of the table.
  [[nodiscard]] double hitRatio() const noexcept;

  /// Get the collision ratio of the table.
  ///
  /// A collision occurs when the hash function maps two different
  /// entries to the same bucket. The collision ratio is the ratio of lookups
  /// that resulted in a collision.
  /// @returns The collision ratio of the table.
  [[nodiscard]] double colRatio() const noexcept;

  /// Get the load factor of the table.
  ///
  /// The load factor is the ratio of entries to buckets.
  /// @return The load factor of the table.
  [[nodiscard]] double loadFactor() const noexcept;

  /// Convert the entry size to MiB
  [[nodiscard]] double getEntrySizeMiB() const noexcept;

  /// Estimate memory for the configured bucket capacity in MiB. Lazy compute
  /// tables may not have allocated their buckets yet.
  [[nodiscard]] double getMemoryMiB() const noexcept;

  /// Get a JSON-formatted string representation of the statistics
  [[nodiscard]] std::string toString() const;
  /// Write the JSON representation to an output stream.
  friend llvm::raw_ostream& operator<<(llvm::raw_ostream& os,
                                       const TableStatistics& stats) {
    return os << stats.toString();
  }
};

} // namespace dd
