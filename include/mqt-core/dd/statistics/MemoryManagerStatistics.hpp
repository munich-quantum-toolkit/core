/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file MemoryManagerStatistics.hpp
/// Memory-manager statistics for decision-diagram packages.

#pragma once

#include <algorithm>
#include <cstddef>

namespace dd {

/// A utility class for storing statistics of a memory manager
struct MemoryManagerStatistics final {
  /// The number of allocations performed
  std::size_t numAllocations = 0U;
  /// The number of allocated entries
  std::size_t numAllocated = 0U;
  /// The number of entries currently in use
  std::size_t numUsed = 0U;
  /// The number of entries currently available for reuse
  std::size_t numAvailableForReuse = 0U;
  /// The peak number of entries in use
  std::size_t peakNumUsed = 0U;
  /// The peak number of entries available for reuse
  std::size_t peakNumAvailableForReuse = 0U;

  /// Track newly used entries (from chunks)
  void trackUsedEntries(const std::size_t numEntries = 1U) noexcept {
    numUsed += numEntries;
    peakNumUsed = std::max(peakNumUsed, numUsed);
  }

  /// Track reused entries (from available list)
  void trackReusedEntries(const std::size_t numEntries = 1U) noexcept {
    numUsed += numEntries;
    peakNumUsed = std::max(peakNumUsed, numUsed);
    numAvailableForReuse -= numEntries;
  }

  /// Track a new available entry for reuse
  void trackReturnedEntry() noexcept {
    ++numAvailableForReuse;
    peakNumAvailableForReuse =
        std::max(peakNumAvailableForReuse, numAvailableForReuse);
    --numUsed;
  }

  /// Reset all statistics (except for the peak values)
  void reset() noexcept {
    numAllocations = 0U;
    numAllocated = 0U;
    numUsed = 0U;
    numAvailableForReuse = 0U;
  }
};

} // namespace dd
