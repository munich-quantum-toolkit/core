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

#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstddef>
#include <string>

namespace dd {

/// A utility class for storing statistics of a memory manager
struct MemoryManagerStatistics final {

  /// Construct a new Memory Manager Statistics object
  ///
  /// @param entrySize The size of a single entry
  explicit MemoryManagerStatistics(const std::size_t entrySize)
      : entrySize_(entrySize) {}

  /// The size of a single entry
  std::size_t entrySize_;

  [[nodiscard]] double entryMemoryMIB() const;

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

  /// Get the number of available entries from memory chunks
  [[nodiscard]] std::size_t getNumAvailableFromChunks() const noexcept;

  /// Get the total number of available entries
  [[nodiscard]] std::size_t getTotalNumAvailable() const noexcept;

  /// Get an estimate for ratio of used memory
  [[nodiscard]] double getUsageRatio() const noexcept;

  /// Get an estimate of the total allocated memory in MiB
  [[nodiscard]] double getAllocatedMemoryMiB() const noexcept;

  /// Get an estimate of the total used memory in MiB
  [[nodiscard]] double getUsedMemoryMiB() const noexcept;

  /// Get an estimate for the peak used memory in MiB
  [[nodiscard]] double getPeakUsedMemoryMiB() const noexcept;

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
  void reset() noexcept;

  /// Get a JSON-formatted string representation of the statistics
  [[nodiscard]] std::string toString() const;
  /// Write the JSON representation to an output stream.
  friend llvm::raw_ostream& operator<<(llvm::raw_ostream& os,
                                       const MemoryManagerStatistics& stats) {
    return os << stats.toString();
  }
};

} // namespace dd
