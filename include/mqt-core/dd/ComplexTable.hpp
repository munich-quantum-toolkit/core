/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file ComplexTable.hpp
/// Unique table for canonical decision-diagram complex numbers.

#pragma once

#include "dd/Complex.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/FilteredBucket.hpp"
#include "dd/MemoryManager.hpp"
#include "dd/statistics/TableStatistics.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace dd {

/// Canonical complex numbers with stable addresses and absolute-tolerance
/// lookup.
///
/// Parts within tolerance of 0, 1/sqrt(2), or 1 in magnitude become exactly
/// these values. Numbers whose parts are all such values use the static
/// entries. The table stores every other magnitude pair (|r|, |i|) once.
/// Square cells of a two-dimensional grid partition the pairs without
/// rounding stored values. Lookup returns the stored pair nearest in the
/// maximum norm within tolerance, preferring the lexicographically smaller
/// pair on a tie. A snapped part only matches exactly. The global tolerance
/// must be positive and normal.
class ComplexTable {
  /// Initial power-of-two bucket count.
  static constexpr std::size_t NBUCKET = 16384U;
  static constexpr std::size_t MAX_BUCKETS = 4194304U;

  /// The initial garbage collection limit.
  ///
  /// The initial garbage collection limit is the number of entries that
  /// must be present in the table before garbage collection is triggered.
  /// Increasing this number reduces the number of garbage collections, but
  /// increases the memory usage.
  static constexpr std::size_t INITIAL_GC_LIMIT = 32768U;

public:
  /// Create an empty table.
  ///
  /// @param initialGCLim The initial garbage collection limit.
  explicit ComplexTable(size_t initialGCLim = INITIAL_GC_LIMIT);

  /// Get entry and bucket statistics for both indexes.
  [[nodiscard]] const auto& getStats() const noexcept { return stats; }

  /// Look up a complex number and insert it if no stored number is close.
  ///
  /// @param re The real part.
  /// @param im The imaginary part.
  /// @return The canonical number.
  [[nodiscard]] Complex lookup(fp re, fp im);

  /// Preserve a matrix root's range while retaining nonzero constant priority.
  ///
  /// Parts that are not within tolerance of 1/sqrt(2) or 1 in magnitude keep
  /// their exact value, even if they are below the tolerance. A separate
  /// exact index holds these numbers, so they cannot become representatives
  /// in the ordinary absolute-tolerance table.
  [[nodiscard]] Complex lookupRoot(fp re, fp im);

  /// Check whether the table possibly needs garbage collection.
  ///
  /// @returns Whether the number of entries in the table has reached the
  /// garbage collection limit.
  [[nodiscard]] bool possiblyNeedsCollection() const noexcept;

  /// Perform garbage collection.
  ///
  /// If collection is forced or the limit is reached, remove all unmarked
  /// entries and clear the marks of the kept entries. Based on how many
  /// entries remain, the garbage collection limit is adjusted.
  /// @param force Whether to force garbage collection.
  /// @returns The number of removed entries.
  std::size_t garbageCollect(bool force = false) noexcept;

  /// Discard all weights and reset their storage. Keep bucket capacities.
  void clear() noexcept;

private:
  using Bucket = FilteredBucket<ComplexEntry>;
  using Table = std::vector<Bucket>;

  /// Only the collection mark changes while a root is in the set.
  struct Root {
    mutable ComplexEntry entry;
    bool operator==(const Root& other) const noexcept {
      return entry.re == other.entry.re && entry.im == other.entry.im;
    }
  };
  struct RootHash {
    size_t operator()(const Root& root) const noexcept {
      return root.entry.hash;
    }
  };

  MemoryManager memoryManager = MemoryManager::create<ComplexEntry>();
  Table table = Table(NBUCKET);
  /// Set elements keep their addresses across rehashes.
  std::unordered_set<Root, RootHash> exactRoots;

  /// A power-of-two cell width between eight and sixteen times the tolerance
  /// keeps each tolerance interval within the central and one adjacent cell.
  int cellExponent = -1074;
  fp cellWidth = 0.;
  fp indexedTolerance = -1.;

  /// A collection of statistics
  TableStatistics stats{};

  /// The initial garbage collection limit
  std::size_t initialGCLimit;
  /// The current garbage collection limit
  std::size_t gcLimit = initialGCLimit;

  template <bool RootWeight> Complex lookupImpl(fp re, fp im);
  /// Lower endpoint of the tolerance cell containing a non-negative value.
  [[nodiscard]] fp cell(fp val) const noexcept;
  [[nodiscard]] size_t cellHash(const ComplexEntry& entry) const noexcept {
    return ComplexEntry::hashOf(cell(entry.re), cell(entry.im));
  }
  [[nodiscard]] Bucket& bucket(std::uint64_t hash) noexcept {
    return table[hash & (table.size() - 1U)];
  }
  /// Link @p entry in front of the bucket of its cell hash and clear its mark.
  void link(ComplexEntry& entry, std::uint64_t hash) noexcept {
    entry.LLBase::setNext(bucket(hash).push(&entry, Bucket::filterBit(hash)));
  }
  void rehash(std::size_t size);
  void updateTolerance();

  /// Find or insert the nearest pair of non-negative magnitudes.
  ///
  /// @param re The magnitude of the real part.
  /// @param im The magnitude of the imaginary part.
  /// @param exactRe Whether the real part only matches exactly.
  /// @param exactIm Whether the imaginary part only matches exactly.
  [[nodiscard]] ComplexEntry* findOrInsert(fp re, fp im, bool exactRe,
                                           bool exactIm);
};
} // namespace dd
