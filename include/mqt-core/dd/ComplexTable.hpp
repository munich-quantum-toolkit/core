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
#include "dd/LinkedListBase.hpp"
#include "dd/MemoryManager.hpp"
#include "dd/statistics/TableStatistics.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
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
  // Start small for packages that only need exact weights at matrix roots.
  static constexpr size_t ROOT_BUCKETS = 64U;
  static constexpr size_t NBUCKET = 8192U;
  static constexpr std::size_t MAX_BUCKETS = 4194304U;

  /// Minimum number of new weights between collections.
  static constexpr std::size_t INITIAL_GC_LIMIT = 16384U;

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
  /// in the ordinary absolute-tolerance table. Disable @p roundConstants to
  /// preserve values near the nonzero special constants as well.
  [[nodiscard]] Complex lookupRoot(fp re, fp im, bool roundConstants = true);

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
  // Keep the two sets of representatives separate, with stable addresses
  // across growth and a linear sweep over each set.
  struct Index {
    explicit Index(bool isExact)
        : exact(isExact), buckets(isExact ? ROOT_BUCKETS : NBUCKET),
          memory(MemoryManager::create<ComplexEntry>(
              isExact ? ROOT_BUCKETS
                      : MemoryManager::INITIAL_ALLOCATION_SIZE)) {}

    bool exact;
    std::vector<Bucket> buckets;
    MemoryManager memory;

    [[nodiscard]] Bucket& bucket(uint64_t hash) noexcept {
      return buckets[hash & (buckets.size() - 1U)];
    }
    [[nodiscard]] ComplexEntry* first(uint64_t hash) noexcept {
      const auto& chain = bucket(hash);
      return chain.mayContain(Bucket::filterBit(hash)) ? chain.head() : nullptr;
    }
    void link(ComplexEntry& entry, uint64_t hash) noexcept {
      entry.LLBase::setNext(bucket(hash).push(&entry, Bucket::filterBit(hash)));
    }
  };

  std::optional<Index> cells;
  std::optional<Index> roots;

  // Power-of-two scaling preserves cell boundaries exactly.
  fp inverseWidth = 0.;
  fp cellWidth = 0.;
  fp indexedTolerance = -1.;

  /// A collection of statistics
  TableStatistics stats{};

  /// The initial garbage collection limit
  std::size_t initialGCLimit;
  /// The current garbage collection limit
  std::size_t gcLimit = initialGCLimit;

  template <bool RootWeight> Complex lookupImpl(fp re, fp im, fp eps);
  /// Lower endpoint of the tolerance cell containing a non-negative value.
  [[nodiscard]] fp cell(fp val) const noexcept;
  [[nodiscard]] static size_t cellHash(fp re, fp im) noexcept {
    return murmur64(ComplexEntry::keyOf(re, im));
  }
  [[nodiscard]] size_t entryHash(const ComplexEntry& entry,
                                 bool exact) const noexcept {
    return exact ? cellHash(entry.re, entry.im)
                 : cellHash(cell(entry.re), cell(entry.im));
  }
  ComplexEntry* insert(Index& index, fp re, fp im, uint64_t key) {
    const auto size = index.buckets.size();
    if (index.memory.getStats().numUsed >= Bucket::MAX_LOAD * size &&
        size < MAX_BUCKETS) {
      rehash(index, 2 * size);
    }
    auto* entry = index.memory.get<ComplexEntry>();
    *entry = ComplexEntry{re, im};
    ++stats.numEntries;
    index.link(*entry, key);
    return entry;
  }

  void rehash(Index& index, size_t size);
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
