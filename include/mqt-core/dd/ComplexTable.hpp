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
#include <functional>
#include <unordered_map>
#include <utility>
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
  /// @param manager The memory manager to use for allocating new entries.
  /// @param initialGCLim The initial garbage collection limit.
  explicit ComplexTable(MemoryManager& manager,
                        std::size_t initialGCLim = INITIAL_GC_LIMIT);

  /// Ordinary absolute-tolerance bucket heads; growth and tolerance changes
  /// invalidate bucket iterators and reorder chains.
  ///
  /// Entry addresses survive until collection or reset.
  [[nodiscard]] const auto& getTable() const noexcept { return table; }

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

  /// Clear the table.
  ///
  /// Discards bucket heads and matrix root weights, and resets counters and
  /// the collection limit. Entry storage remains owned by the memory manager.
  void clear() noexcept;

private:
  using Bucket = FilteredBucket<ComplexEntry>;
  using Table = std::vector<Bucket>;

  struct PairHash {
    std::size_t operator()(const std::pair<fp, fp>& p) const noexcept {
      return ComplexEntry::hashOf(p.first, p.second);
    }
  };

  /// Intrusive bucket chains; rehashing preserves entry addresses and flags.
  Table table = Table(NBUCKET);
  /// Matrix root weights, stored by value outside the memory manager.
  ///
  /// Exact keys keep lookup independent of tolerance and avoid tiny-value
  /// chains.
  std::unordered_map<std::pair<fp, fp>, ComplexEntry, PairHash> exactRoots;

  /// A power-of-two cell width between eight and sixteen times the tolerance
  /// keeps each tolerance interval within the central and one adjacent cell.
  int cellExponent = -1074;
  fp cellWidth = 0.;
  fp indexedTolerance = -1.;

  /// A pointer to the memory manager for the entries stored in the table.
  MemoryManager* memoryManager{};

  /// A collection of statistics
  TableStatistics stats{};

  /// The initial garbage collection limit
  std::size_t initialGCLimit;
  /// The current garbage collection limit
  std::size_t gcLimit = initialGCLimit;

  /// Return the tolerance cell of a non-negative value as masked bits.
  [[nodiscard]] std::uint64_t cell(fp val) const noexcept;
  /// Hash a cell pair; the low bits select the bucket, the top bits filter.
  [[nodiscard]] static std::uint64_t cellHash(std::uint64_t reCell,
                                              std::uint64_t imCell) noexcept;
  /// Hash the cell pair of a stored entry.
  [[nodiscard]] std::uint64_t
  cellHash(const ComplexEntry& entry) const noexcept;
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
  [[nodiscard]] ComplexEntry* newEntry(fp re, fp im);
};
} // namespace dd
