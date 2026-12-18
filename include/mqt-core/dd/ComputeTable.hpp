/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file ComputeTable.hpp
/// Direct-mapped cache for the results of DD operations.

#pragma once

#include "dd/DDDefinitions.hpp"
#include "dd/statistics/TableStatistics.hpp"

#include "llvm/Support/Compiler.h"
#include "llvm/Support/Error.h"

#include <bit>
#include <cstddef>
#include <system_error>
#include <tuple>
#include <vector>

namespace dd {

template <class Signature> class ComputeTable;

/// Cache the results of an operation with one or more operands.
///
/// The table is direct-mapped: each bucket holds one entry, and an insertion
/// replaces the entry that hashes to the same bucket. Name a table by the
/// signature of the cached operation, for example
/// `ComputeTable<vCachedEdge(mNode*, vNode*)>`.
///
/// @tparam Result The type of the cached result.
/// @tparam Operands The types of the operands that identify a result.
template <class Result, class... Operands>
class ComputeTable<Result(Operands...)> {
  static_assert(sizeof...(Operands) > 0, "A cached operation needs operands.");

public:
  /// Default number of buckets
  static constexpr size_t DEFAULT_NUM_BUCKETS = 16384U;

  /// Construct a table with the default bucket count.
  ComputeTable() : ComputeTable(DEFAULT_NUM_BUCKETS) {}

  /// Create a table whose bucket count is a power of two.
  [[nodiscard]] static llvm::Expected<ComputeTable>
  create(const size_t numBuckets) {
    if (!std::has_single_bit(numBuckets)) {
      return llvm::createStringError(
          std::make_error_code(std::errc::invalid_argument),
          "Number of buckets must be a power of two.");
    }
    return ComputeTable(numBuckets);
  }

  /// The operands and the result of one cached operation.
  struct Entry {
    std::tuple<Operands...> operands{};
    Result result{};
  };

  /// Compute the bucket of the given operands.
  [[nodiscard]] size_t hash(const Operands&... operands) const {
    return combineOperandHashes(operands...) & (stats.numBuckets - 1);
  }

  /// Get the underlying storage, empty until the first insertion.
  [[nodiscard]] const auto& getTable() const { return table; }

  /// Get a reference to the statistics
  [[nodiscard]] const auto& getStats() const noexcept { return stats; }

  /// Insert a result and replace any entry in the same bucket.
  void insert(const Operands&... operands, const Result& result) {
    insertAt(hash(operands...), operands..., result);
  }

  /// Look up a result.
  ///
  /// @return A pointer to the result if it is found, otherwise nullptr. An
  /// insertion or resize invalidates the pointer.
  Result* lookup(const Operands&... operands) {
    return lookupAt(table.empty() ? 0U : hash(operands...), operands...);
  }

  /// Look up a result in a bucket that @ref hash computed for the operands.
  ///
  /// Recursive operations compute the bucket once and reuse it for the
  /// insertion: other insertions can replace the bucket's contents, but its
  /// index stays valid.
  Result* lookupAt(const size_t key, const Operands&... operands) {
    ++stats.lookups;
    if (table.empty() || !valid[key]) {
      return nullptr;
    }
    auto& entry = table[key];
    if (entry.operands != std::tie(operands...)) {
      return nullptr;
    }
    ++stats.hits;
    return &entry.result;
  }

  /// Insert a result into a bucket that @ref hash computed for the operands.
  void insertAt(const size_t key, const Operands&... operands,
                const Result& result) {
    allocate();
    if (!valid[key]) {
      ++stats.numEntries;
      valid[key] = true;
    }
    table[key] = {.operands = {operands...}, .result = result};
  }

  /// Mark all entries invalid.
  void clear() {
    valid.assign(valid.size(), false);
    stats.numEntries = 0U;
  }

  /// Replace the bucket storage and discard cached results.
  ///
  /// The capacity must be a power of two. Invalidates lookup result pointers.
  /// Invalid capacity leaves the table unchanged.
  [[nodiscard]] llvm::Error resize(const size_t numBuckets) {
    auto replacement = create(numBuckets);
    if (!replacement) {
      return replacement.takeError();
    }
    table.swap(replacement->table);
    valid.swap(replacement->valid);
    stats.numBuckets = numBuckets;
    stats.numEntries = 0U;
    return llvm::Error::success();
  }

private:
  friend class Package;
  explicit ComputeTable(const size_t numBuckets) {
    stats.numBuckets = numBuckets;
  }

  template <class First, class... Rest>
  [[nodiscard]] static size_t combineOperandHashes(const First& first,
                                                   const Rest&... rest) {
    auto hash = hashComputeOperand(first);
    ((hash = combineHash(hash, hashComputeOperand(rest))), ...);
    return hash;
  }

  // Storage is allocated on the first insertion, so unused tables cost nothing.
  void allocate() {
    if (!table.empty()) [[likely]] {
      return;
    }
    allocateStorage();
  }

  // Keep the rare allocation out of the inlined insertion path.
  LLVM_ATTRIBUTE_NOINLINE void allocateStorage() {
    std::vector<Entry> entries(stats.numBuckets);
    std::vector<bool> occupied(stats.numBuckets, false);
    table.swap(entries);
    valid.swap(occupied);
  }

  /// The actual table storing the entries
  std::vector<Entry> table;
  /// Dynamic bitset to mark valid entries
  std::vector<bool> valid;
  /// Statistics of the compute table
  TableStatistics stats{};
};
} // namespace dd
