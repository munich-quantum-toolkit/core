/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file FilteredBucket.hpp
/// Hash-chain head that rejects most failed probes without loading entries.

#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace dd {

/// Head of an intrusive hash chain with a filter of the chain's fingerprints.
///
/// The filter has one bit for each of 64 fingerprints and records the
/// fingerprint of every entry pushed since the bucket was last reset. A clear
/// bit proves that no entry with this fingerprint is in the chain, so the probe
/// loads no entry. Tables only remove entries by rebuilding all buckets, so the
/// filter never keeps bits of removed entries.
template <class T> class FilteredBucket {
public:
  /// Average number of entries per bucket at which tables grow.
  ///
  /// The filter rejects most probes of a chain without loading it, so two
  /// entries per bucket keep the bucket array as large as an array of plain
  /// pointers at one entry per bucket.
  static constexpr std::size_t MAX_LOAD = 2U;

  /// Return the filter bit of a well-mixed 64-bit hash from its top bits.
  [[nodiscard]] static constexpr std::uint64_t
  filterBit(const std::uint64_t hash) noexcept {
    return std::uint64_t{1} << (hash >> 58U);
  }

  /// Return the first entry of the chain.
  [[nodiscard]] T* head() const noexcept { return head_; }

  /// Check whether an entry with the filter bit @p bit may be in the chain.
  [[nodiscard]] bool mayContain(const std::uint64_t bit) const noexcept {
    return (filter_ & bit) != 0U;
  }

  /// Make @p entry the head and record its filter bit.
  ///
  /// @returns The previous head, which the caller links behind @p entry.
  [[nodiscard]] T* push(T* entry, const std::uint64_t bit) noexcept {
    filter_ |= bit;
    return std::exchange(head_, entry);
  }

private:
  T* head_ = nullptr;
  std::uint64_t filter_ = 0U;
};

} // namespace dd
