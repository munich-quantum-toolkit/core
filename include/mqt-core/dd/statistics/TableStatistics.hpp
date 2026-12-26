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

#include <cstddef>

namespace dd {

/// Counters of a DD table.
///
/// Tables update these on every operation, so the set is limited to what the
/// package acts on and what tests need to bound the work of an operation.
struct TableStatistics {
  /// The number of buckets in the table
  size_t numBuckets = 0U;
  /// The number of entries in the table
  size_t numEntries = 0U;
  /// The number of lookups since construction. The real-number table does not
  /// count them.
  size_t lookups = 0U;
  /// The number of compute-table lookups that found their entry
  size_t hits = 0U;
};

} // namespace dd
