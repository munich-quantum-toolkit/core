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

#include <cstddef>

namespace dd {

/// A utility class for storing statistics of a memory manager
struct MemoryManagerStatistics final {
  /// The number of allocations performed
  size_t numAllocations = 0U;
  /// The number of entries allocated
  size_t numAllocated = 0U;
  /// The number of entries in use
  size_t numUsed = 0U;
  /// The number of returned entries that await reuse
  size_t numAvailableForReuse = 0U;
};

} // namespace dd
