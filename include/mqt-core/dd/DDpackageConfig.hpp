/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file DDpackageConfig.hpp
/// Configuration of decision-diagram packages.

#pragma once

#include <cstddef>

namespace dd {
/// Storage and matrix weight settings for a DD package.
///
/// Only the matrix-vector cache grows with the work it can reuse.
struct DDPackageConfig {
  /// Initial buckets per vector level; must be a power of two.
  size_t utVecNumBucket = 64U;
  /// Vector nodes allocated on first use; must be positive.
  size_t utVecInitialAllocationSize = 2048U;
  /// Initial buckets per matrix level; must be a power of two.
  size_t utMatNumBucket = 64U;
  /// Matrix nodes allocated on first use; must be positive.
  size_t utMatInitialAllocationSize = 2048U;
  /// Per-level unique-table bucket ceiling; must cover both initial capacities.
  size_t utMaxNumBucket = 1048576U;
  /// Preserve distinct binary64 matrix weights during normalization and
  /// interning. Arithmetic still rounds to binary64. Vector lookup is
  /// unchanged.
  bool exactMatrixWeights = false;
  /// Use 4096 instead of 16384 buckets for short-lived matrix addition caches.
  bool compactMatrixAddition = false;
};

} // namespace dd
