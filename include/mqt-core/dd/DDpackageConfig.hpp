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
struct DDPackageConfig {
  std::size_t utVecNumBucket = 64U;
  std::size_t utVecInitialAllocationSize = 2048U;
  std::size_t utMatNumBucket = 64U;
  std::size_t utMatInitialAllocationSize = 2048U;
  std::size_t ctVecAddNumBucket = 16384U;
  std::size_t ctMatAddNumBucket = 16384U;
  std::size_t ctVecAddMagNumBucket = 16384U;
  std::size_t ctMatAddMagNumBucket = 16384U;
  std::size_t ctVecConjNumBucket = 4096U;
  std::size_t ctMatConjTransNumBucket = 4096U;
  /// Initial matrix-vector cache capacity; grows with reusable vector work.
  std::size_t ctMatVecMultNumBucket = 16384U;
  std::size_t ctMatMatMultNumBucket = 16384U;
  std::size_t ctVecKronNumBucket = 4096U;
  std::size_t ctMatKronNumBucket = 4096U;
  std::size_t ctMatTraceNumBucket = 4096U;
  std::size_t ctVecInnerProdNumBucket = 4096U;
  /// Per-level unique-table bucket ceiling; must cover both initial capacities.
  size_t utMaxNumBucket = 1048576U;
};

} // namespace dd
