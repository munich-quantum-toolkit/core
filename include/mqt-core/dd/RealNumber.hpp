/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file RealNumber.hpp
/// Tolerance comparisons of real numbers used by decision diagrams.

#pragma once

#include "dd/DDDefinitions.hpp"

#include "llvm/Support/raw_ostream.h"

#include <limits>

namespace dd {
/// Tolerance comparisons and binary output of real numbers.
struct RealNumber final {
  /// Check whether two floating point numbers are approximately equal.
  ///
  /// The two numbers are considered approximately equal if the absolute
  /// difference between them is at most the tolerance @ref eps.
  /// @param left The first floating point number.
  /// @param right The second floating point number.
  /// @returns Whether the two floating point numbers are approximately equal.
  [[nodiscard]] static bool approximatelyEquals(fp left, fp right) noexcept;

  /// Check whether a floating point number is approximately zero.
  ///
  /// @param e The floating point number to check.
  /// @returns Whether the floating point number is approximately zero.
  [[nodiscard]] static bool approximatelyZero(fp e) noexcept;

  /// Write a binary representation of a floating point number to a stream.
  ///
  /// @param num The number to write.
  /// @param os The stream to write to.
  static void writeBinary(fp num, llvm::raw_ostream& os);

  /// Absolute tolerance for canonical weights and intermediate comparisons.
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
  static inline fp eps = std::numeric_limits<fp>::epsilon() * 1024;
};
} // namespace dd
