/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mqt::runtime {

/// Throw `message` as a `std::runtime_error` unless `valid` holds.
inline void require(bool valid, const llvm::Twine& message) {
  if (!valid) {
    throw std::runtime_error(message.str());
  }
}

/// Return the value, or throw its error as a `std::runtime_error`.
template <class T> T unwrap(llvm::Expected<T> value) {
  if (!value) {
    throw std::runtime_error(llvm::toString(value.takeError()));
  }
  return std::move(*value);
}

/// Require a shot count that QDMI can represent.
inline void validateShots(size_t shots) {
  require(shots > 0 && shots <= static_cast<size_t>(INT64_MAX),
          "QDMI requires a positive shot count that fits int64_t.");
}

/// Multiply two result dimensions and reject overflow.
inline size_t product(size_t lhs, size_t rhs) {
  require(rhs == 0 || lhs <= SIZE_MAX / rhs,
          "Result dimensions overflow size_t.");
  return lhs * rhs;
}

/// Return the number of basis states of `width` bits.
inline size_t dimension(size_t width) {
  require(width < std::numeric_limits<size_t>::digits,
          "Dense result dimension does not fit size_t.");
  return size_t{1} << width;
}

} // namespace mqt::runtime
