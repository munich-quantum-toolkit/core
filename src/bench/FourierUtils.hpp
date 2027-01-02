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

#include "EvaluationUtils.hpp"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <string_view>

namespace mqt::bench::detail {

/// Parse validated binary digits one word at a time to keep wide inputs linear.
[[nodiscard]] inline llvm::APInt outcomeBits(std::string_view bits) {
  const auto width = static_cast<unsigned>(bits.size());
  llvm::APInt value(width, 0);
  for (unsigned i = 0; i < width; i += 64) {
    const auto count = std::min(64U, width - i);
    value.insertBits(*parseBinaryValue(bits.substr(width - i - count, count)),
                     i, count);
  }
  return value;
}

/// Compute \f$N \sin(\pi d/N)\f$ for the wrapped bin distance \f$d\f$ and
/// \f$N = 2^{\mathrm{width}}\f$.
///
/// Separate the fractional offset to preserve tiny distances across zero.
[[nodiscard]] inline double fourierDenominator(llvm::APInt distance,
                                               double offset) {
  if (distance.isNegative()) {
    distance.negate();
    offset = -offset;
  }
  const auto bits = distance.getActiveBits();
  if (bits > 538) {
    // At 2^538 bins the squared reciprocal already underflows binary64.
    return std::numeric_limits<double>::infinity();
  }
  double bins = 0.;
  if (bits <= 64) {
    bins = static_cast<double>(distance.getZExtValue());
  } else {
    llvm::APFloat wide(0.);
    wide.convertFromAPInt(distance, /*IsSigned=*/false,
                          llvm::APFloat::rmNearestTiesToEven);
    bins = wide.convertToDouble();
  }
  // At small angles replacing sin(x) by x costs at most x²/6 relatively.
  const double scaled = std::numbers::pi * (bins + offset);
  const auto width = static_cast<int>(distance.getBitWidth());
  const double angle = std::ldexp(scaled, -width);
  return std::abs(angle) < std::sqrt(std::numeric_limits<double>::epsilon())
             ? scaled
             : std::ldexp(std::sin(angle), width);
}

} // namespace mqt::bench::detail
