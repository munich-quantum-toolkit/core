/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/ZX/IR/Phase.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MathExtras.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <utility>

namespace mlir::zx {
static constexpr unsigned OFFSET_BITS = 2176;
// One extra word holds a signed i64 product plus another i2176 offset.
static constexpr unsigned SUM_BITS = OFFSET_BITS + 64;

static llvm::APInt expand(double literal) {
  const auto bits = std::bit_cast<uint64_t>(literal);
  const auto exponent = static_cast<unsigned>((bits >> 52U) & 0x7ffU);
  constexpr uint64_t hidden = uint64_t{1} << 52U;
  // The smallest normal and all subnormals have the same unit, 2^-1074.
  llvm::APInt value(SUM_BITS,
                    (bits & (hidden - 1)) | (exponent != 0 ? hidden : 0));
  if (exponent != 0) {
    value <<= exponent - 1;
  }
  if ((bits >> 63U) != 0) {
    value.negate();
  }
  return value;
}

// Offsets count units of 2^-1074. Keep the leading binary64 significand.
static double offsetValue(const llvm::APInt& offset, bool round = false) {
  const auto magnitude = offset.abs();
  const unsigned length = magnitude.getActiveBits();
  const unsigned shift = length > 53 ? length - 53 : 0;
  auto bits = magnitude.extractBitsAsZExtValue(53, shift);
  // A discarded half rounds up for a nonzero tail or an odd significand.
  if (round && shift != 0 && magnitude[shift - 1] &&
      (magnitude[shift] || magnitude.countr_zero() < shift - 1)) {
    ++bits;
  }
  const double value =
      std::ldexp(static_cast<double>(bits), static_cast<int>(shift) - 1074);
  return offset.isNegative() ? -value : value;
}

static Attribute compact(Builder& builder, const llvm::APInt& offset) {
  if (offset.isZero()) {
    return {};
  }
  const auto magnitude = offset.abs();
  const unsigned length = magnitude.getActiveBits();
  // Keep the exact sum if its exponent or significand cannot fit binary64.
  if (length > 2098 || length - magnitude.countr_zero() > 53) {
    return builder.getIntegerAttr(builder.getIntegerType(OFFSET_BITS),
                                  offset.trunc(OFFSET_BITS));
  }
  return builder.getF64FloatAttr(offsetValue(offset));
}

FloatAttr Angle::literal(Builder& builder) const {
  if (!terms.empty()) {
    return {};
  }
  if (auto wide = dyn_cast_if_present<IntegerAttr>(radians)) {
    const double value = offsetValue(wide.getValue(), /*round=*/true);
    return std::isfinite(value) ? builder.getF64FloatAttr(value) : FloatAttr{};
  }
  return radians ? cast<FloatAttr>(radians) : builder.getF64FloatAttr(0.);
}

bool Angle::divideOffset(Builder& builder, int64_t divisor) {
  if ((divisor != 2 && divisor != 4) || !terms.empty()) {
    return false;
  }
  if (!radians) {
    return true;
  }
  if (auto literal = dyn_cast<FloatAttr>(radians)) {
    const auto value = literal.getValueAsDouble();
    const auto scale = static_cast<double>(divisor);
    const auto quotient = value / scale;
    if (quotient * scale != value) {
      return false;
    }
    radians = builder.getF64FloatAttr(quotient);
    return true;
  }
  const auto& offset = cast<IntegerAttr>(radians).getValue();
  const unsigned shift = divisor == 2 ? 1 : 2;
  if (offset.countr_zero() < shift) {
    return false;
  }
  radians = compact(builder, offset.ashr(shift));
  return true;
}

LogicalResult AngleSum::add(Angle angle, int64_t factor) {
  if (!angle.radians && angle.terms.empty()) {
    return success();
  }
  SmallVector<std::pair<StringRef, int64_t>, 2> updates;
  for (auto term : angle.terms) {
    auto id = term.getName().getValue();
    const auto coefficient = cast<IntegerAttr>(term.getValue()).getInt();
    int64_t value = 0;
    const auto total = terms_.lookup(id);
    if (llvm::MulOverflow(coefficient, factor, value) != 0) {
      // Only the final coefficient has to fit, even for -INT64_MIN.
      const auto wide = [](int64_t n) {
        return llvm::APInt(128, static_cast<uint64_t>(n), /*isSigned=*/true);
      };
      const auto sum = wide(coefficient) * wide(factor) + wide(total);
      if (!sum.isSignedIntN(64)) {
        return failure();
      }
      value = sum.getSExtValue();
    } else if (llvm::AddOverflow(total, value, value) != 0) {
      return failure();
    }
    updates.emplace_back(id, value);
  }
  if (angle.radians) {
    const auto literal = dyn_cast<FloatAttr>(angle.radians);
    auto value =
        literal ? expand(literal.getValueAsDouble())
                : cast<IntegerAttr>(angle.radians).getValue().sext(SUM_BITS);
    if (factor != 1 && factor != -1) {
      value *= llvm::AbsoluteValue(factor);
    }
    if (factor < 0) {
      value.negate();
    }
    if (!radians_.isZero()) {
      value += radians_;
    }
    if (!value.isSignedIntN(OFFSET_BITS)) {
      return failure();
    }
    radians_ = std::move(value);
  }
  for (auto [id, value] : updates) {
    if (value == 0) {
      terms_.erase(id);
    } else {
      terms_[id] = value;
    }
  }
  return success();
}

double AngleSum::magnitudeBound(int64_t eighths) const {
  constexpr double infinity = std::numeric_limits<double>::infinity();
  if (!terms_.empty() || !radians_.isSignedIntN(1074 + 52)) {
    return infinity;
  }
  if (radians_.isZero()) {
    return eighths == 0 ? 0. : infinity;
  }
  // Estimate the nearest period, then subtract the selected multiple
  // exactly. Account for both the binary64 π constant and its product.
  constexpr double unit = std::numbers::pi / 4;
  const auto phase = static_cast<double>(eighths);
  const double angle = offsetValue(radians_);
  const double periods = std::nearbyint((angle / unit + phase) / PHASE_PERIOD);
  const double k = periods * PHASE_PERIOD - phase;
  const auto residual = radians_ - expand(k * unit);
  const double bound =
      std::nextafter(std::abs(offsetValue(residual)), infinity);
  return std::nextafter(bound + std::abs(k) * 0x1p-52, infinity);
}

Angle AngleSum::get(Builder& builder) const {
  NamedAttrList coefficients;
  for (auto [id, value] : terms_) {
    coefficients.append(id, builder.getI64IntegerAttr(value));
  }
  auto termsAttr = coefficients.getDictionary(builder.getContext());
  return {termsAttr, compact(builder, radians_)};
}

} // namespace mlir::zx
