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
#include <cstdint>
#include <utility>

namespace mlir::zx {
static constexpr unsigned OFFSET_BITS = 2176;
// One extra word holds a signed i64 product plus another i2176 offset.
static constexpr unsigned SUM_BITS = OFFSET_BITS + 64;

static llvm::APInt expand(Attribute offset) {
  if (auto wide = dyn_cast<IntegerAttr>(offset)) {
    return wide.getValue().sext(SUM_BITS);
  }
  const auto bits =
      cast<FloatAttr>(offset).getValue().bitcastToAPInt().getZExtValue();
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
  // The leading bit of a normal significand supplies one exponent unit.
  const unsigned shift = length > 53 ? length - 53 : 0;
  auto bits = magnitude.extractBitsAsZExtValue(53, shift) +
              (static_cast<uint64_t>(shift) << 52U);
  bits |= static_cast<uint64_t>(offset.isNegative()) << 63U;
  return builder.getF64FloatAttr(std::bit_cast<double>(bits));
}

LogicalResult AngleSum::add(Angle angle, int64_t factor) {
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
    auto value = expand(angle.radians);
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

Angle AngleSum::get(Builder& builder) const {
  NamedAttrList coefficients;
  for (auto [id, value] : terms_) {
    coefficients.append(id, builder.getI64IntegerAttr(value));
  }
  auto termsAttr = coefficients.getDictionary(builder.getContext());
  return {termsAttr, compact(builder, radians_)};
}

} // namespace mlir::zx
