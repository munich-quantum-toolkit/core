/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file Complex.hpp
/// Canonical complex-number handles used by decision diagrams.

#pragma once

#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/RealNumber.hpp"

#include "llvm/Support/raw_ostream.h"

#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace dd {

struct RealNumber;

/// A complex number represented by two pointers to compute table entries.
struct Complex {
  /// Compute table entry for the real part.
  RealNumber* r;
  /// Compute table entry for the imaginary part.
  RealNumber* i;

  /// The static constant for the complex number zero.
  ///
  /// @return A complex number with real and imaginary part equal to zero.
  static constexpr Complex zero() noexcept {
    return {.r = &constants::zero, .i = &constants::zero};
  }

  /// The static constant for the complex number one.
  ///
  /// @return A complex number with real part equal to one and imaginary part
  /// equal to zero.
  static constexpr Complex one() noexcept {
    return {.r = &constants::one, .i = &constants::zero};
  }

  /// Check whether the complex number is exactly equal to zero.
  ///
  /// @returns True if the complex number is exactly equal to zero, false
  /// otherwise.
  /// @see RealNumber::exactlyZero
  [[nodiscard]] constexpr bool exactlyZero() const noexcept {
    return RealNumber::exactlyZero(r) && RealNumber::exactlyZero(i);
  }

  /// Check whether the complex number is exactly equal to one.
  ///
  /// @returns True if the complex number is exactly equal to one, false
  /// otherwise.
  /// @see RealNumber::exactlyOne
  /// @see RealNumber::exactlyZero
  [[nodiscard]] constexpr bool exactlyOne() const noexcept {
    return RealNumber::exactlyOne(r) && RealNumber::exactlyZero(i);
  }

  /// Check whether the complex number is approximately equal to the given
  /// complex number.
  ///
  /// @param c The complex number to compare to.
  /// @returns True if the complex number is approximately equal to the given
  /// complex number, false otherwise.
  /// @see RealNumber::approximatelyEquals
  [[nodiscard]] bool approximatelyEquals(const Complex& c) const noexcept {
    return RealNumber::approximatelyEquals(r, c.r) &&
           RealNumber::approximatelyEquals(i, c.i);
  }

  /// Check whether the complex number is approximately equal to zero.
  ///
  /// @returns True if the complex number is approximately equal to zero, false
  /// otherwise.
  /// @see RealNumber::approximatelyZero
  [[nodiscard]] bool approximatelyZero() const noexcept {
    return RealNumber::approximatelyZero(r) && RealNumber::approximatelyZero(i);
  }

  /// Mark the complex number as used.
  void mark() const noexcept {
    RealNumber::mark(r);
    RealNumber::mark(i);
  }

  /// Unmark the complex number.
  void unmark() const noexcept {
    RealNumber::unmark(r);
    RealNumber::unmark(i);
  }

  /// Convert the complex number to a string.
  ///
  /// @param formatted Whether to apply special formatting to the numbers.
  /// @param precision The precision to use for the numbers.
  /// @returns The string representation of the complex number.
  /// @see ComplexValue::toString
  [[nodiscard]] std::string toString(bool formatted = true,
                                     int precision = -1) const;

  /// Write the complex number to a binary stream.
  ///
  /// @param os The output stream to write to.
  /// @see RealNumber::writeBinary
  void writeBinary(llvm::raw_ostream& os) const;

  /// Convert the Complex number to an std::complex<fp>.
  ///
  /// @returns The std::complex<fp> representation of the Complex number.
  [[nodiscard]] explicit operator std::complex<fp>() const noexcept {
    return {RealNumber::val(r), RealNumber::val(i)};
  }

  /// Convert the Complex number to a ComplexValue.
  ///
  /// @returns The ComplexValue representation of the Complex number.
  [[nodiscard]] explicit operator ComplexValue() const noexcept {
    return ComplexValue{RealNumber::val(r), RealNumber::val(i)};
  }
};

/// Print a complex number to a stream.
///
/// @param os The output stream to write to.
/// @param c The complex number to print.
/// @returns The output stream.
llvm::raw_ostream& operator<<(llvm::raw_ostream& os, const Complex& c);

inline ComplexValue operator*(const Complex& c1, const ComplexValue& c2) {
  return static_cast<ComplexValue>(c1) * c2;
}
inline ComplexValue operator*(const ComplexValue& c1, const Complex& c2) {
  return c1 * static_cast<ComplexValue>(c2);
}
inline ComplexValue operator*(const Complex& c1, const Complex& c2) {
  return static_cast<ComplexValue>(c1) * static_cast<ComplexValue>(c2);
}
inline ComplexValue operator*(const Complex& c1, const fp real) {
  return static_cast<ComplexValue>(c1) * real;
}
inline ComplexValue operator*(const fp real, const Complex& c1) {
  return c1 * real;
}

inline ComplexValue operator/(const Complex& c1, const ComplexValue& c2) {
  return static_cast<ComplexValue>(c1) / c2;
}
inline ComplexValue operator/(const ComplexValue& c1, const Complex& c2) {
  return c1 / static_cast<ComplexValue>(c2);
}
inline ComplexValue operator/(const Complex& c1, const Complex& c2) {
  return static_cast<ComplexValue>(c1) / static_cast<ComplexValue>(c2);
}
inline ComplexValue operator/(const Complex& c1, const fp real) {
  return static_cast<ComplexValue>(c1) / real;
}

} // namespace dd

/// Hash function for complex numbers.
template <> struct std::hash<dd::Complex> {
  /// Compute the hash value for a complex number.
  ///
  /// Hashes the canonical real values, independently of their addresses.
  /// @param c The complex number to compute the hash value for.
  /// @returns The hash value.
  /// @see dd::murmur64
  /// @see dd::combineHash
  std::size_t operator()(dd::Complex const& c) const noexcept {
    const auto valueBits = [](const dd::RealNumber* p) {
      const auto value = dd::RealNumber::val(p);
      return std::bit_cast<uint64_t>(value == 0. ? 0. : value);
    };
    const auto h1 = dd::murmur64(valueBits(c.r));
    const auto h2 = dd::murmur64(valueBits(c.i));
    return dd::combineHash(h1, h2);
  }
};
