/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file ComplexValue.hpp
/// Complex scalar values used by decision diagrams.

#pragma once

#include "dd/DDDefinitions.hpp"
#include "dd/RealNumber.hpp"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>

namespace dd {
/// A complex number represented by two floating point values.
struct ComplexValue {
  /// real part
  fp r{};
  /// imaginary part
  fp i{};

  ComplexValue() = default;
  // NOLINTNEXTLINE(misc-explicit-constructor) We want impl. conv. from reals
  ComplexValue(const fp real) noexcept : r{real} {}
  explicit ComplexValue(const std::complex<fp>& c) noexcept
      : r{c.real()}, i{c.imag()} {}
  ComplexValue(const fp real, const fp imag) noexcept : r{real}, i{imag} {}

  /// Check for exact equality.
  ///
  /// @param other The other complex number to compare to.
  /// @returns True if the complex numbers are exactly equal, false otherwise.
  // NOLINTNEXTLINE(clang-diagnostic-float-equal)
  [[nodiscard]] bool
  operator==(const ComplexValue& other) const noexcept = default;

  /// Check whether the complex number is exactly equal to zero.
  ///
  /// @return True if the complex number is exactly equal to zero, false
  /// otherwise.
  [[nodiscard]] bool exactlyZero() const noexcept { return r == 0. && i == 0.; }

  /// Check whether the complex number is exactly equal to one.
  ///
  /// @return True if the complex number is exactly equal to one, false
  /// otherwise.
  [[nodiscard]] bool exactlyOne() const noexcept { return r == 1. && i == 0.; }

  /// Check whether the complex number is approximately equal to the given
  /// complex number.
  ///
  /// @param c The complex number to compare to.
  /// @returns True if the complex number is approximately equal to the given
  /// complex number, false otherwise.
  /// @see RealNumber::approximatelyEquals
  [[nodiscard]] bool approximatelyEquals(const ComplexValue& c) const noexcept {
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

  /// Write a binary representation of the complex number to the given output
  /// stream.
  ///
  /// @param os The output stream to write to.
  void writeBinary(llvm::raw_ostream& os) const;

  /// Parse the real and imaginary components of a serialized DD weight.
  ///
  /// The caller validates the complex-number syntax.
  [[nodiscard]] llvm::Error fromString(llvm::StringRef realStr,
                                       llvm::StringRef imagStr);

  /// Get the closest fraction to the given number.
  ///
  /// @param x The number to approximate.
  /// @param maxDenominator The maximum denominator to use.
  /// @returns The closest fraction to the given number as a pair of numerator
  /// and denominator.
  static std::pair<std::uint64_t, std::uint64_t>
  getLowestFraction(fp x, std::uint64_t maxDenominator = 1U << 10);

  /// Pretty print the given real number to the given output stream.
  ///
  /// @param os The output stream to write to.
  /// @param num The number to print.
  /// @param imaginary Whether the number is imaginary.
  /// @param precision Significant decimal digits; negative uses six, zero one.
  static void printFormatted(llvm::raw_ostream& os, fp num,
                             bool imaginary = false, int precision = -1);

  /// Print the given complex number to the given output stream.
  ///
  /// @param real The real part of the complex number.
  /// @param imag The imaginary part of the complex number.
  /// @param formatted Whether to pretty print the number.
  /// @param precision Significant decimal digits; negative uses six, zero one.
  /// @returns The string representation of the complex number.
  static std::string toString(const fp& real, const fp& imag,
                              bool formatted = true, int precision = -1);

  /// Automatically convert to std::complex<fp>
  explicit operator auto() const noexcept { return std::complex<fp>{r, i}; }

  /// Compute the squared magnitude of the complex number.
  ///
  /// @return The squared magnitude of the complex number.
  [[nodiscard]] fp mag2() const noexcept { return (r * r) + (i * i); }

  /// Compute the magnitude of the complex number.
  ///
  /// @return The magnitude of the complex number.
  [[nodiscard]] fp mag() const noexcept { return std::hypot(r, i); }

  /// In-place addition of two complex numbers
  ComplexValue& operator+=(const ComplexValue& rhs) noexcept {
    r += rhs.r;
    i += rhs.i;
    return *this;
  }

  ComplexValue& operator*=(const fp& real) noexcept {
    r *= real;
    i *= real;
    return *this;
  }
};

inline ComplexValue operator+(const ComplexValue& c1, const ComplexValue& c2) {
  return {c1.r + c2.r, c1.i + c2.i};
}
inline ComplexValue operator*(const ComplexValue& c1, const fp r) {
  return {c1.r * r, c1.i * r};
}
inline ComplexValue operator*(const fp r, const ComplexValue& c1) {
  return {c1.r * r, c1.i * r};
}
inline ComplexValue operator*(const ComplexValue& c1, const ComplexValue& c2) {
  // Trade cancellation accuracy for throughput in this hot path.
  const auto r = std::fma(-c1.i, c2.i, c1.r * c2.r);
  const auto i = std::fma(c1.i, c2.r, c1.r * c2.i);
  return {r, i};
}
inline ComplexValue operator/(const ComplexValue& c1, const fp r) {
  return {c1.r / r, c1.i / r};
}
ComplexValue operator/(const ComplexValue& c1, const ComplexValue& c2);

/// Print a complex value to the given output stream.
///
/// @param os The output stream to write to.
/// @param c The complex value to print.
/// @returns The output stream.
llvm::raw_ostream& operator<<(llvm::raw_ostream& os, const ComplexValue& c);
} // namespace dd

/// Hash function for complex values
template <> struct std::hash<dd::ComplexValue> {
  /// Compute the hash value for the given complex value.
  ///
  /// Scale each component by the table tolerance and round to an integer
  /// value. Hash the rounded floating-point values without integer conversion.
  /// Nearby values can lie on opposite sides of a rounding boundary and thus
  /// have different hashes. Compute-table lookups still compare full keys.
  /// @param c The complex value to compute the hash value for.
  /// @returns The hash value for the given complex value.
  std::size_t operator()(dd::ComplexValue const& c) const noexcept;
};
