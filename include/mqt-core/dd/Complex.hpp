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
#include "dd/LinkedListBase.hpp"

#include "llvm/Support/raw_ostream.h"

#include <array>
#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace dd {

/// The magnitudes of the parts of an interned complex number.
///
/// A complex table stores each canonical pair (|r|, |i|) once. A Complex
/// handle adds the signs of the parts. The least significant bit of the next
/// pointer marks the entry for garbage collection.
struct ComplexEntry final : LLBase {
  /// The magnitude of the real part.
  fp re{};
  /// The magnitude of the imaginary part.
  fp im{};
  /// The hash of (re, im), independent of the entry address.
  std::size_t hash{};

  /// Compute the hash of the magnitudes of a complex number.
  [[nodiscard]] static constexpr std::size_t hashOf(const fp re,
                                                    const fp im) noexcept {
    return murmur64(std::bit_cast<std::uint64_t>(re) ^
                    (std::bit_cast<std::uint64_t>(im) * 0x9e3779b97f4a7c15ULL));
  }

  /// Read the next pointer without the collection flag.
  // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method)
  [[nodiscard]] ComplexEntry* next() const noexcept {
    return reinterpret_cast<ComplexEntry*>(
        reinterpret_cast<std::uintptr_t>(next_) & ~MARK_FLAG);
  }

  /// Relink an entry without discarding its collection flag.
  ///
  /// Use LLBase::setNext to initialize a fresh or reused entry.
  // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method)
  void setNext(ComplexEntry* next) noexcept {
    next_ = reinterpret_cast<LLBase*>(
        reinterpret_cast<std::uintptr_t>(next) |
        (reinterpret_cast<std::uintptr_t>(next_) & MARK_FLAG));
  }

  /// Check whether @p e is one of the entries shared by all packages.
  [[nodiscard]] static bool isStatic(const ComplexEntry* e) noexcept;

  /// Mark @p e for garbage collection.
  ///
  /// Static entries are shared by all packages and never marked.
  static void mark(ComplexEntry* e) noexcept {
    if (!isStatic(e)) {
      e->next_ = reinterpret_cast<LLBase*>(
          reinterpret_cast<std::uintptr_t>(e->next_) | MARK_FLAG);
    }
  }

  /// Clear the collection flag of @p e.
  static void unmark(ComplexEntry* e) noexcept {
    e->next_ = reinterpret_cast<LLBase*>(
        reinterpret_cast<std::uintptr_t>(e->next_) & ~MARK_FLAG);
  }

  /// Check whether @p e is marked for garbage collection.
  [[nodiscard]] static bool isMarked(const ComplexEntry* e) noexcept {
    return (reinterpret_cast<std::uintptr_t>(e->next_) & MARK_FLAG) != 0U;
  }

private:
  static constexpr std::uintptr_t MARK_FLAG = 0b1U;
};

static_assert(sizeof(ComplexEntry) == 32);
static_assert(alignof(ComplexEntry) >= 4);

namespace constants {
/// The number of complex numbers whose parts are each 0, 1/sqrt(2), or 1 in
/// magnitude.
inline constexpr std::size_t NUM_STATIC_ENTRIES = 9U;

/// Entries for the magnitude pairs whose parts are 0, 1/sqrt(2), or 1.
///
/// The entry of (a, b) has index 3 * c(a) + c(b) with c(0) = 0,
/// c(1/sqrt(2)) = 1, and c(1) = 2. All packages share these entries, so
/// garbage collection never marks or frees them.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
extern std::array<ComplexEntry, NUM_STATIC_ENTRIES> staticEntries;
} // namespace constants

inline bool ComplexEntry::isStatic(const ComplexEntry* e) noexcept {
  return reinterpret_cast<std::uintptr_t>(e) -
             reinterpret_cast<std::uintptr_t>(constants::staticEntries.data()) <
         sizeof(constants::staticEntries);
}

/// A canonical complex number: a tagged pointer to an interned entry.
///
/// The entry stores the magnitudes (|r|, |i|) of the parts. Entries are at
/// least 4-byte aligned, so the two least significant pointer bits select the
/// quadrant: with the negation bit n and the conjugation bit c, the value is
/// (-1)^n * w, where w is z = |r| + |i| i if c = 0 and conj(z) if c = 1. The
/// tags are canonical: a zero real part never uses the negation bit and a zero
/// imaginary part never uses the conjugation bit. Hence, two numbers interned
/// by the same table are equal exactly if their handles are equal, and negation
/// and conjugation only change the tags. Matrix root weights, which keep exact
/// values in a separate index, are the exception.
class Complex {
public:
  /// Create an uninitialized handle.
  Complex() = default;

  /// The static constant for the complex number zero.
  ///
  /// @return A complex number with real and imaginary part equal to zero.
  static constexpr Complex zero() noexcept {
    return Complex{&constants::staticEntries[0]};
  }

  /// The static constant for the complex number one.
  ///
  /// @return A complex number with real part equal to one and imaginary part
  /// equal to zero.
  static constexpr Complex one() noexcept {
    return Complex{&constants::staticEntries[ONE_INDEX]};
  }

  /// Check whether two handles refer to the same interned number.
  [[nodiscard]] constexpr bool
  operator==(const Complex& other) const noexcept = default;

  /// Check whether the complex number is exactly equal to zero.
  ///
  /// @returns True if the complex number is exactly equal to zero, false
  /// otherwise.
  [[nodiscard]] constexpr bool exactlyZero() const noexcept {
    return *this == zero();
  }

  /// Check whether the complex number is exactly equal to one.
  ///
  /// @returns True if the complex number is exactly equal to one, false
  /// otherwise.
  [[nodiscard]] constexpr bool exactlyOne() const noexcept {
    return *this == one();
  }

  /// Check whether the number is shared by all packages.
  ///
  /// Static numbers have parts that are 0, +-1/sqrt(2), or +-1. They need no
  /// reference and are never collected.
  [[nodiscard]] bool isStatic() const noexcept {
    return ComplexEntry::isStatic(entry());
  }

  /// Check whether the complex number is approximately equal to the given
  /// complex number.
  ///
  /// @param c The complex number to compare to.
  /// @returns True if the complex number is approximately equal to the given
  /// complex number, false otherwise.
  /// @see RealNumber::approximatelyEquals
  [[nodiscard]] bool approximatelyEquals(const Complex& c) const noexcept {
    return *this == c || static_cast<ComplexValue>(*this).approximatelyEquals(
                             static_cast<ComplexValue>(c));
  }

  /// Check whether the complex number is approximately equal to zero.
  ///
  /// @returns True if the complex number is approximately equal to zero, false
  /// otherwise.
  /// @see RealNumber::approximatelyZero
  [[nodiscard]] bool approximatelyZero() const noexcept {
    return exactlyZero() ||
           static_cast<ComplexValue>(*this).approximatelyZero();
  }

  /// Get the real part.
  [[nodiscard]] fp real() const noexcept {
    const auto value = entry()->re;
    // Subtracting from +0 keeps a zero part positive.
    return (tag() & NEG) != 0U ? 0. - value : value;
  }

  /// Get the imaginary part.
  [[nodiscard]] fp imag() const noexcept {
    const auto t = tag();
    const auto value = entry()->im;
    return ((t ^ (t >> 1U)) & NEG) != 0U ? 0. - value : value;
  }

  /// Mark the complex number as used.
  void mark() const noexcept { ComplexEntry::mark(entry()); }

  /// Convert the complex number to a string.
  ///
  /// @param formatted Whether to apply special formatting to the numbers.
  /// @param precision The precision to use for the numbers.
  /// @returns The string representation of the complex number.
  /// @see ComplexValue::toString
  [[nodiscard]] std::string toString(bool formatted = true,
                                     int precision = -1) const;

  /// Write the real and imaginary part to a binary stream.
  ///
  /// @param os The output stream to write to.
  /// @see RealNumber::writeBinary
  void writeBinary(llvm::raw_ostream& os) const;

  /// Convert the Complex number to an std::complex<fp>.
  ///
  /// @returns The std::complex<fp> representation of the Complex number.
  [[nodiscard]] explicit operator std::complex<fp>() const noexcept {
    return {real(), imag()};
  }

  /// Convert the Complex number to a ComplexValue.
  ///
  /// @returns The ComplexValue representation of the Complex number.
  [[nodiscard]] explicit operator ComplexValue() const noexcept {
    return ComplexValue{real(), imag()};
  }

private:
  friend class ComplexNumbers;
  friend class ComplexTable;
  friend struct std::hash<Complex>;

  /// Pointer tag for the negation of the stored magnitudes.
  static constexpr std::uintptr_t NEG = 0b01U;
  /// Pointer tag for the conjugation of the stored magnitudes.
  static constexpr std::uintptr_t CONJ = 0b10U;
  static constexpr std::uintptr_t TAGS = NEG | CONJ;
  /// Index of (1, 0) in constants::staticEntries.
  static constexpr std::size_t ONE_INDEX = 6U;

  /// Get the canonical tags for parts with the given signs.
  ///
  /// @param negRe Whether the real part is nonzero and negative.
  /// @param negIm Whether the imaginary part is nonzero and negative.
  /// @param imNonzero Whether the imaginary part is nonzero.
  [[nodiscard]] static constexpr std::uintptr_t
  tagsFor(const bool negRe, const bool negIm, const bool imNonzero) noexcept {
    return (negRe ? NEG : 0U) | (imNonzero && negRe != negIm ? CONJ : 0U);
  }

  constexpr explicit Complex(ComplexEntry* entry) noexcept : tagged_(entry) {}
  [[nodiscard]] static Complex tagged(ComplexEntry* entry,
                                      const std::uintptr_t tags) noexcept {
    return Complex{reinterpret_cast<ComplexEntry*>(
        reinterpret_cast<std::uintptr_t>(entry) | tags)};
  }

  [[nodiscard]] ComplexEntry* entry() const noexcept {
    return reinterpret_cast<ComplexEntry*>(
        reinterpret_cast<std::uintptr_t>(tagged_) & ~TAGS);
  }
  [[nodiscard]] std::uintptr_t tag() const noexcept {
    return reinterpret_cast<std::uintptr_t>(tagged_) & TAGS;
  }

  /// The entry address with the quadrant tags.
  ComplexEntry* tagged_;
};

static_assert(sizeof(Complex) == sizeof(void*));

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
  /// Combines the stored hash of the magnitudes with the canonical quadrant
  /// tags, so the result depends on the value only.
  /// @param c The complex number to compute the hash value for.
  /// @returns The hash value.
  std::size_t operator()(dd::Complex const& c) const noexcept {
    return c.entry()->hash ^ (c.tag() * 0x9e3779b97f4a7c15ULL);
  }
};
