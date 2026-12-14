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
/// Canonical real-number handles used by decision diagrams.

#pragma once

#include "dd/DDDefinitions.hpp"
#include "dd/LinkedListBase.hpp"

#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <cstdint>
#include <limits>

namespace dd {
/// A struct for representing real numbers as part of the DD package.
///
/// Consists of a floating point number (the value) and a next pointer
/// (used for chaining entries). Numbers are marked for garbage collection via
/// the second least significant bit of pointers referencing them.
/// @note Due to the way the sign of the value is encoded, special care has to
/// be taken when accessing the value. The static functions in this struct
/// provide safe access to the value of a RealNumber* pointer.
struct RealNumber final : LLBase {
  /// Read the aligned next pointer instead of the tagged base-class link.
  // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method)
  [[nodiscard]] RealNumber* next() const noexcept;

  /// Relink an entry without discarding its collection flags.
  ///
  /// Use LLBase::setNext to initialize a fresh or reused entry.
  // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method)
  void setNext(LLBase* next) noexcept;

  /// Check whether the number points to the zero number.
  ///
  /// @param e The number to check.
  /// @returns Whether the number points to zero.
  [[nodiscard]] static constexpr bool exactlyZero(const RealNumber* e) noexcept;

  /// Check whether the number points to the one number.
  ///
  /// @param e The number to check.
  /// @returns Whether the number points to one.
  [[nodiscard]] static constexpr bool exactlyOne(const RealNumber* e) noexcept;

  /// Check whether the number points to the sqrt(2)/2 = 1/sqrt(2) number.
  ///
  /// @param e The number to check.
  /// @returns Whether the number points to negative one.
  [[nodiscard]] static constexpr bool
  exactlySqrt2over2(const RealNumber* e) noexcept;

  /// Get the value of the number.
  ///
  /// @param e The number to get the value for.
  /// @returns The value of the number.
  /// @note This function accounts for the sign of the number embedded in the
  /// memory address of the number.
  [[nodiscard]] static fp val(const RealNumber* e) noexcept;

  /// Check whether two floating point numbers are approximately equal.
  ///
  /// This function checks whether two floating point numbers are
  /// approximately equal. The two numbers are considered approximately equal
  /// if the absolute difference between them is smaller than a small value
  /// (TOLERANCE). This function is used to compare floating point numbers
  /// stored in the table.
  /// @param left The first floating point number.
  /// @param right The second floating point number.
  /// @returns Whether the two floating point numbers are approximately equal.
  [[nodiscard]] static bool approximatelyEquals(fp left, fp right) noexcept;

  /// Check whether two numbers are approximately equal.
  ///
  /// This function checks whether two numbers are approximately
  /// equal. Two numbers are considered approximately equal if they point to
  /// the same number or if the values of the numbers are approximately equal.
  /// @param left The first number.
  /// @param right The second number.
  /// @returns Whether the two numbers are approximately equal.
  /// @see approximatelyEquals(fp, fp)
  [[nodiscard]] static bool
  approximatelyEquals(const RealNumber* left, const RealNumber* right) noexcept;

  /// Check whether a floating point number is approximately zero.
  ///
  /// @param e The floating point number to check.
  /// @returns Whether the floating point number is approximately zero.
  [[nodiscard]] static bool approximatelyZero(fp e) noexcept;

  /// Check whether a number is approximately zero.
  ///
  /// @param e The number to check.
  /// @returns Whether the number is approximately zero.
  /// @see approximatelyZero(fp)
  [[nodiscard]] static bool approximatelyZero(const RealNumber* e) noexcept;

  /// Write a binary representation of the number to a stream.
  ///
  /// @param e The number to write.
  /// @param os The stream to write to.
  static void writeBinary(const RealNumber* e, llvm::raw_ostream& os);

  /// Write a binary representation of a floating point number to a
  ///
  /// @param num The number to write.
  /// @param os The stream to write to.
  static void writeBinary(fp num, llvm::raw_ostream& os);

  /// Get an aligned pointer to the number.
  ///
  /// Since the least significant bit of the memory address of the
  /// number is used to encode the sign of the value, the pointer to the number
  /// might not be aligned. This function returns an aligned pointer to the
  /// number.
  /// @param e The number to get the aligned pointer for.
  /// @returns An aligned pointer to the number.
  [[nodiscard]] static RealNumber*
  getAlignedPointer(const RealNumber* e) noexcept;

  /// Get a pointer to the number with a negative sign.
  ///
  /// Since the least significant bit of the memory address of the
  /// number is used to encode the sign of the value, this function just sets
  /// the least significant bit of the memory address of the number to 1.
  /// @param e The number to get the negative pointer for.
  /// @returns A negative pointer to the number.
  [[nodiscard]] static RealNumber*
  getNegativePointer(const RealNumber* e) noexcept;

  /// Flip the sign of the number pointer.
  ///
  /// @param e The number to flip the sign of.
  /// @returns The number with the sign flipped.
  /// @note This function does not change the sign of the value of the number.
  /// It rather changes the sign of the pointer to the number.
  /// @note We do not consider negative zero here, since it is not used in the
  /// DD package. There only exists one zero number, which is positive.
  [[nodiscard]] static RealNumber*
  flipPointerSign(const RealNumber* e) noexcept;

  /// Mark @p e for garbage collection.
  ///
  /// Sets the 2nd least significant bit of the next_ pointer.
  /// @param e The number to mark.
  static void mark(RealNumber* e) noexcept;

  /// Unmark @p e after garbage collection.
  ///
  /// Unsets the 2nd least significant bit of the next_ pointer.
  /// @param e The number to unmark.
  static void unmark(RealNumber* e) noexcept;

  /// Check whether the number is flagged as negative.
  ///
  /// @param e The number to check.
  /// @returns Whether the number is negative.
  [[nodiscard]] static bool isNegativePointer(const RealNumber* e) noexcept;

  /// Check whether the number is flagged as marked.
  ///
  /// @param e The number to check.
  /// @returns Whether the number is marked.
  [[nodiscard]] static bool isMarked(const RealNumber* e) noexcept;

  /// The value of the number.
  ///
  /// The value of the number is a floating point number. The sign of
  /// the value is encoded in the least significant bit of the memory address
  /// of the number. As a consequence, values stored here are always
  /// non-negative. The sign of the value as well as the value itself can be
  /// accessed using the static functions of this struct.
  fp value{};

  /// Absolute tolerance for canonical weights and intermediate comparisons.
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
  static inline fp eps = std::numeric_limits<fp>::epsilon() * 1024;

private:
  /// Pointer tag for a negative value.
  static constexpr uintptr_t NEG_FLAG = 0b01U;
  /// Tag in next_ for an entry that garbage collection must keep.
  static constexpr uintptr_t MARK_FLAG = 0b10U;
};

static_assert(sizeof(RealNumber) == 16);
static_assert(alignof(RealNumber) == 8);

namespace constants {
// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
/// The constant zero.
extern RealNumber zero;
/// The constant one.
extern RealNumber one;
/// The constant sqrt(2)/2 = 1/sqrt(2).
extern RealNumber sqrt2over2;
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

/// Check whether a number is one of the static numbers.
///
/// @param e The number to check.
/// @return Whether the number is one of the static numbers.
[[nodiscard]] constexpr bool isStaticNumber(const RealNumber* e) noexcept {
  return RealNumber::exactlyZero(e) || RealNumber::exactlyOne(e) ||
         RealNumber::exactlySqrt2over2(e);
}
} // namespace constants

constexpr bool RealNumber::exactlyZero(const RealNumber* e) noexcept {
  return e == &constants::zero;
}

constexpr bool RealNumber::exactlyOne(const RealNumber* e) noexcept {
  return e == &constants::one;
}

constexpr bool RealNumber::exactlySqrt2over2(const RealNumber* e) noexcept {
  return e == &constants::sqrt2over2;
}

// Table, node, and cache lookups call these accessors for every edge weight.
// They are inline so that builds without IPO do not pay a call for each.

inline RealNumber* RealNumber::next() const noexcept {
  return getAlignedPointer(reinterpret_cast<RealNumber*>(next_));
}

inline void RealNumber::setNext(LLBase* next) noexcept {
  const auto flags = reinterpret_cast<uintptr_t>(next_) & MARK_FLAG;
  next_ = reinterpret_cast<LLBase*>(reinterpret_cast<uintptr_t>(next) | flags);
}

inline RealNumber* RealNumber::getAlignedPointer(const RealNumber* e) noexcept {
  return reinterpret_cast<RealNumber*>(reinterpret_cast<uintptr_t>(e) &
                                       ~(NEG_FLAG | MARK_FLAG));
}

inline RealNumber*
RealNumber::getNegativePointer(const RealNumber* e) noexcept {
  return reinterpret_cast<RealNumber*>(reinterpret_cast<uintptr_t>(e) |
                                       NEG_FLAG);
}

inline RealNumber* RealNumber::flipPointerSign(const RealNumber* e) noexcept {
  if (exactlyZero(e)) {
    return &constants::zero;
  }
  return reinterpret_cast<RealNumber*>(reinterpret_cast<uintptr_t>(e) ^
                                       NEG_FLAG);
}

// Only package-owned entries participate in collection. Independent packages
// share the static numbers, including their sign-tagged aliases.
inline void RealNumber::mark(RealNumber* e) noexcept {
  auto* p = getAlignedPointer(e);
  if (constants::isStaticNumber(p)) {
    return;
  }
  p->next_ = reinterpret_cast<LLBase*>(reinterpret_cast<uintptr_t>(p->next_) |
                                       MARK_FLAG);
}

inline void RealNumber::unmark(RealNumber* e) noexcept {
  auto* p = getAlignedPointer(e);
  if (constants::isStaticNumber(p)) {
    return;
  }
  p->next_ = reinterpret_cast<LLBase*>(reinterpret_cast<uintptr_t>(p->next_) &
                                       ~MARK_FLAG);
}

inline bool RealNumber::isNegativePointer(const RealNumber* e) noexcept {
  return (reinterpret_cast<uintptr_t>(e) & NEG_FLAG) != 0U;
}

inline bool RealNumber::isMarked(const RealNumber* e) noexcept {
  const RealNumber* p = getAlignedPointer(e);
  return (reinterpret_cast<uintptr_t>(p->next_) & MARK_FLAG) != 0U;
}

inline fp RealNumber::val(const RealNumber* e) noexcept {
  assert(e != nullptr);
  if (isNegativePointer(e)) {
    return -getAlignedPointer(e)->value;
  }
  return e->value;
}

} // namespace dd
