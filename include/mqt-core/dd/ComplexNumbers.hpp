/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file ComplexNumbers.hpp
/// Complex-number table and arithmetic manager for decision diagrams.

#pragma once

#include "dd/CachedEdge.hpp"
#include "dd/Complex.hpp"
#include "dd/ComplexTable.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"

#include "llvm/Support/Error.h"

#include <complex>
#include <cstddef>
#include <limits>

namespace dd {

struct ComplexValue;

/// A class for managing complex numbers in the DD package.
class ComplexNumbers {

public:
  /// Intern weights in the given table.
  explicit ComplexNumbers(ComplexTable& table, bool exactMatrixWeights = false)
      : exactMatrixWeights_(exactMatrixWeights), uniqueTable(&table) {}

  /// Set the numerical tolerance for comparisons of floats.
  ///
  /// This is global to all packages. Existing DDs are not recanonicalized.
  ///
  /// @param tol The new positive, normal tolerance.
  /// Return failure if the tolerance is not positive and normal.
  [[nodiscard]] static llvm::Error setTolerance(fp tol);

  /// Get the absolute tolerance for canonical weights and comparisons.
  [[nodiscard]] static fp tolerance() noexcept { return tolerance_; }

  /// Check whether two real numbers differ by at most the tolerance.
  [[nodiscard]] static bool approximatelyEquals(fp left, fp right) noexcept;

  /// Check whether a real number is at most the tolerance in magnitude.
  [[nodiscard]] static bool approximatelyZero(fp value) noexcept;

  /// Compute the squared magnitude of a complex number.
  ///
  /// @param a The complex number.
  /// @returns The squared magnitude.
  [[nodiscard]] static fp mag2(const Complex& a) noexcept {
    return a.magnitudes().mag2();
  }

  /// Compute the magnitude of a complex number.
  ///
  /// @param a The complex number.
  /// @returns The magnitude.
  [[nodiscard]] static fp mag(const Complex& a) noexcept {
    return a.magnitudes().mag();
  }

  /// Compute the argument of a complex number.
  ///
  /// @param a The complex number.
  /// @returns The argument.
  [[nodiscard]] static fp arg(const Complex& a) noexcept;

  /// Compute the complex conjugate of a complex number.
  ///
  /// @param a The complex number.
  /// @returns The complex conjugate.
  /// @note Conjugation only changes the pointer tags.
  [[nodiscard]] static Complex conj(const Complex& a) noexcept {
    if (a.entry()->im == 0.) {
      return a;
    }
    return Complex::tagged(a.entry(), a.tag() ^ Complex::NEG_IM);
  }

  /// Compute the negation of a complex number.
  ///
  /// @param a The complex number.
  /// @returns The negation.
  [[nodiscard]] static Complex neg(const Complex& a) noexcept {
    const auto signs = (a.entry()->re != 0. ? Complex::NEG_RE : 0U) |
                       (a.entry()->im != 0. ? Complex::NEG_IM : 0U);
    return Complex::tagged(a.entry(), a.tag() ^ signs);
  }

  /// Lookup a complex value in the complex table; if not found add it.
  ///
  /// @param c The complex number.
  /// @return The found or added complex number.
  [[nodiscard]] Complex lookup(const Complex& c) {
    if (c.isStatic()) {
      return c;
    }
    return lookup(c.real(), c.imag());
  }

  /// @see lookup(fp r, fp i)
  [[nodiscard]] Complex lookup(const std::complex<fp>& c) {
    return lookup(c.real(), c.imag());
  }

  /// @see lookup(fp r, fp i)
  [[nodiscard]] Complex lookup(const ComplexValue& c) {
    return lookup(c.r, c.i);
  }

  /// Lookup a real value in the complex table; if not found add it.
  ///
  /// @param r The real number.
  /// @return The found or added complex number with real part r and imaginary
  /// part zero.
  [[nodiscard]] Complex lookup(const fp r) {
    return uniqueTable->lookup(r, 0.);
  }

  /// Lookup a complex value in the complex table; if not found add it.
  ///
  /// @param r The real part.
  /// @param i The imaginary part.
  /// @return The found or added complex number.
  /// @see ComplexTable::lookup
  [[nodiscard]] Complex lookup(const fp r, const fp i) {
    return uniqueTable->lookup(r, i);
  }

  /// Preserve matrix root components, including nonzero values below tolerance.
  ///
  /// Ordinary packages still snap near the nonzero special constants.
  [[nodiscard]] Complex lookupRoot(const ComplexValue& c) {
    return uniqueTable->lookupRoot(c.r, c.i, !exactMatrixWeights_);
  }

  /// Whether this package retains distinct matrix weight components.
  [[nodiscard]] bool exactMatrixWeights() const { return exactMatrixWeights_; }

  /// Intern a normalized matrix edge weight.
  [[nodiscard]] Complex lookupMatrixWeight(const ComplexValue& c) {
    return exactMatrixWeights_ ? lookupRoot(c) : lookup(c);
  }

  /// Turn a root CachedEdge into Edge via lookup.
  ///
  /// Matrix roots preserve range; vector roots retain ordinary lookup.
  ///
  /// @tparam Node The type of the node.
  /// @param ce The cached edge.
  /// @return The edge with looked-up weight. The zero terminal if the new
  /// weight is exactly zero.
  template <class Node>
  [[nodiscard]] Edge<Node> lookup(const CachedEdge<Node>& ce) {
    const auto weight = [&] {
      if constexpr (IsMatrix<Node>) {
        return lookupRoot(ce.w);
      } else {
        return lookup(ce.w);
      }
    }();
    auto e = Edge<Node>{ce.p, weight};
    if (e.w.exactlyZero()) {
      e.p = Node::getTerminal();
    }
    return e;
  }

private:
  bool exactMatrixWeights_;

  /// The default is 1024 times the machine epsilon.
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
  static inline fp tolerance_ = std::numeric_limits<fp>::epsilon() * 1024;

  /// A pointer to the unique table to use for calculations
  ComplexTable* uniqueTable;
};
} // namespace dd
