/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/ComplexValue.hpp"

#include "dd/ComplexNumbers.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Export.hpp"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>

namespace dd {
bool ComplexValue::approximatelyEquals(const ComplexValue& c) const noexcept {
  return ComplexNumbers::approximatelyEquals(r, c.r) &&
         ComplexNumbers::approximatelyEquals(i, c.i);
}

bool ComplexValue::approximatelyZero() const noexcept {
  return ComplexNumbers::approximatelyZero(r) &&
         ComplexNumbers::approximatelyZero(i);
}

std::pair<std::uint64_t, std::uint64_t>
ComplexValue::getLowestFraction(const fp x,
                                const std::uint64_t maxDenominator) {
  assert(x >= 0.);

  if (!(x < 0x1p64)) {
    return {0U, 1U};
  }
  // Start at the integer part instead of counting up to it.
  std::pair<std::uint64_t, std::uint64_t> lowerBound{
      static_cast<std::uint64_t>(x), 1U};
  if (x - static_cast<fp>(lowerBound.first) <= ComplexNumbers::tolerance()) {
    return lowerBound;
  }
  std::pair<std::uint64_t, std::uint64_t> upperBound{1U, 0U};

  while ((lowerBound.second <= maxDenominator) &&
         (upperBound.second <= maxDenominator)) {
    auto const num = lowerBound.first + upperBound.first;
    auto const den = lowerBound.second + upperBound.second;
    auto const median = static_cast<fp>(num) / static_cast<fp>(den);
    if (std::abs(x - median) <= ComplexNumbers::tolerance()) {
      if (den <= maxDenominator) {
        return std::pair{num, den};
      }
      if (upperBound.second > lowerBound.second) {
        return upperBound;
      }
      return lowerBound;
    }
    if (x > median) {
      lowerBound = {num, den};
    } else {
      upperBound = {num, den};
    }
  }
  if (lowerBound.second > maxDenominator) {
    return upperBound;
  }
  return lowerBound;
}

namespace {
enum class Coefficient : std::uint8_t { Real, Imaginary, Phase };

void printCoefficient(llvm::raw_ostream& os, fp value, Coefficient part,
                      int precision = -1) {
  const bool phase = part == Coefficient::Phase;
  const auto* suffix = part == Coefficient::Imaginary ? "i" : "";
  for (const fp unit : {1., SQRT2_2, PI}) {
    const auto scaled = value / unit;
    const auto [num, den] = ComplexValue::getLowestFraction(scaled);
    const auto error = scaled - (static_cast<fp>(num) / static_cast<fp>(den));
    // Phase labels use a strict tolerance, Cartesian components include it.
    if (phase ? std::abs(error) >= ComplexNumbers::tolerance()
              : !ComplexNumbers::approximatelyZero(error)) {
      continue;
    }

    if (phase && (num != 1 || unit == PI)) {
      os << ' ';
    }
    if (num != 1 || (part == Coefficient::Real && unit != PI)) {
      os << num;
    }
    if (unit == PI) {
      os << "π";
    }
    os << suffix;
    if (unit == SQRT2_2) {
      if (den == 1) {
        os << "/√2";
      } else {
        os << "/(" << den << "√2)";
      }
    } else if (den != 1) {
      os << '/' << den;
    }
    return;
  }
  if (phase) {
    os << ' ';
  }
  os << ComplexValue::toString(value, 0., false, precision) << suffix;
}
} // namespace

void ComplexValue::printFormatted(llvm::raw_ostream& os, fp num, bool imaginary,
                                  int precision) {
  if (std::signbit(num)) {
    os << '-';
  } else if (imaginary) {
    os << '+';
  }
  if (ComplexNumbers::approximatelyZero(num)) {
    os << (imaginary ? "0i" : "0");
    return;
  }
  printCoefficient(os, std::abs(num),
                   imaginary ? Coefficient::Imaginary : Coefficient::Real,
                   precision);
}

void printPhaseFormatted(llvm::raw_ostream& os, fp r) {
  const auto phase = r / PI;
  os << (std::signbit(phase) ? "ℯ(-iπ" : "ℯ(iπ");
  printCoefficient(os, std::abs(phase), Coefficient::Phase);
  os << ')';
}

std::string ComplexValue::toString(const fp& real, const fp& imag,
                                   bool formatted, int precision) {
  std::string result;
  llvm::raw_string_ostream ss(result);
  const auto number = [precision](fp value) {
    llvm::SmallString<32> text;
    llvm::APFloat(value).toString(
        text,
        precision < 0 ? 6U : static_cast<unsigned>(std::max(1, precision)));
    return text;
  };
  const auto zero = [formatted](fp value) {
    return formatted ? ComplexNumbers::approximatelyZero(value) : value == 0.;
  };

  if (zero(real) && zero(imag)) {
    return "0";
  }

  if (!zero(real)) {
    if (formatted) {
      printFormatted(ss, real, false, precision);
    } else {
      ss << number(real);
    }
  }
  if (!zero(imag)) {
    if (formatted) {
      if (ComplexNumbers::approximatelyEquals(real, imag)) {
        ss << "(1+i)";
        return result;
      }
      if (ComplexNumbers::approximatelyEquals(real, -imag)) {
        ss << "(1-i)";
        return result;
      }
      printFormatted(ss, imag, true, precision);
    } else {
      if (zero(real)) {
        ss << number(imag);
      } else {
        if (imag > 0.) {
          ss << "+";
        }
        ss << number(imag);
      }
      ss << "i";
    }
  }

  return result;
}

// Computes an approximation of ac+bd
namespace {
fp kahan(const fp a, const fp b, const fp c, const fp d) {
  // w = RN(b * d)
  const auto w = b * d;
  // e = RN(b * d - w)
  const auto e = std::fma(b, d, -w);
  // f = RN(a * c + w)
  const auto f = std::fma(a, c, w);
  // g = RN(f + e)
  return f + e;
}
} // namespace

ComplexValue operator/(const ComplexValue& c1, const ComplexValue& c2) {
  // Avoid squaring a scalar denominator outside the squared floating range.
  if (c2.i == 0.) {
    return c1 / c2.r;
  }
  if (c2.r == 0.) {
    return {c1.i / c2.i, -c1.r / c2.i};
  }
  // Implements the CompDivT algorithm from
  // https://ens-lyon.hal.science/ensl-00734339v2

  // Selects the denominator with the smallest relative error bound
  const auto d = std::abs(c2.i) <= std::abs(c2.r)
                     ? std::fma(c2.r, c2.r, c2.i * c2.i)
                     : std::fma(c2.i, c2.i, c2.r * c2.r);
  // evaluates c1.r * c2.r + c1.i * c2.i
  const auto gr = kahan(c1.r, c1.i, c2.r, c2.i);
  // evaluates c1.i * c2.r - c1.r * c2.i
  const auto gi = kahan(c1.i, -c1.r, c2.r, c2.i);
  return {gr / d, gi / d};
}

llvm::raw_ostream& operator<<(llvm::raw_ostream& os, const ComplexValue& c) {
  return os << ComplexValue::toString(c.r, c.i);
}

} // namespace dd

std::size_t std::hash<dd::ComplexValue>::operator()(
    const dd::ComplexValue& c) const noexcept {
  const auto hashComponent = [](dd::fp value) {
    const auto rounded = std::round(value / dd::ComplexNumbers::tolerance());
    // Rounded values are integers whose low mantissa bits are zero, and
    // std::hash may return those bits unchanged. Mix before combining.
    return rounded == 0. ? size_t{0}
                         : dd::murmur64(std::bit_cast<uint64_t>(rounded));
  };
  return dd::combineHash(hashComponent(c.r), hashComponent(c.i));
}
