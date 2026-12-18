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

  std::pair<std::uint64_t, std::uint64_t> lowerBound{0U, 1U};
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

void ComplexValue::printFormatted(llvm::raw_ostream& os, fp num, bool imaginary,
                                  int precision) {
  if (std::signbit(num)) {
    os << "-";
    num = -num;
  } else if (imaginary) {
    os << "+";
  }

  if (ComplexNumbers::approximatelyZero(num)) {
    os << "0" << (imaginary ? "i" : "");
    return;
  }

  const auto absnum = std::abs(num);
  auto fraction = getLowestFraction(absnum);
  auto approx =
      static_cast<fp>(fraction.first) / static_cast<fp>(fraction.second);

  // suitable fraction a/b found
  if (const auto error = absnum - approx;
      ComplexNumbers::approximatelyZero(error)) {
    if (fraction.first == 1U && fraction.second == 1U) {
      os << (imaginary ? "i" : "1");
    } else if (fraction.second == 1U) {
      os << fraction.first << (imaginary ? "i" : "");
    } else if (fraction.first == 1U) {
      os << (imaginary ? "i" : "1") << "/" << fraction.second;
    } else {
      os << fraction.first << (imaginary ? "i" : "") << "/" << fraction.second;
    }

    return;
  }

  const auto abssqrt = absnum / SQRT2_2;
  fraction = getLowestFraction(abssqrt);
  approx = static_cast<fp>(fraction.first) / static_cast<fp>(fraction.second);
  // suitable fraction a/(b * sqrt(2)) found
  if (const auto error = abssqrt - approx;
      ComplexNumbers::approximatelyZero(error)) {

    if (fraction.first == 1U && fraction.second == 1U) {
      os << (imaginary ? "i" : "1") << "/√2";
    } else if (fraction.second == 1U) {
      os << fraction.first << (imaginary ? "i" : "") << "/√2";
    } else if (fraction.first == 1U) {
      os << (imaginary ? "i" : "1") << "/(" << fraction.second << "√2)";
    } else {
      os << fraction.first << (imaginary ? "i" : "") << "/(" << fraction.second
         << "√2)";
    }
    return;
  }

  const auto abspi = absnum / PI;
  fraction = getLowestFraction(abspi);
  approx = static_cast<fp>(fraction.first) / static_cast<fp>(fraction.second);
  // suitable fraction a/b π found
  if (const auto error = abspi - approx;
      ComplexNumbers::approximatelyZero(error)) {
    const std::string imagUnit = imaginary ? "i" : "";

    if (fraction.first == 1U && fraction.second == 1U) {
      os << "π" << imagUnit;
    } else if (fraction.second == 1U) {
      os << fraction.first << "π" << imagUnit;
    } else if (fraction.first == 1U) {
      os << "π" << imagUnit << "/" << fraction.second;
    } else {
      os << fraction.first << "π" << imagUnit << "/" << fraction.second;
    }
    return;
  }

  if (imaginary) { // default
    os << toString(num, 0., false, precision) << "i";
  } else {
    os << toString(num, 0., false, precision);
  }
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
