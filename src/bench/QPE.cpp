/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QPE.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"

#include "EvaluationUtils.hpp" // IWYU pragma: keep
#include "FourierUtils.hpp"

#include "llvm/ADT/APInt.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <string_view>
#include <system_error>
#include <utility>

namespace mqt::bench {
Phase::Phase(uint64_t numerator, const uint64_t denominator) {
  numerator %= denominator;
  const auto divisor = std::gcd(numerator, denominator);
  numerator_ = numerator / divisor;
  denominator_ = denominator / divisor;
}

llvm::Expected<Phase> Phase::create(uint64_t numerator, uint64_t denominator) {
  if (denominator == 0) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "phase denominator must not be zero");
  }
  return Phase(numerator, denominator);
}

uint64_t Phase::numerator() const noexcept { return numerator_; }

uint64_t Phase::denominator() const noexcept { return denominator_; }

QPE::QPE(QPEOptions options) : BenchmarkBase(options, options.precision) {
  const auto bits = static_cast<unsigned>(options_.precision);
  // Keep the entire numerator when scaling the phase by 2^precision.
  llvm::APInt scaled(bits + 64, options_.phase.numerator());
  scaled <<= bits;
  const auto denominator = options_.phase.denominator();
  uint64_t remainder = 0;
  llvm::APInt::udivrem(scaled, denominator, nearestOutcome_, remainder);
  nearestOutcome_ = nearestOutcome_.trunc(bits);
  // Center the offset on the nearest bin to avoid subtracting nearly equal
  // floating-point numbers when the phase lies just below a bin.
  if (remainder > denominator / 2) {
    ++nearestOutcome_;
    offset_ = -static_cast<double>(denominator - remainder);
  } else {
    offset_ = static_cast<double>(remainder);
  }
  offset_ /= static_cast<double>(denominator);
  sine_ = std::sin(std::numbers::pi * offset_);
}

llvm::Expected<QPE> QPE::create(QPEOptions options) {
  if (options.precision == 0 || options.precision > QPEOptions::MAX_PRECISION) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "QPE precision must be between 1 and 1000000");
  }
  if (options.method != QPEMethod::Standard &&
      options.method != QPEMethod::Iterative) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "unknown QPE method");
  }

  return QPE(options);
}

double QPE::probability(const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  auto observed = detail::outcomeBits(outcome);
  if (offset_ == 0.) {
    return observed == nearestOutcome_ ? 1. : 0.;
  }
  const auto ratio =
      sine_ / detail::fourierDenominator(std::move(observed) - nearestOutcome_,
                                         -offset_);
  return std::min(ratio * ratio, 1.);
}

template class BenchmarkBase<QPE, QPEOptions>;

} // namespace mqt::bench
