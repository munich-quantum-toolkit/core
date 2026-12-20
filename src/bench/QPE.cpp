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

#include "bench/Evaluation.hpp"

#include "EvaluationUtils.hpp"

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

namespace mqt::bench {
namespace {

// Extended precision delays overflow and cancellation in the analytic model.
// NOLINTBEGIN(google-runtime-float)
[[nodiscard]] long double sinc(const long double value) {
  if (value == 0.L) {
    return 1.L;
  }
  const auto argument = std::numbers::pi_v<long double> * value;
  return std::sin(argument) / argument;
}
// NOLINTEND(google-runtime-float)

} // namespace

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

QPE::QPE(QPEOptions options)
    : options_(options),
      output_{.name = "result", .width = options_.precision} {
  const auto bits = static_cast<unsigned>(options_.precision);
  // Keep the entire numerator when scaling the phase by 2^precision.
  llvm::APInt scaled(bits + 64, options_.phase.numerator());
  scaled <<= bits;
  llvm::APInt::udivrem(scaled, options_.phase.denominator(), lowerOutcome_,
                       scaledRemainder_);
  lowerOutcome_ = lowerOutcome_.trunc(bits);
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

const QPEOptions& QPE::options() const noexcept { return options_; }

const Output& QPE::output() const noexcept { return output_; }

double QPE::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  const auto width = lowerOutcome_.getBitWidth();
  // Set bits directly so parsing stays linear even for a million-bit outcome.
  llvm::APInt observed(width, 0);
  for (unsigned i = 0; i < width; ++i) {
    if (outcome[i] == '1') {
      observed.setBit(width - i - 1);
    }
  }

  // Subtraction wraps at the output width, with half a turn negative.
  const auto difference = lowerOutcome_ - observed;
  const auto distance = difference.abs();
  const auto bits = distance.getActiveBits();
  if (bits > 600) {
    return 0.;
  }

  const auto denominator = options_.phase.denominator();
  // NOLINTBEGIN(google-runtime-float)
  long double magnitude = 0.L;
  for (unsigned i = bits; i > 0; --i) {
    magnitude = (magnitude * 2.L) + static_cast<long double>(distance[i - 1]);
  }
  if (difference.isNegative()) {
    magnitude = (magnitude - 1.L) +
                (static_cast<long double>(denominator - scaledRemainder_) /
                 static_cast<long double>(denominator));
  } else {
    magnitude += static_cast<long double>(scaledRemainder_) /
                 static_cast<long double>(denominator);
  }

  if (magnitude == 0.L) {
    return 1.;
  }

  const auto reflectedRemainder =
      std::min(scaledRemainder_, denominator - scaledRemainder_);
  const auto sine = std::sin(std::numbers::pi_v<long double> *
                             static_cast<long double>(reflectedRemainder) /
                             static_cast<long double>(denominator));
  const auto numerator = sine / (std::numbers::pi_v<long double> * magnitude);

  const auto scaledMagnitude =
      std::ldexp(magnitude, -static_cast<int>(options_.precision));
  const auto denominatorFactor = sinc(scaledMagnitude);
  const auto ratio = numerator / denominatorFactor;
  const auto probability =
      static_cast<double>(std::clamp(ratio * ratio, 0.L, 1.L));
  // NOLINTEND(google-runtime-float)
  return probability;
}

llvm::Expected<Evaluation> QPE::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts);
}

} // namespace mqt::bench
