/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace mqt::bench::detail {

[[nodiscard]] inline size_t countTransitions(llvm::StringRef bits) {
  size_t transitions = 0;
  for (size_t index = 1; index < bits.size(); ++index) {
    if (bits[index - 1] != bits[index]) {
      ++transitions;
    }
  }
  return transitions;
}

[[nodiscard]] inline std::optional<uint64_t>
parseBinaryValue(const std::string_view bitstring) {
  uint64_t value = 0;
  const auto* const begin = bitstring.data();
  const auto* const end = std::to_address(bitstring.end());
  const auto [parsedEnd, error] =
      std::from_chars(begin, end, value, /*base=*/2);
  if (error != std::errc{} || parsedEnd != end) {
    return std::nullopt;
  }
  return value;
}

/// Parse validated binary digits one word at a time to keep wide inputs linear.
[[nodiscard]] inline llvm::APInt outcomeBits(std::string_view bits) {
  const auto width = static_cast<unsigned>(bits.size());
  llvm::APInt value(width, 0);
  for (unsigned i = 0; i < width; i += 64) {
    const auto count = std::min(64U, width - i);
    value.insertBits(*parseBinaryValue(bits.substr(width - i - count, count)),
                     i, count);
  }
  return value;
}

/// Compute N sin(πd/N) for the wrapped bin distance d and N = 2^width.
/// Separate the fractional offset to preserve tiny distances across zero.
[[nodiscard]] inline double fourierDenominator(llvm::APInt distance,
                                               double offset) {
  if (distance.isNegative()) {
    distance.negate();
    offset = -offset;
  }
  const auto bits = distance.getActiveBits();
  if (bits > 538) {
    // At 2^538 bins the squared reciprocal already underflows binary64.
    return std::numeric_limits<double>::infinity();
  }
  double bins = 0.;
  if (bits <= 64) {
    bins = static_cast<double>(distance.getZExtValue());
  } else {
    llvm::APFloat wide(0.);
    wide.convertFromAPInt(distance, /*IsSigned=*/false,
                          llvm::APFloat::rmNearestTiesToEven);
    bins = wide.convertToDouble();
  }
  // At small angles replacing sin(x) by x costs at most x²/6 relatively.
  const double scaled = std::numbers::pi * (bins + offset);
  const auto width = static_cast<int>(distance.getBitWidth());
  const double angle = std::ldexp(scaled, -width);
  return std::abs(angle) < std::sqrt(std::numeric_limits<double>::epsilon())
             ? scaled
             : std::ldexp(std::sin(angle), width);
}

[[nodiscard]] inline llvm::Expected<size_t> validateCounts(const Counts& counts,
                                                           const size_t width) {
  if (counts.empty()) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "counts must not be empty");
  }

  size_t totalShots = 0;
  for (const auto& [outcome, count] : counts) {
    if (auto error = validateOutcome(outcome, width)) {
      return error;
    }
    if (count > std::numeric_limits<size_t>::max() - totalShots) {
      return llvm::createStringError(std::errc::value_too_large,
                                     "total shot count exceeds size_t");
    }
    totalShots += count;
  }
  if (totalShots == 0) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "total shot count must be positive");
  }

  return totalShots;
}

[[nodiscard]] inline double fraction(size_t part, size_t total) {
  // NOLINTBEGIN(google-runtime-float)
  return static_cast<double>(static_cast<long double>(part) /
                             static_cast<long double>(total));
  // NOLINTEND(google-runtime-float)
}

using SuccessPredicate = llvm::function_ref<bool(std::string_view, double)>;

[[nodiscard]] inline llvm::Expected<Evaluation>
evaluate(const Counts& counts, size_t width,
         llvm::function_ref<double(std::string_view)> probability,
         SuccessPredicate succeeds) {
  auto totalShots = validateCounts(counts, width);
  if (!totalShots) {
    return totalShots.takeError();
  }
  size_t hits = 0;

  // Extended precision prevents avoidable loss while summing distributions.
  // NOLINTBEGIN(google-runtime-float)
  const auto shots = static_cast<long double>(*totalShots);
  long double observedDistance = 0.L;
  long double observedIdealMass = 0.L;
  long double coefficient = 0.L;
  for (const auto& [outcome, count] : counts) {
    const auto mass = probability(outcome);
    if (succeeds && succeeds(outcome, mass)) {
      hits += count;
    }
    const auto ideal = static_cast<long double>(mass);
    const auto observed = static_cast<long double>(count);
    // Compare in shots so the distance needs only one division.
    observedDistance += std::abs(observed - (ideal * shots));
    observedIdealMass += ideal;
    // Normalize after summation so a positive ideal does not underflow first.
    coefficient += std::sqrt(observed * ideal);
  }

  observedDistance /= shots;
  const auto missingIdealMass = std::max(0.L, 1.L - observedIdealMass);
  const auto totalVariation =
      std::clamp((observedDistance + missingIdealMass) / 2.L, 0.L, 1.L);
  const auto fidelity = std::clamp(coefficient * coefficient / shots, 0.L, 1.L);
  // NOLINTEND(google-runtime-float)
  return Evaluation{
      .shots = *totalShots,
      .totalVariationDistance = static_cast<double>(totalVariation),
      .squaredHellingerFidelity = static_cast<double>(fidelity),
      .successProbability =
          succeeds ? std::optional{fraction(hits, *totalShots)} : std::nullopt,
  };
}

[[nodiscard]] inline llvm::Expected<Evaluation>
evaluateDeterministic(const Counts& counts, const std::string& expected) {
  auto total = validateCounts(counts, expected.size());
  if (!total) {
    return total.takeError();
  }
  const auto it = counts.find(expected);
  const auto hits = it == counts.end() ? 0 : it->second;
  // A point mass has fidelity equal to its observed probability. Compute
  // the missed fraction independently so a single miss stays visible.
  const auto success = fraction(hits, *total);
  return Evaluation{
      .shots = *total,
      .totalVariationDistance = fraction(*total - hits, *total),
      .squaredHellingerFidelity = success,
      .successProbability = success,
  };
}

template <class Benchmark>
[[nodiscard]] llvm::Expected<Evaluation>
evaluate(const Benchmark& benchmark, const Counts& counts,
         SuccessPredicate succeeds = nullptr) {
  return evaluate(
      counts, benchmark.output().width,
      [&benchmark](std::string_view outcome) {
        return benchmark.probability(outcome);
      },
      succeeds);
}

} // namespace mqt::bench::detail

namespace mqt::bench {

template <class Derived, class Options>
llvm::Expected<Evaluation>
BenchmarkBase<Derived, Options>::evaluate(const Counts& counts) const
  requires HasProbability<Derived>
{
  return detail::evaluate(static_cast<const Derived&>(*this), counts);
}

} // namespace mqt::bench
