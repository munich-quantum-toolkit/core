/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/GroverWeakMeasurement.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <system_error>
#include <utility>

namespace mqt::bench {
namespace {

[[nodiscard]] double defaultMeasurementStrength(const size_t qubits) {
  return std::exp2(-static_cast<double>(qubits) / 2.);
}

} // namespace

GroverWeakMeasurement::GroverWeakMeasurement(
    GroverWeakMeasurementOptions options)
    : BenchmarkBase(std::move(options)) {
  output_.width = qubits() + 1;

  // Track the unnormalized marked and uniform unmarked amplitudes on
  // the branch where every probe so far has missed.
  const auto initial = defaultMeasurementStrength(qubits());
  const auto rest = std::sqrt(1. - (initial * initial));
  const auto strength = *options_.measurementStrength;
  const auto keep = std::sqrt(1. - strength);
  const auto sine = 2. * initial * rest;
  const auto offset = -2. * initial * initial;
  // One Grover rotation followed by attenuation of the marked component.
  // Store the difference from identity to retain small changes at large n.
  struct Step {
    double a, b, c, d;
  };
  Step step{
      .a = (keep * offset) - (strength / (1. + keep)),
      .b = keep * sine,
      .c = -sine,
      .d = offset,
  };
  auto marked = initial;
  auto other = rest;
  for (auto probes = maxProbes(); probes != 0; probes >>= 1U) {
    const auto [a, b, c, d] = step;
    if ((probes & 1U) != 0) {
      const auto next = marked + (a * marked) + (b * other);
      other += (c * marked) + (d * other);
      marked = next;
    }
    // (I + step)^2 - I
    const auto trace = 2. + a + d;
    step = {
        .a = (a * (2. + a)) + (b * c),
        .b = b * trace,
        .c = c * trace,
        .d = (d * (2. + d)) + (b * c),
    };
  }
  missedMark_ = marked * marked;
  missedOther_ = other * other * initial * initial / (rest * rest);
  detected_ = std::max(0., 1. - missedMark_ - (other * other));
}

llvm::Expected<GroverWeakMeasurement>
GroverWeakMeasurement::create(GroverWeakMeasurementOptions options) {
  const auto width = options.markedBitstring.size();
  if (width < 2 || width > GroverWeakMeasurementOptions::MAX_QUBITS) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "weak-measurement Grover requires a marked bitstring of width 2 "
        "through 2044");
  }
  if (auto error =
          validateOutcome(options.markedBitstring, width, "marked_bitstring")) {
    return error;
  }

  const auto maximumStrength = defaultMeasurementStrength(width);
  if (!options.measurementStrength) {
    options.measurementStrength = maximumStrength;
  }
  if (!std::isfinite(*options.measurementStrength) ||
      *options.measurementStrength <= 0. ||
      *options.measurementStrength > maximumStrength) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "weak-measurement Grover measurement strength must be finite and in "
        "(0, 2^(-n/2)]");
  }
  return GroverWeakMeasurement(std::move(options));
}

size_t GroverWeakMeasurement::qubits() const noexcept {
  return options_.markedBitstring.size();
}

size_t GroverWeakMeasurement::maxProbes() const noexcept {
  // JEFF represents loop counters with signed 32-bit integers.
  return static_cast<size_t>(
      std::min<double>(std::round(1. / defaultMeasurementStrength(qubits())),
                       std::numeric_limits<int32_t>::max()));
}

double
GroverWeakMeasurement::probability(const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  const bool marked = outcome.substr(1) == options_.markedBitstring;
  if (outcome.front() == '1') {
    return marked ? detected_ : 0.;
  }
  return marked ? missedMark_ : missedOther_;
}

llvm::Expected<Evaluation>
GroverWeakMeasurement::evaluate(const Counts& counts) const {
  return detail::evaluate(
      *this, counts, [this](std::string_view outcome, double) {
        return outcome.front() == '1' &&
               outcome.substr(1) == options_.markedBitstring;
      });
}

} // namespace mqt::bench
