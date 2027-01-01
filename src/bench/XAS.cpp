/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/XAS.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <optional>
#include <string_view>

namespace mqt::bench {

XAS::XAS(XASOptions options) : BenchmarkBase(options, 2) {}

llvm::Expected<XAS> XAS::create(XASOptions options) {
  if (auto error = validateFields(options, "xas")) {
    return error;
  }
  return XAS(options);
}

namespace {

std::complex<double> correlation(XASOptions options) {
  if (options.timeIndex == 0) {
    return 1.;
  }
  const auto sites = static_cast<double>(options.sites);
  const auto spacing = 2. * std::numbers::pi / sites;
  const auto time = static_cast<double>(options.timeIndex) * XAS::TIME_STEP;
  // Modes k and n-k have the same energy. Only 0 and n/2 are unpaired.
  std::complex<double> pairs{};
  for (size_t k = 1; k <= (options.sites - 1) / 2; ++k) {
    const auto energy = 3. - (2. * std::cos(spacing * static_cast<double>(k)));
    pairs += std::polar(1., -energy * time);
  }
  auto sum = std::polar(1., -time) + 2. * pairs;
  if (options.sites % 2 == 0) {
    sum += std::polar(1., -5. * time);
  }
  return sum / sites;
}

double jointProbability(std::complex<double> value, std::string_view outcome) {
  const auto real = outcome[0] == '0' ? value.real() : -value.real();
  const auto imag = outcome[1] == '0' ? value.imag() : -value.imag();
  return (1. + real) * (1. + imag) / 4.;
}

} // namespace

double XAS::probability(std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  return jointProbability(correlation(options_), outcome);
}

llvm::Expected<Evaluation> XAS::evaluate(const Counts& counts) const {
  // Sum the spectrum once, after count validation.
  std::optional<std::complex<double>> value;
  return detail::evaluate(
      counts, output_.width,
      [&](std::string_view outcome) {
        if (!value) {
          value = correlation(options_);
        }
        return jointProbability(*value, outcome);
      },
      nullptr);
}

template class BenchmarkBase<XAS, XASOptions>;

} // namespace mqt::bench
