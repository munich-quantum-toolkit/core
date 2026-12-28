/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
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

#include "EvaluationUtils.hpp" // IWYU pragma: keep

#include "llvm/Support/Error.h"

#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <string_view>

namespace mqt::bench {

XAS::XAS(XASOptions options) : BenchmarkBase(options, 2) {}

llvm::Expected<XAS> XAS::create(XASOptions options) {
  if (auto error = validateFields(options, "xas")) {
    return error;
  }
  return XAS(options);
}

double XAS::probability(std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  const auto sites = static_cast<double>(options_.sites);
  const auto spacing = 2. * std::numbers::pi / sites;
  const auto time = static_cast<double>(options_.timeIndex) * TIME_STEP;
  std::complex<double> correlation{};
  for (size_t k = 0; k < options_.sites; ++k) {
    const auto energy = 3. - (2. * std::cos(spacing * static_cast<double>(k)));
    correlation += std::polar(1., -energy * time);
  }
  correlation /= sites;
  const auto real =
      outcome[0] == '0' ? correlation.real() : -correlation.real();
  const auto imag =
      outcome[1] == '0' ? correlation.imag() : -correlation.imag();
  return (1. + real) * (1. + imag) / 4.;
}

template class BenchmarkBase<XAS, XASOptions>;

} // namespace mqt::bench
