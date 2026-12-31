/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QFT.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/ADT/APFloat.h"
#include "llvm/Support/Error.h"

#include <cassert>
#include <cmath>
#include <numbers>
#include <string_view>
#include <utility>

namespace mqt::bench {

QFT::QFT(QFTOptions options) : BenchmarkBase(std::move(options)) {
  output_.width = options_.frequency.size();
}

llvm::Expected<QFT> QFT::create(QFTOptions options) {
  if (auto error = validateFields(options, "QFT")) {
    return error;
  }
  if (auto error = validateOutcome(options.frequency, options.frequency.size(),
                                   "frequency")) {
    return error;
  }
  return QFT(std::move(options));
}

double QFT::probability(const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  const auto& frequency = options_.frequency;
  // The half-length geometric sum vanishes at every other bin except the peak.
  if (outcome.back() == frequency.back()) {
    return outcome == frequency ? 0.5 : 0.;
  }

  // Subtract modulo N = 2^width before rounding, even across the wrap at zero.
  const auto distance =
      (detail::outcomeBits(outcome) - detail::outcomeBits(frequency)).abs();
  llvm::APFloat bins(0.);
  bins.convertFromAPInt(distance, /*IsSigned=*/false,
                        llvm::APFloat::rmNearestTiesToEven);
  const auto scaled = std::numbers::pi * bins.convertToDouble();
  if (!std::isfinite(scaled)) {
    return 0.; // The probability underflows long before πd overflows.
  }
  // Factor N sin(πd/N) so neither N nor its reciprocal must fit in a double.
  const auto angle = std::ldexp(scaled, -static_cast<int>(output_.width));
  const auto denominator =
      angle == 0. ? scaled : scaled * (std::sin(angle) / angle);
  return 2. / denominator / denominator;
}

template class BenchmarkBase<QFT, QFTOptions>;

} // namespace mqt::bench
