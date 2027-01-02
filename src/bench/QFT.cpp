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

#include "EvaluationUtils.hpp" // IWYU pragma: keep
#include "FourierUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <string_view>
#include <utility>

namespace mqt::bench {

QFT::QFT(QFTOptions options)
    : BenchmarkBase(std::move(options)),
      frequency_(detail::outcomeBits(options_.frequency)) {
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
  // The half-length geometric sum vanishes at every other bin except the peak.
  if (outcome.back() == options_.frequency.back()) {
    return outcome == options_.frequency ? 0.5 : 0.;
  }

  const auto denominator =
      detail::fourierDenominator(detail::outcomeBits(outcome) - frequency_, 0.);
  return 2. / denominator / denominator;
}

template class BenchmarkBase<QFT, QFTOptions>;

} // namespace mqt::bench
