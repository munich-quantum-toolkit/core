/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/ToffoliHeavy.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp" // IWYU pragma: keep

#include "llvm/Support/Error.h"

#include <cassert>
#include <cmath>
#include <string_view>

namespace mqt::bench {

ToffoliHeavy::ToffoliHeavy(ToffoliHeavyOptions options)
    : BenchmarkBase(options, 1) {}

llvm::Expected<ToffoliHeavy> ToffoliHeavy::create(ToffoliHeavyOptions options) {
  if (auto error = validateFields(options, "toffoli-heavy")) {
    return error;
  }
  return ToffoliHeavy(options);
}

double ToffoliHeavy::probability(const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  // Each independent triple multiplies P(0) - P(1) by 1 - 2/8.
  const auto bias = std::pow(0.75, static_cast<double>(options_.triples));
  return outcome == "0" ? (1. + bias) / 2. : (1. - bias) / 2.;
}

template class BenchmarkBase<ToffoliHeavy, ToffoliHeavyOptions>;

} // namespace mqt::bench
