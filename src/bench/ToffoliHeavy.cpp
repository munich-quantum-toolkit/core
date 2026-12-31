/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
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

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <cmath>
#include <string_view>

namespace mqt::bench {
namespace {

[[nodiscard]] bool matchesParity(std::string_view outcome) {
  bool odd = false;
  for (auto bits = outcome.substr(1); !bits.empty(); bits.remove_prefix(3)) {
    odd = odd != bits.starts_with("111");
  }
  return odd == (outcome.front() == '1');
}

} // namespace

ToffoliHeavy::ToffoliHeavy(ToffoliHeavyOptions options)
    : BenchmarkBase(options, (3 * options.triples) + 1) {}

llvm::Expected<ToffoliHeavy> ToffoliHeavy::create(ToffoliHeavyOptions options) {
  if (auto error = validateFields(options, "toffoli-heavy")) {
    return error;
  }
  return ToffoliHeavy(options);
}

double ToffoliHeavy::probability(const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  return matchesParity(outcome)
             ? std::exp2(-static_cast<double>(output_.width - 1))
             : 0.;
}

llvm::Expected<Evaluation> ToffoliHeavy::evaluate(const Counts& counts) const {
  // At large widths an individual outcome's ideal mass can underflow.
  return detail::evaluate(*this, counts,
                          [](std::string_view outcome, double mass) {
                            return mass > 0. || matchesParity(outcome);
                          });
}

template class BenchmarkBase<ToffoliHeavy, ToffoliHeavyOptions>;

} // namespace mqt::bench
