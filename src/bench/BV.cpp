/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/BV.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <string_view>
#include <utility>

namespace mqt::bench {

BV::BV(BVOptions options) : BenchmarkBase(std::move(options)) {
  output_.width = options_.hiddenBitstring.size();
}

llvm::Expected<BV> BV::create(BVOptions options) {
  if (auto error = validateFields(options, "Bernstein--Vazirani")) {
    return error;
  }
  if (auto error =
          validateOutcome(options.hiddenBitstring,
                          options.hiddenBitstring.size(), "hidden_bitstring")) {
    return error;
  }
  return BV(std::move(options));
}

double BV::probability(const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  return outcome == options_.hiddenBitstring ? 1. : 0.;
}

llvm::Expected<Evaluation> BV::evaluate(const Counts& counts) const {
  return detail::evaluateDeterministic(counts, options_.hiddenBitstring);
}

} // namespace mqt::bench
