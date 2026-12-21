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

#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <string_view>
#include <utility>

namespace mqt::bench {

BV::BV(BVOptions options)
    : options_(std::move(options)),
      output_{.name = "result", .width = options_.hiddenBitstring.size()} {}

llvm::Expected<BV> BV::create(BVOptions options) {
  if (auto error = validateFields(options, "Bernstein--Vazirani")) {
    return error;
  }
  if (auto error = detail::validateOutcome(options.hiddenBitstring,
                                           options.hiddenBitstring.size())) {
    return error;
  }
  return BV(std::move(options));
}

const BVOptions& BV::options() const noexcept { return options_; }

const Output& BV::output() const noexcept { return output_; }

double BV::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  return outcome == options_.hiddenBitstring ? 1. : 0.;
}

llvm::Expected<Evaluation> BV::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts, options_.hiddenBitstring);
}

} // namespace mqt::bench
