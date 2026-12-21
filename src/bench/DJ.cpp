/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/DJ.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <string_view>
#include <utility>

namespace mqt::bench {

DJ::DJ(DJOptions options) : BenchmarkBase(std::move(options)) {
  output_.width = options_.mask.size();
}

llvm::Expected<DJ> DJ::create(DJOptions options) {
  if (auto error = validateFields(options, "Deutsch-Jozsa")) {
    return error;
  }
  if (auto error = detail::validateOutcome(options.mask, options.mask.size())) {
    return error;
  }
  return DJ(std::move(options));
}

double DJ::probability(std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  return outcome == options_.mask ? 1. : 0.;
}

llvm::Expected<Evaluation> DJ::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts, options_.mask);
}

} // namespace mqt::bench
