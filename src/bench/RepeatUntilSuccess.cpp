/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/RepeatUntilSuccess.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp" // IWYU pragma: keep

#include "llvm/Support/Error.h"

#include <cassert>
#include <numbers>
#include <string_view>

namespace mqt::bench {

RepeatUntilSuccess::RepeatUntilSuccess(RepeatUntilSuccessOptions options)
    : BenchmarkBase(options, 1) {}

llvm::Expected<RepeatUntilSuccess>
RepeatUntilSuccess::create(RepeatUntilSuccessOptions options) {
  if (auto error = validateFields(options, "repeat-until-success")) {
    return error;
  }
  return RepeatUntilSuccess(options);
}

double RepeatUntilSuccess::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  constexpr auto bias = std::numbers::sqrt2 / 3.;
  return outcome == "0" ? 0.5 + bias : 0.5 - bias;
}

template class BenchmarkBase<RepeatUntilSuccess, RepeatUntilSuccessOptions>;

} // namespace mqt::bench
