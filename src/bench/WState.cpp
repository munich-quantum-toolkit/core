/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/WState.hpp"

#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cassert>
#include <string_view>

namespace mqt::bench {

WState::WState(const WStateOptions options)
    : options_(options), output_{.name = "result", .width = options.qubits} {}

llvm::Expected<WState> WState::create(WStateOptions options) {
  if (auto error = validateFields(options, "W-state")) {
    return error;
  }
  return WState(options);
}
const WStateOptions& WState::options() const noexcept { return options_; }
const Output& WState::output() const noexcept { return output_; }
double WState::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  return std::ranges::count(outcome, '1') == 1
             ? 1. / static_cast<double>(options_.qubits)
             : 0.;
}
llvm::Expected<Evaluation> WState::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts);
}

} // namespace mqt::bench
