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

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp" // IWYU pragma: keep

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cassert>
#include <string_view>

namespace mqt::bench {

WState::WState(WStateOptions options)
    : BenchmarkBase(options, options.qubits) {}

llvm::Expected<WState> WState::create(WStateOptions options) {
  if (auto error = validateFields(options, "W-state")) {
    return error;
  }
  return WState(options);
}
double WState::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  return std::ranges::count(outcome, '1') == 1
             ? 1. / static_cast<double>(options_.qubits)
             : 0.;
}

template class BenchmarkBase<WState, WStateOptions>;

} // namespace mqt::bench
