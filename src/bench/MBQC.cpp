/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/MBQC.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <string>
#include <string_view>

namespace mqt::bench {

MBQC::MBQC(MBQCOptions options) : BenchmarkBase(options, 1) {}

llvm::Expected<MBQC> MBQC::create(MBQCOptions options) {
  if (auto error = validateFields(options, "MBQC")) {
    return error;
  }
  return MBQC(options);
}

double MBQC::probability(const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  return outcome == "0" ? 1. : 0.;
}

llvm::Expected<Evaluation> MBQC::evaluate(const Counts& counts) const {
  return detail::evaluateDeterministic(counts, std::string(output_.width, '0'));
}

} // namespace mqt::bench
