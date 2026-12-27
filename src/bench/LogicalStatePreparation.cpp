/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/LogicalStatePreparation.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <string>
#include <string_view>
#include <system_error>

namespace mqt::bench {

LogicalStatePreparation::LogicalStatePreparation(
    LogicalStatePreparationOptions options)
    : BenchmarkBase(options, options.verificationRounds ? 2 : 1) {}

llvm::Expected<LogicalStatePreparation>
LogicalStatePreparation::create(LogicalStatePreparationOptions options) {
  if (auto error = validateFields(options, "logical-state-preparation")) {
    return error;
  }
  if (options.verificationRounds &&
      (options.distance < 3 ||
       *options.verificationRounds < (options.distance - 1) / 2)) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "verified preparation requires distance >= 3 and at least "
        "floor((distance - 1) / 2) verification rounds");
  }
  return LogicalStatePreparation(options);
}

double
LogicalStatePreparation::probability(const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  return outcome.find('1') == std::string_view::npos ? 1. : 0.;
}

llvm::Expected<Evaluation>
LogicalStatePreparation::evaluate(const Counts& counts) const {
  return detail::evaluateDeterministic(counts, std::string(output_.width, '0'));
}

} // namespace mqt::bench
