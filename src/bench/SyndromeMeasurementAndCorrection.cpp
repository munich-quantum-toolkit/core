/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/SyndromeMeasurementAndCorrection.hpp"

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

SyndromeMeasurementAndCorrection::SyndromeMeasurementAndCorrection(
    SyndromeMeasurementAndCorrectionOptions options)
    : BenchmarkBase(options, 1) {}

llvm::Expected<SyndromeMeasurementAndCorrection>
SyndromeMeasurementAndCorrection::create(
    SyndromeMeasurementAndCorrectionOptions options) {
  if (auto error =
          validateFields(options, "syndrome-measurement-and-correction")) {
    return error;
  }
  if (options.dataQubits % 2 == 0) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "syndrome-measurement-and-correction data qubits must be odd");
  }
  return SyndromeMeasurementAndCorrection(options);
}

double SyndromeMeasurementAndCorrection::probability(
    const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  return outcome == "0" ? 1. : 0.;
}

llvm::Expected<Evaluation>
SyndromeMeasurementAndCorrection::evaluate(const Counts& counts) const {
  return detail::evaluateDeterministic(counts, std::string(output_.width, '0'));
}

} // namespace mqt::bench
