/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Teleportation.hpp"

#include "bench/Evaluation.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <string>
#include <string_view>

namespace mqt::bench {

Teleportation::Teleportation() : output_{.name = "result", .width = 1} {}

double Teleportation::probability(const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  return outcome == "0" ? 1. : 0.;
}

llvm::Expected<Evaluation> Teleportation::evaluate(const Counts& counts) const {
  return detail::evaluateDeterministic(counts, std::string(output_.width, '0'));
}

} // namespace mqt::bench
