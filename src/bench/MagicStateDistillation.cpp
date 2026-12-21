/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/MagicStateDistillation.hpp"

#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <string_view>

namespace mqt::bench {

MagicStateDistillation::MagicStateDistillation(
    MagicStateDistillationOptions options)
    : options_(options), output_{.name = "result", .width = 2} {}

llvm::Expected<MagicStateDistillation>
MagicStateDistillation::create(MagicStateDistillationOptions options) {
  if (auto error = validateFields(options, "magic-state-distillation")) {
    return error;
  }
  return MagicStateDistillation(options);
}

const MagicStateDistillationOptions&
MagicStateDistillation::options() const noexcept {
  return options_;
}

const Output& MagicStateDistillation::output() const noexcept {
  return output_;
}

double
MagicStateDistillation::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  return outcome == "00" ? 1. : 0.;
}

llvm::Expected<Evaluation>
MagicStateDistillation::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts, "00");
}

} // namespace mqt::bench
