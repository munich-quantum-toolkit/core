/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/RippleCarryAdder.hpp"

#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "AdderUtils.hpp"
#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace mqt::bench {

RippleCarryAdder::RippleCarryAdder(RippleCarryAdderOptions options)
    : options_(std::move(options)),
      expectedResult_(detail::sumBits(
          options_.addend, options_.accumulator,
          options_.kind != RippleCarryAdderKind::Fixed, options_.carryIn)),
      output_{.name = "result", .width = expectedResult_.size()} {}

llvm::Expected<RippleCarryAdder>
RippleCarryAdder::create(RippleCarryAdderOptions options) {
  if (auto error = validateFields(options, "ripple-carry adder")) {
    return error;
  }
  if (options.carryIn && options.kind != RippleCarryAdderKind::Full) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "carry_in requires full addition");
  }
  if (options.accumulator.size() != options.addend.size()) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "addend and accumulator must have equal width");
  }
  if (options.addend.find_first_not_of("01") != std::string::npos ||
      options.accumulator.find_first_not_of("01") != std::string::npos) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "addend and accumulator must be binary strings");
  }
  return RippleCarryAdder(std::move(options));
}

const RippleCarryAdderOptions& RippleCarryAdder::options() const noexcept {
  return options_;
}

const Output& RippleCarryAdder::output() const noexcept { return output_; }

const std::string& RippleCarryAdder::expectedResult() const noexcept {
  return expectedResult_;
}

double RippleCarryAdder::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  return outcome == expectedResult_ ? 1. : 0.;
}

llvm::Expected<Evaluation>
RippleCarryAdder::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts, expectedResult_);
}

} // namespace mqt::bench
