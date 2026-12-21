/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Simon.hpp"

#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace mqt::bench {

Simon::Simon(SimonOptions options)
    : options_(std::move(options)),
      output_{.name = "result", .width = options_.hiddenBitstring.size()} {}

llvm::Expected<Simon> Simon::create(SimonOptions options) {
  if (auto error = validateFields(options, "Simon")) {
    return error;
  }
  if (auto error = detail::validateOutcome(options.hiddenBitstring,
                                           options.hiddenBitstring.size())) {
    return error;
  }
  if (options.hiddenBitstring.find('1') == std::string::npos) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "Simon's hidden bitstring must be nonzero");
  }
  return Simon(std::move(options));
}

const SimonOptions& Simon::options() const noexcept { return options_; }

const Output& Simon::output() const noexcept { return output_; }

double Simon::probability(std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  bool odd = false;
  for (size_t i = 0; i < outcome.size(); ++i) {
    if (outcome[i] == '1' && options_.hiddenBitstring[i] == '1') {
      odd = !odd;
    }
  }
  return odd ? 0. : std::ldexp(1., 1 - static_cast<int>(outcome.size()));
}

llvm::Expected<Evaluation> Simon::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts);
}

} // namespace mqt::bench
