/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Multiplexer.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp" // IWYU pragma: keep

#include "llvm/Support/Error.h"

#include <cassert>
#include <cmath>
#include <numbers>
#include <string_view>

namespace mqt::bench {

Multiplexer::Multiplexer(MultiplexerOptions options)
    : BenchmarkBase(options, options.qubits) {}

llvm::Expected<Multiplexer> Multiplexer::create(MultiplexerOptions options) {
  if (auto error = validateFields(options, "multiplexer")) {
    return error;
  }
  return Multiplexer(options);
}

double Multiplexer::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);

  // Compute target-zero amplitudes from 1-x to avoid cancellation.
  const auto target = outcome.back();
  double state = target == '0'
                     ? std::ldexp(1., 1 - static_cast<int>(options_.qubits))
                     : 0.;
  double weight = 0.5;
  for (const auto bit : outcome.substr(0, outcome.size() - 1)) {
    state += bit == target ? weight : 0.;
    weight *= 0.5;
  }
  const auto angle = std::numbers::pi * state;
  const auto amplitude = std::sin(angle / 2.);
  return std::ldexp(amplitude * amplitude,
                    1 - static_cast<int>(options_.qubits));
}

template class BenchmarkBase<Multiplexer, MultiplexerOptions>;

} // namespace mqt::bench
