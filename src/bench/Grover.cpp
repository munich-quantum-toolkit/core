/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Grover.hpp"

#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string_view>
#include <utility>

namespace mqt::bench {
namespace {

// Extended precision keeps the analytic reference stable near Grover peaks.
// NOLINTBEGIN(google-runtime-float)
[[nodiscard]] long double successProbability(const size_t iterations,
                                             const long double theta) {
  const auto angle =
      ((2.L * static_cast<long double>(iterations)) + 1.L) * theta;
  const auto amplitude = std::sin(angle);
  return amplitude * amplitude;
}

[[nodiscard]] size_t resolveIterations(const size_t qubits) {
  const auto states = std::ldexp(1.L, static_cast<int>(qubits));
  const auto theta = std::asin(1.L / std::sqrt(states));
  const auto target = (std::numbers::pi_v<long double> / (4.L * theta)) - 0.5L;
  return static_cast<size_t>(std::floor(target + 0.5L));
}
// NOLINTEND(google-runtime-float)

} // namespace

Grover::Grover(GroverOptions options)
    : options_(std::move(options)),
      output_{.name = "result", .width = options_.markedBitstring.size()} {}

llvm::Expected<Grover> Grover::create(GroverOptions options) {
  const auto width = options.markedBitstring.size();
  if (auto error = validateFields(options, "Grover")) {
    return error;
  }
  if (auto error = detail::validateOutcome(options.markedBitstring, width)) {
    return error;
  }

  // The resolved count stays below 2^31 for at most 62 qubits.
  if (!options.iterations) {
    options.iterations = resolveIterations(width);
  }

  Grover benchmark(std::move(options));
  // NOLINTBEGIN(google-runtime-float)
  const auto states = std::ldexp(1.L, static_cast<int>(width));
  const auto theta = std::asin(1.L / std::sqrt(states));
  const auto marked = std::clamp(
      successProbability(*benchmark.options_.iterations, theta), 0.L, 1.L);
  benchmark.markedProbability_ = static_cast<double>(marked);
  benchmark.otherProbability_ =
      static_cast<double>((1.L - marked) / (states - 1.L));
  // NOLINTEND(google-runtime-float)
  return benchmark;
}

const GroverOptions& Grover::options() const noexcept { return options_; }

size_t Grover::qubits() const noexcept { return output_.width; }

const Output& Grover::output() const noexcept { return output_; }

double Grover::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  return outcome == options_.markedBitstring ? markedProbability_
                                             : otherProbability_;
}

llvm::Expected<Evaluation> Grover::evaluate(const Counts& counts) const {
  return detail::evaluate(*this, counts, options_.markedBitstring);
}

} // namespace mqt::bench
