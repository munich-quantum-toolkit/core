/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "bench/Evaluation.hpp"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <string_view>
#include <utility>

namespace mqt::bench {

/// Whether the benchmark exposes configurable parameters.
template <class Benchmark>
concept HasOptions =
    requires(const Benchmark& benchmark) { benchmark.options(); };

/// Whether the benchmark supplies an ideal outcome distribution.
template <class Benchmark>
concept HasProbability =
    requires(const Benchmark& benchmark, std::string_view outcome) {
      benchmark.probability(outcome);
    };

/// Validated options and the logical output register of a benchmark.
///
/// The output register is named `result`. When `Derived` provides
/// `probability()`, the default `evaluate()` compares counts with it.
/// Benchmarks with a success outcome or another reference hide `evaluate()`.
template <class Derived, class Options> class BenchmarkBase {
public:
  [[nodiscard]] const Options& options() const noexcept { return options_; }
  [[nodiscard]] const Output& output() const noexcept { return output_; }
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const
    requires HasProbability<Derived>;

protected:
  explicit BenchmarkBase(Options options, const size_t width = 0)
      : options_(std::move(options)),
        output_{.name = "result", .width = width} {}

  Options options_;
  Output output_;
};

} // namespace mqt::bench
