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

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"
#include "bench/mqt_core_bench_export.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Parameters for one quantum multiplexer benchmark instance.
struct MultiplexerOptions {
  static constexpr size_t MAX_QUBITS = 1'024;

  /// Total number of control and target qubits.
  size_t qubits;

  static constexpr std::tuple FIELDS{
      integer("qubits", &MultiplexerOptions::qubits, 2, MAX_QUBITS),
  };
};

/// A validated quantum multiplexer benchmark.
class MQT_CORE_BENCH_EXPORT Multiplexer final
    : public BenchmarkBase<Multiplexer, MultiplexerOptions> {
public:
  [[nodiscard]] static llvm::Expected<Multiplexer>
  create(MultiplexerOptions options);

  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;

private:
  explicit Multiplexer(MultiplexerOptions options);
};

} // namespace mqt::bench
