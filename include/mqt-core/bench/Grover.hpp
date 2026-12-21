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
#include "bench/Fields.hpp"
#include "bench/mqt_core_bench_export.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Parameters for one single-solution Grover benchmark instance.
struct GroverOptions {
  static constexpr size_t MAX_QUBITS = 62;

  /// Big-endian marked outcome.
  ///
  /// Its width is the number of search qubits.
  std::string markedBitstring;
  /// Iteration count, or no value to select the optimal count.
  std::optional<size_t> iterations = std::nullopt;

  static constexpr std::tuple FIELDS{
      bitstring("marked_bitstring", &GroverOptions::markedBitstring, 2,
                MAX_QUBITS),
      integer("iterations", &GroverOptions::iterations, 0,
              std::numeric_limits<int32_t>::max(), Presence::Optional),
  };
};

/// A validated single-solution Grover benchmark.
class MQT_CORE_BENCH_EXPORT Grover final {
public:
  [[nodiscard]] static llvm::Expected<Grover> create(GroverOptions options);

  [[nodiscard]] const GroverOptions& options() const noexcept;
  /// Return the number of search qubits.
  [[nodiscard]] size_t qubits() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit Grover(GroverOptions options);

  GroverOptions options_;
  Output output_;
  double markedProbability_ = 0.;
  double otherProbability_ = 0.;
};

} // namespace mqt::bench
