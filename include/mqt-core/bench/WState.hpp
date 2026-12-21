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
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Parameters for W-state preparation.
struct WStateOptions {
  /// Positive number of qubits; circuit dimensions must fit signed 64-bit
  /// indices.
  size_t qubits;

  static constexpr std::tuple FIELDS{
      integer("qubits", &WStateOptions::qubits, 1,
              std::numeric_limits<int64_t>::max()),
  };
};

/// A validated W-state benchmark.
class MQT_CORE_BENCH_EXPORT WState final {
public:
  [[nodiscard]] static llvm::Expected<WState> create(WStateOptions options);
  [[nodiscard]] const WStateOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit WState(WStateOptions options);

  WStateOptions options_;
  Output output_;
};

} // namespace mqt::bench
