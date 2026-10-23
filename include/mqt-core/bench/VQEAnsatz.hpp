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
#include "bench/Fields.hpp"
#include "bench/mqt_core_bench_export.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>

namespace mqt::bench {

/// Parameters for a VQE ansatz benchmark.
struct VQEAnsatzOptions {
  /// Largest angle array that fits a circuit input dimension.
  static constexpr size_t MAX_PARAMETERS =
      static_cast<size_t>(std::numeric_limits<int64_t>::max());

  /// Number of qubits.
  size_t qubits;
  /// Number of rotation-entanglement layers.
  size_t depth = 1;

  static constexpr std::tuple FIELDS{
      integer("qubits", &VQEAnsatzOptions::qubits, 1, MAX_PARAMETERS / 2),
      integer("depth", &VQEAnsatzOptions::depth, 1, MAX_PARAMETERS - 1,
              Presence::Optional),
  };
};

/// A validated VQE ansatz benchmark.
class MQT_CORE_BENCH_EXPORT VQEAnsatz final
    : public BenchmarkBase<VQEAnsatz, VQEAnsatzOptions> {
public:
  [[nodiscard]] static llvm::Expected<VQEAnsatz>
  create(VQEAnsatzOptions options);

  /// Number of angles in `thetas`, including the final rotation layer.
  [[nodiscard]] size_t numParameters() const noexcept;

private:
  explicit VQEAnsatz(VQEAnsatzOptions options);
};

} // namespace mqt::bench
