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
#include <cstdint>
#include <limits>
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Parameters for one measurement-based quantum computation benchmark instance.
struct MBQCOptions {
  /// Number of qubits in the linear cluster.
  ///
  /// Must be at least five and fit a signed 64-bit circuit dimension.
  size_t qubits = 5;

  static constexpr std::tuple FIELDS{
      integer("qubits", &MBQCOptions::qubits, 5,
              std::numeric_limits<int64_t>::max(), Presence::Optional),
  };
};

/// A validated measurement-based quantum computation benchmark.
///
/// The first four measurements implement
/// \f$R_X(\pi/6)R_Z(\pi/3)R_X(\pi/4)\f$ on \f$|+i\rangle\f$.
/// Each additional cluster qubit adds one \f$H R_Z(\pi/4)\f$ step.
/// The circuit corrects the final qubit and checks it against the target state.
/// The one-bit result is zero on success. Earlier outcomes stay internal.
class MQT_CORE_BENCH_EXPORT MBQC final
    : public BenchmarkBase<MBQC, MBQCOptions> {
public:
  [[nodiscard]] static llvm::Expected<MBQC> create(MBQCOptions options = {});

  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit MBQC(MBQCOptions options);
};

} // namespace mqt::bench
