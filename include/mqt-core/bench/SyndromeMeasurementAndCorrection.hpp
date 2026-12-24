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

/// Parameters for one syndrome measurement and correction benchmark instance.
struct SyndromeMeasurementAndCorrectionOptions {
  /// Number of data qubits in the repetition code.
  ///
  /// Must be odd and at least three. The total qubit count (three times the
  /// number of data qubits) must fit an unsigned 64-bit integer.
  size_t dataQubits = 3;

  static constexpr std::tuple FIELDS{
      integer("data_qubits",
              &SyndromeMeasurementAndCorrectionOptions::dataQubits, 3,
              std::numeric_limits<uint64_t>::max() / 3, Presence::Optional),
  };
};

/// A validated syndrome measurement and correction benchmark.
///
/// The circuit encodes half of a Bell pair in a bit-flip repetition code.
/// It injects up to \f$(n-1)/2\f$ bit flips on \f$n\f$ data qubits and corrects
/// them using ideal measurements of adjacent \f$ZZ\f$ checks.
/// The one-bit result is zero if decoding restores the Bell pair and all
/// remaining data qubits return to zero.
class MQT_CORE_BENCH_EXPORT SyndromeMeasurementAndCorrection final
    : public BenchmarkBase<SyndromeMeasurementAndCorrection,
                           SyndromeMeasurementAndCorrectionOptions> {
public:
  [[nodiscard]] static llvm::Expected<SyndromeMeasurementAndCorrection>
  create(SyndromeMeasurementAndCorrectionOptions options = {});

  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit SyndromeMeasurementAndCorrection(
      SyndromeMeasurementAndCorrectionOptions options);
};

} // namespace mqt::bench
