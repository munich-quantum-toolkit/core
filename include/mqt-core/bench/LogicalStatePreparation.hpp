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

#include "llvm/Support/Error.h"

#include <cstddef>
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Parameters for one logical state preparation benchmark instance.
struct LogicalStatePreparationOptions {
  /// Maximum supported code distance.
  ///
  /// At distance \f$d\f$, the number of data qubits \f$d^2 + (d-1)^2\f$ must
  /// fit a signed 64-bit dimension.
  static constexpr size_t MAX_DISTANCE = size_t{1} << 31U;

  /// Distance of the planar surface code.
  ///
  /// Must be at least two. The data register must fit a signed 64-bit
  /// circuit dimension.
  size_t distance = 3;

  static constexpr std::tuple FIELDS{
      integer("distance", &LogicalStatePreparationOptions::distance, 2,
              MAX_DISTANCE, Presence::Optional),
  };
};

/// A validated logical state preparation benchmark.
///
/// The circuit prepares logical zero in a planar surface code using ideal
/// site measurements and conditional Z corrections. It decodes the state
/// and checks all data qubits. The one-bit result is zero on success.
class LogicalStatePreparation final
    : public BenchmarkBase<LogicalStatePreparation,
                           LogicalStatePreparationOptions> {
public:
  [[nodiscard]] static llvm::Expected<LogicalStatePreparation>
  create(LogicalStatePreparationOptions options = {});

  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit LogicalStatePreparation(LogicalStatePreparationOptions options);
};

} // namespace mqt::bench
