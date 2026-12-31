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
#include <cstdint>
#include <limits>
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Parameters for one Toffoli-heavy benchmark instance.
struct ToffoliHeavyOptions {
  /// Number \f$n\f$ of disjoint triples of data qubits.
  ///
  /// Must be positive. The \f$3n\f$ data qubits must fit a signed 64-bit
  /// circuit dimension.
  size_t triples = 2;

  static constexpr std::tuple FIELDS{
      integer("triples", &ToffoliHeavyOptions::triples, 1,
              std::numeric_limits<int64_t>::max() / 3, Presence::Optional),
  };
};

/// A validated Toffoli-heavy benchmark.
///
/// The circuit computes the three-party generalized inner product on a
/// uniform superposition. The leading result bit gives the parity of the
/// number of 111 triples in the remaining data bits.
class ToffoliHeavy final
    : public BenchmarkBase<ToffoliHeavy, ToffoliHeavyOptions> {
public:
  [[nodiscard]] static llvm::Expected<ToffoliHeavy>
  create(ToffoliHeavyOptions options = {});

  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of `output().width` bits.
  [[nodiscard]] double probability(std::string_view outcome) const;

  /// Count a shot as successful when the parity agrees with its data.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit ToffoliHeavy(ToffoliHeavyOptions options);
};

} // namespace mqt::bench
