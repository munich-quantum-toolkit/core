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
#include "bench/VQEAnsatz.hpp"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Parameters for a VQE benchmark on an open Ising chain.
struct VQEOptions {
  /// Number of qubits.
  size_t qubits;
  /// Number of rotation-entanglement layers.
  size_t depth = VQEAnsatzOptions{}.depth;
  /// Number of passes over all rotation angles.
  size_t sweeps = 1;
  /// Shots per measurement basis and parameter shift.
  size_t trainingShots = 1;

  static constexpr std::tuple FIELDS{
      integer("qubits", &VQEOptions::qubits, 1,
              VQEAnsatzOptions::MAX_PARAMETERS / 2),
      integer("depth", &VQEOptions::depth, 1,
              VQEAnsatzOptions::MAX_PARAMETERS - 1, Presence::Optional),
      integer("sweeps", &VQEOptions::sweeps, 1,
              std::numeric_limits<int64_t>::max(), Presence::Optional),
      integer("training_shots", &VQEOptions::trainingShots, 1,
              std::numeric_limits<int64_t>::max(), Presence::Optional),
  };
};

/// Energy estimate from independent VQE runs.
struct VQEEvaluation {
  /// Total number of evaluated shots.
  size_t shots = 0;
  /// Shot-weighted mean final energy.
  double meanEnergy = 0.;
};

/// A validated VQE benchmark on an open Ising chain.
class VQE final : public BenchmarkBase<VQE, VQEOptions> {
public:
  /// Create a VQE benchmark with positive parameters.
  ///
  /// The angle count, sweep count, and maximum training total
  /// `(2 * qubits - 1) * trainingShots` must fit signed 64-bit integers.
  [[nodiscard]] static llvm::Expected<VQE> create(VQEOptions options);

  /// The trial circuit used for each preparation.
  [[nodiscard]] const VQEAnsatz& ansatz() const noexcept { return ansatz_; }

  /// Return the energy score of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of `output().width` bits. The Z bits precede
  /// the X bits, with qubit zero rightmost in each half.
  [[nodiscard]] int64_t energy(std::string_view outcome) const;
  /// Estimate the mean final energy across independent runs.
  ///
  /// Each key must be a valid outcome. The total shot count must be positive
  /// and fit in `size_t`.
  [[nodiscard]] llvm::Expected<VQEEvaluation>
  evaluate(const Counts& counts) const;

private:
  VQE(VQEOptions options, VQEAnsatz ansatz);

  VQEAnsatz ansatz_;
};

} // namespace mqt::bench
