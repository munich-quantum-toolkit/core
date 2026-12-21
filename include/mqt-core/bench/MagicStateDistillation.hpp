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

/// Parameters for concatenated 15-to-1 magic-state distillation.
struct MagicStateDistillationOptions {
  /// Positive number of concatenated levels.
  ///
  /// The qubit count (five per level) must fit signed 64-bit circuit
  /// dimensions.
  size_t levels = 1;

  static constexpr std::tuple FIELDS{
      integer("levels", &MagicStateDistillationOptions::levels, 1,
              std::numeric_limits<int64_t>::max() / 5, Presence::Optional),
  };
};

/// A concatenated 15-to-1 magic-state distillation benchmark.
///
/// Each block uses Litinski's five-qubit circuit. Higher levels consume the
/// preceding level's retained quantum states. Bit 1 flags any rejected block;
/// bit 0 checks the root output against T†|+⟩.
/// Each shot executes 15^levels leaf rotations with five qubits per level.
class MQT_CORE_BENCH_EXPORT MagicStateDistillation final {
public:
  [[nodiscard]] static llvm::Expected<MagicStateDistillation>
  create(MagicStateDistillationOptions options = {});
  [[nodiscard]] const MagicStateDistillationOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit MagicStateDistillation(MagicStateDistillationOptions options);

  MagicStateDistillationOptions options_;
  Output output_;
};

} // namespace mqt::bench
