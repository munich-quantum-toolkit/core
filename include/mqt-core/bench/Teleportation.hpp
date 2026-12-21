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
#include "bench/mqt_core_bench_export.h"

#include "llvm/Support/Error.h"

#include <string_view>

namespace mqt::bench {

/// A validated quantum teleportation benchmark.
///
/// The circuit teleports the fixed \f$|+\rangle\f$ state and measures Bob's
/// qubit in the \f$X\f$ basis.
/// The one-bit result is zero on success; Alice's measurements stay internal.
class MQT_CORE_BENCH_EXPORT Teleportation final {
public:
  Teleportation();

  [[nodiscard]] const Output& output() const noexcept { return output_; }
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  Output output_;
};

} // namespace mqt::bench
