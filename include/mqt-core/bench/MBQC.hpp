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

/// A validated measurement-based quantum computation benchmark.
///
/// The circuit rotates \f$|+i\rangle\f$ on a five-qubit linear cluster.
/// It uses earlier outcomes to choose later measurement bases and checks
/// the corrected output against
/// \f$R_X(\pi/6)R_Z(\pi/3)R_X(\pi/4)|+i\rangle\f$.
/// The one-bit result is zero on success. Earlier outcomes stay internal.
class MQT_CORE_BENCH_EXPORT MBQC final {
public:
  MBQC();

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
