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

#include "llvm/Support/Error.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace mqt::bench {

/// Parameters for one weak-measurement Grover benchmark instance.
struct GroverWeakMeasurementOptions {
  /// Largest width whose default strength is a normal double.
  static constexpr size_t MAX_QUBITS = 2'044;

  /// Big-endian marked outcome with 2 through 2044 search qubits.
  std::string markedBitstring;
  /// Finite strength in (0, 2^(-n/2)], or no value to use the upper bound.
  std::optional<double> measurementStrength = std::nullopt;
};

/// A validated weak-measurement Grover benchmark.
class GroverWeakMeasurement final
    : public BenchmarkBase<GroverWeakMeasurement,
                           GroverWeakMeasurementOptions> {
public:
  [[nodiscard]] static llvm::Expected<GroverWeakMeasurement>
  create(GroverWeakMeasurementOptions options);

  /// Return the number of search qubits.
  [[nodiscard]] size_t qubits() const noexcept;
  /// Maximum number of probes before reporting a miss.
  [[nodiscard]] size_t maxProbes() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of `output().width` bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit GroverWeakMeasurement(GroverWeakMeasurementOptions options);

  double detected_ = 0.;
  double missedMark_ = 0.;
  double missedOther_ = 0.;
};

} // namespace mqt::bench
