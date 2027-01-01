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

#include "llvm/ADT/APInt.h"
#include "llvm/Support/Error.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Circuit method used for the QFT.
enum class QFTMethod : uint8_t {
  /// Transform one qubit for each input bit before measurement.
  Standard,
  /// Measure and reset one reused qubit, with feed-forward from prior results.
  Semiclassical,
};
inline constexpr std::array QFT_METHODS{
    Spelling{"standard", QFTMethod::Standard},
    Spelling{"semiclassical", QFTMethod::Semiclassical}};

/// Parameters for one QFT benchmark instance.
struct QFTOptions {
  static constexpr size_t MAX_QUBITS = 1'000'000;

  /// Big-endian frequency bin. Its length determines the transform width.
  std::string frequency;
  /// Full-register or semiclassical circuit method.
  QFTMethod method = QFTMethod::Standard;

  static constexpr std::tuple FIELDS{
      bitstring("frequency", &QFTOptions::frequency, 2, MAX_QUBITS),
      choice("method", &QFTOptions::method, QFT_METHODS),
  };
};

/// A validated QFT benchmark.
///
/// Both methods sample the spectrum of a complex tone padded with an equal
/// number of zeros. The standard method uses a full register. The semiclassical
/// method replaces controlled gates before measurement with classical feedback.
/// For this input, the circuit also reuses one qubit, measuring and resetting
/// it between rounds. Both methods return the same number of bits.
class QFT final : public BenchmarkBase<QFT, QFTOptions> {
public:
  [[nodiscard]] static llvm::Expected<QFT> create(QFTOptions options);

  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of `output().width` bits.
  [[nodiscard]] double probability(std::string_view outcome) const;

private:
  explicit QFT(QFTOptions options);

  llvm::APInt frequency_;
};

} // namespace mqt::bench
