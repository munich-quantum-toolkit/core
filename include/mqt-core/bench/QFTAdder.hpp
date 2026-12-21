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

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Store the addend in a quantum register or compile it into constant phases.
enum class QFTAdderMethod : uint8_t {
  /// Store the addend in a quantum register.
  Register,
  /// Compile the addend into constant phases.
  Constant,
};
inline constexpr std::array QFT_ADDER_METHODS{
    Spelling{"register", QFTAdderMethod::Register},
    Spelling{"constant", QFTAdderMethod::Constant}};
/// Wrap the sum at the operand width or retain an extra carry bit.
enum class QFTAdderOverflow : uint8_t {
  /// Compute the sum modulo \f$2^n\f$.
  Wrap,
  /// Retain the carry in an extra sum qubit.
  Carry,
};
inline constexpr std::array QFT_ADDER_OVERFLOWS{
    Spelling{"wrap", QFTAdderOverflow::Wrap},
    Spelling{"carry", QFTAdderOverflow::Carry}};

/// Parameters for a QFT adder benchmark.
struct QFTAdderOptions {
  /// Maximum sum-register width, including an optional carry bit.
  static constexpr size_t MAX_QUBITS = 1'024;

  /// Big-endian addend; register inputs also allow '+' for a
  /// \f$|+\rangle\f$ qubit.
  std::string addend;
  /// Big-endian binary accumulator, with the same width as the addend.
  std::string accumulator;
  /// How the addend enters the circuit.
  QFTAdderMethod method = QFTAdderMethod::Register;
  /// Wrap or carry behavior for the sum.
  QFTAdderOverflow overflow = QFTAdderOverflow::Wrap;

  static constexpr std::tuple FIELDS{
      bitstring("addend", &QFTAdderOptions::addend, 1, MAX_QUBITS, "^[01+]+$"),
      bitstring("accumulator", &QFTAdderOptions::accumulator, 1, MAX_QUBITS),
      choice("method", &QFTAdderOptions::method, QFT_ADDER_METHODS),
      choice("overflow", &QFTAdderOptions::overflow, QFT_ADDER_OVERFLOWS),
  };
};

/// A validated QFT adder benchmark.
///
/// Register results concatenate the addend and sum; constant results contain
/// only the sum. Wrap mode computes \f$(a+b) \bmod 2^n\f$; carry mode extends
/// the sum by one bit. All strings are big-endian; leading zeros determine the
/// operand width.
class MQT_CORE_BENCH_EXPORT QFTAdder final {
public:
  [[nodiscard]] static llvm::Expected<QFTAdder> create(QFTAdderOptions options);

  [[nodiscard]] const QFTAdderOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Return the unique logical outcome, or no value for a superposed addend.
  [[nodiscard]] const std::optional<std::string>&
  expectedResult() const noexcept;
  /// Return the ideal probability of a logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit QFTAdder(QFTAdderOptions options);

  QFTAdderOptions options_;
  Output output_;
  std::optional<std::string> expectedResult_;
};

} // namespace mqt::bench
