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

#include "llvm/ADT/APInt.h"
#include "llvm/Support/Error.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace mqt::bench {

/// An exact phase φ in turns, reduced modulo one turn.
class MQT_CORE_BENCH_EXPORT Phase final {
public:
  /// Construct \f$\phi=\mathrm{numerator}/\mathrm{denominator}\f$ turns.
  [[nodiscard]] static llvm::Expected<Phase> create(uint64_t numerator,
                                                    uint64_t denominator);

  /// Return the reduced numerator of φ.
  [[nodiscard]] uint64_t numerator() const noexcept;
  /// Return the reduced denominator of φ.
  [[nodiscard]] uint64_t denominator() const noexcept;

  friend bool operator==(const Phase&, const Phase&) = default;

private:
  Phase(uint64_t numerator, uint64_t denominator);

  uint64_t numerator_;
  uint64_t denominator_;
};

/// Circuit method used for QPE.
enum class QPEMethod : uint8_t {
  /// Estimate all phase bits with one query qubit per bit.
  Standard,
  /// Reuse one query qubit with feedback for the semiclassical inverse QFT.
  Iterative,
};
inline constexpr std::array QPE_METHODS{
    Spelling{"standard", QPEMethod::Standard},
    Spelling{"iterative", QPEMethod::Iterative}};

/// Parameters for one QPE benchmark instance.
struct QPEOptions {
  static constexpr size_t MAX_PRECISION = 1'000'000;

  /// Number of measured phase bits.
  ///
  /// Must be in `[1, MAX_PRECISION]`.
  size_t precision;
  /// Eigenphase in turns.
  Phase phase;
  /// Full-register or iterative circuit method.
  QPEMethod method = QPEMethod::Standard;
};

/// A validated QPE benchmark.
class MQT_CORE_BENCH_EXPORT QPE final {
public:
  [[nodiscard]] static llvm::Expected<QPE> create(QPEOptions options);

  [[nodiscard]] const QPEOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit QPE(QPEOptions options);

  QPEOptions options_;
  Output output_;
  llvm::APInt lowerOutcome_;
  uint64_t scaledRemainder_ = 0;
};

} // namespace mqt::bench
