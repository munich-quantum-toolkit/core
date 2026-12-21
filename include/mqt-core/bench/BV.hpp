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
#include <string>
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Circuit method used for Bernstein--Vazirani.
enum class BVMethod : uint8_t {
  /// Allocate one query qubit for each hidden bit.
  Static,
  /// Measure, reset, and reuse one query qubit for every hidden bit.
  Dynamic,
};
inline constexpr std::array BV_METHODS{Spelling{"static", BVMethod::Static},
                                       Spelling{"dynamic", BVMethod::Dynamic}};

/// Parameters for one Bernstein--Vazirani benchmark instance.
struct BVOptions {
  static constexpr size_t MAX_BITS = 1'000'000;

  /// Big-endian hidden bitstring.
  std::string hiddenBitstring;
  /// Qubit-allocation and measurement method.
  BVMethod method = BVMethod::Static;

  static constexpr std::tuple FIELDS{
      bitstring("hidden_bitstring", &BVOptions::hiddenBitstring, 1, MAX_BITS),
      choice("method", &BVOptions::method, BV_METHODS),
  };
};

/// A validated Bernstein--Vazirani benchmark.
class MQT_CORE_BENCH_EXPORT BV final {
public:
  [[nodiscard]] static llvm::Expected<BV> create(BVOptions options);

  [[nodiscard]] const BVOptions& options() const noexcept;
  [[nodiscard]] const Output& output() const noexcept;
  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of output().width bits.
  [[nodiscard]] double probability(std::string_view outcome) const;
  /// Compare sampled logical outcomes with the ideal distribution.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit BV(BVOptions options);

  BVOptions options_;
  Output output_;
};

} // namespace mqt::bench
