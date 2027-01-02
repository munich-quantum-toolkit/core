/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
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

/// Parameters for one block-encoding benchmark instance.
struct BlockEncodingOptions {
  /// Number of data qubits, excluding the ancilla.
  ///
  /// Must be positive and fit a signed 64-bit circuit dimension.
  size_t dataQubits = 1;

  static constexpr std::tuple FIELDS{
      integer("data_qubits", &BlockEncodingOptions::dataQubits, 1,
              std::numeric_limits<int64_t>::max(), Presence::Optional),
  };
};

/// A validated block-encoding benchmark.
///
/// The circuit encodes \f$(3I + X^{\otimes n}) / 4\f$ with one ancilla.
/// The first bit is the ancilla outcome. Zero indicates success.
/// On outcome one, the circuit applies \f$Z\f$ to the first data qubit.
/// The second bit gives the \f$X\f$-basis parity of the data qubits.
class BlockEncoding final
    : public BenchmarkBase<BlockEncoding, BlockEncodingOptions> {
public:
  [[nodiscard]] static llvm::Expected<BlockEncoding>
  create(BlockEncodingOptions options = {});

  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of `output().width` bits.
  [[nodiscard]] double probability(std::string_view outcome) const;

private:
  explicit BlockEncoding(BlockEncodingOptions options);
};

} // namespace mqt::bench
