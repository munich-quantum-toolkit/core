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

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string_view>
#include <tuple>

namespace mqt::bench {

/// Parameters for one X-ray absorption spectroscopy benchmark instance.
struct XASOptions {
  /// Number \f$n\f$ of sites on the ring.
  ///
  /// Must be at least three. The \f$2(n+1)\f$ program qubits must fit a
  /// signed 64-bit circuit dimension.
  size_t sites = 4;
  /// Unsigned 32-bit index \f$j\f$ of the evolution time \f$t=j\pi/6\f$.
  size_t timeIndex = 1;

  static constexpr std::tuple FIELDS{
      integer("sites", &XASOptions::sites, 3,
              (std::numeric_limits<int64_t>::max() / 2) - 1,
              Presence::Optional),
      integer("time_index", &XASOptions::timeIndex, 0,
              std::numeric_limits<uint32_t>::max(), Presence::Optional),
  };
};

/// A validated X-ray absorption spectroscopy benchmark.
///
/// Two independent Hadamard tests measure the normalized dipole correlation
/// at one time. The first result bit samples the real part and the second
/// samples the imaginary part.
///
/// For each bit, zero contributes \f$+1\f$ and one contributes \f$-1\f$.
class XAS final : public BenchmarkBase<XAS, XASOptions> {
public:
  /// Time step \f$\pi/6\f$ for excitation energies in \f$[1,5]\f$.
  static constexpr double TIME_STEP = std::numbers::pi / 6.;

  [[nodiscard]] static llvm::Expected<XAS> create(XASOptions options = {});

  /// Return the ideal probability of a big-endian logical outcome.
  ///
  /// Requires a binary outcome of `output().width` bits.
  [[nodiscard]] double probability(std::string_view outcome) const;

  /// Compare counts with the joint distribution of both probes.
  [[nodiscard]] llvm::Expected<Evaluation> evaluate(const Counts& counts) const;

private:
  explicit XAS(XASOptions options);
};

} // namespace mqt::bench
