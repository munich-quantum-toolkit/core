/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/GHZ.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp" // IWYU pragma: keep

#include "llvm/Support/Error.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <system_error>

namespace mqt::bench {

GHZ::GHZ(GHZOptions options) : BenchmarkBase(options, options.qubits) {}

llvm::Expected<GHZ> GHZ::create(GHZOptions options) {
  if (auto error = validateFields(options, "GHZ")) {
    return error;
  }
  if (options.basis == GHZBasis::X &&
      options.qubits > GHZOptions::MAX_X_BASIS_QUBITS) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "GHZ X-basis qubits must be between 1 and 1075");
  }
  return GHZ(options);
}

double GHZ::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);

  if (options_.basis == GHZBasis::Z) {
    const auto allZero = outcome.find('1') == std::string_view::npos;
    const auto allOne = outcome.find('0') == std::string_view::npos;
    return allZero || allOne ? 0.5 : 0.;
  }

  size_t ones = 0;
  for (const auto bit : outcome) {
    ones += bit == '1' ? 1U : 0U;
  }
  if (ones % 2U != 0U) {
    return 0.;
  }
  return std::ldexp(1., 1 - static_cast<int>(options_.qubits));
}

template class BenchmarkBase<GHZ, GHZOptions>;

} // namespace mqt::bench
