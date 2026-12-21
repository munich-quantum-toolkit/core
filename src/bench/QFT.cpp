/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QFT.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp" // IWYU pragma: keep

#include "llvm/Support/Error.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <string_view>
#include <system_error>

namespace mqt::bench {

QFT::QFT(QFTOptions options) : BenchmarkBase(options, options.qubits) {}

llvm::Expected<QFT> QFT::create(QFTOptions options) {
  if (auto error = validateFields(options, "QFT")) {
    return error;
  }
  if (options.periodExponent > options.qubits) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "QFT period exponent must be at most the qubit count");
  }
  return QFT(options);
}

double QFT::probability(const std::string_view outcome) const {
  assert(outcome.size() == output_.width &&
         outcome.find_first_not_of("01") == std::string_view::npos);
  if (!std::ranges::all_of(outcome.substr(options_.periodExponent),
                           [](const char bit) { return bit == '0'; })) {
    return 0.;
  }
  return std::ldexp(1., -static_cast<int>(options_.periodExponent));
}

template class BenchmarkBase<QFT, QFTOptions>;

} // namespace mqt::bench
