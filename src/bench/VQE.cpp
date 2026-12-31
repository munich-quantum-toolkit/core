/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/VQE.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"
#include "bench/VQEAnsatz.hpp"

#include "EvaluationUtils.hpp"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cassert>
#include <cstdint>
#include <limits>
#include <string_view>
#include <system_error>
#include <utility>

namespace mqt::bench {

VQE::VQE(VQEOptions options, VQEAnsatz ansatz)
    : BenchmarkBase(options, 2 * options.qubits), ansatz_(std::move(ansatz)) {}

llvm::Expected<VQE> VQE::create(VQEOptions options) {
  if (auto error = validateFields(options, "VQE")) {
    return error;
  }
  auto ansatz =
      VQEAnsatz::create({.qubits = options.qubits, .depth = options.depth});
  if (!ansatz) {
    return ansatz.takeError();
  }
  // Two or more rotation layers already require at least 2n angles.
  if (options.trainingShots >
      std::numeric_limits<int64_t>::max() / ((2 * options.qubits) - 1)) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "VQE training total must fit a signed 64-bit integer");
  }
  return VQE(options, std::move(*ansatz));
}

int64_t VQE::energy(const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  const llvm::StringRef bits(outcome);
  const auto positive =
      detail::countTransitions(bits.take_front(options_.qubits)) +
      bits.drop_front(options_.qubits).count('1');
  const auto negative = output_.width - 1 - positive;
  return static_cast<int64_t>(positive) - static_cast<int64_t>(negative);
}

llvm::Expected<VQEEvaluation> VQE::evaluate(const Counts& counts) const {
  auto shots = detail::validateCounts(counts, output_.width);
  if (!shots) {
    return shots.takeError();
  }
  // Sum exactly, keeping APInt inline when even the worst case fits.
  const auto width =
      *shots <= std::numeric_limits<int64_t>::max() / (output_.width - 1)
          ? 64U
          : 128U;
  llvm::APInt weightedEnergy(width, 0);
  for (const auto& [outcome, count] : counts) {
    const auto score = static_cast<uint64_t>(energy(outcome));
    weightedEnergy += llvm::APInt(width, score, /*isSigned=*/true) * count;
  }
  llvm::APFloat total(0.);
  total.convertFromAPInt(weightedEnergy, /*IsSigned=*/true,
                         llvm::APFloat::rmNearestTiesToEven);
  return VQEEvaluation{
      .shots = *shots,
      .meanEnergy = total.convertToDouble() / static_cast<double>(*shots),
  };
}

} // namespace mqt::bench
