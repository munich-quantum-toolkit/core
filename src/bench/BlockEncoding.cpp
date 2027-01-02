/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/BlockEncoding.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"

#include "EvaluationUtils.hpp" // IWYU pragma: keep

#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Error.h"

#include <cassert>
#include <string_view>

namespace mqt::bench {

BlockEncoding::BlockEncoding(BlockEncodingOptions options)
    : BenchmarkBase(options, 2) {}

llvm::Expected<BlockEncoding>
BlockEncoding::create(BlockEncodingOptions options) {
  if (auto error = validateFields(options, "block-encoding")) {
    return error;
  }
  return BlockEncoding(options);
}

double BlockEncoding::probability(const std::string_view outcome) const {
  assert(!validateOutcome(outcome, output_.width));
  return llvm::StringSwitch<double>(outcome)
      .Case("00", 0.5)
      .Case("01", 0.125)
      .Case("10", 0.375)
      .Default(0.);
}

template class BenchmarkBase<BlockEncoding, BlockEncodingOptions>;

} // namespace mqt::bench
