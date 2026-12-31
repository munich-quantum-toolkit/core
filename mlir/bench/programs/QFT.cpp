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

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Bitstring.h"
#include "Programs.h"
#include "QFTUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <numbers>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> qft(qc::QCProgramBuilder& builder, const QFT& benchmark) {
  const auto& options = benchmark.options();
  const auto width = static_cast<int64_t>(benchmark.output().width);
  auto result =
      builder.allocClassicalBitRegister(width, benchmark.output().name);
  const detail::Bitstring frequency(builder, options.frequency);
  auto half = builder.floatConstant(0.5);
  auto negativePi = builder.floatConstant(-std::numbers::pi);

  // The high input bit stays zero to restrict the tone to the first half.
  // The next input phase uses the two lowest frequency bits, then three, etc.
  auto initial = builder.floatConstant(
      options.frequency.back() == '1' ? -std::numbers::pi : 0.);
  const auto phase = [&](Value previous, Value i) {
    return detail::advancePhaseCorrection(builder, previous, frequency[i], half,
                                          negativePi);
  };

  if (options.method == QFTMethod::Semiclassical) {
    auto query = builder.allocQubit();
    builder.h(query);
    auto first = builder.measure(query, result, 0);
    auto feedback = builder.floatConstant(std::numbers::pi / 2.);
    // The tone and the measurement correction both halve each round.
    builder.scfFor(
        1, width, 1, {initial, first}, [&](Value i, ValueRange args) {
          auto bit =
              arith::UIToFPOp::create(builder, builder.getF64Type(), args[1]);
          auto correction = arith::MulFOp::create(builder, bit, feedback);
          auto angle =
              arith::AddFOp::create(builder, phase(args[0], i), correction);
          builder.reset(query);
          builder.h(query);
          builder.p(angle, query);
          builder.h(query);
          auto measured = builder.measure(query, result, i);
          return SmallVector<Value>{angle, measured};
        });
    return {result};
  }

  auto query = builder.allocQubitRegisterStorage(width, "query");
  auto last = builder.indexConstant(width - 1);
  builder.scfFor(1, width, 1, initial, [&](Value i, ValueRange args) {
    auto angle = phase(args.front(), i);
    auto qubit =
        builder.loadQubit(query, arith::SubIOp::create(builder, last, i));
    builder.h(qubit);
    builder.p(angle, qubit);
    return SmallVector<Value>{angle};
  });
  detail::qft(builder, query, width);
  builder.scfFor(0, width, 1, [&](Value i) {
    auto resultIndex = arith::SubIOp::create(builder, last, i);
    builder.measure(builder.loadQubit(query, i), result, resultIndex);
  });
  return {result};
}

} // namespace mqt::bench
