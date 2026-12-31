/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "CircuitUtils.h"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"

#include <cstdint>

namespace mqt::bench::detail {

using namespace mlir;

void applyFanOut(qc::QCProgramBuilder& builder, Value control, Value targets,
                 int64_t begin, int64_t end) {
  builder.scfFor(begin, end, 1, [&](Value i) {
    builder.cx(control, builder.loadQubit(targets, i));
  });
}

void measureXParity(qc::QCProgramBuilder& builder, Value data, int64_t size,
                    Value result) {
  // Conjugating X on the control by each CX extends it to that target.
  auto last = builder.loadQubit(data, builder.indexConstant(size - 1));
  applyFanOut(builder, last, data, 0, size - 1);
  builder.h(last).measure(last, result, 0);
}

Value indexToDouble(qc::QCProgramBuilder& builder, Value index) {
  auto integer =
      arith::IndexCastOp::create(builder, builder.getI64Type(), index);
  return arith::SIToFPOp::create(builder, builder.getF64Type(), integer);
}

void prepareWStates(qc::QCProgramBuilder& builder, ValueRange registers,
                    int64_t size) {
  auto zero = builder.indexConstant(0);
  auto step = builder.indexConstant(1);
  auto last = builder.indexConstant(size - 1);
  auto two = builder.floatConstant(2.);
  for (auto q : registers) {
    builder.x(builder.loadQubit(q, zero));
  }
  builder.scfFor(zero, last, step, [&](Value index) {
    // Split the excitation between this site and the remaining sites in a
    // 1 : remaining probability ratio.
    auto remaining = arith::SubIOp::create(builder, last, index);
    auto root =
        math::SqrtOp::create(builder, indexToDouble(builder, remaining));
    auto angle = arith::MulFOp::create(builder, two,
                                       math::AtanOp::create(builder, root));
    auto next = arith::AddIOp::create(builder, index, step);
    for (auto q : registers) {
      auto left = builder.loadQubit(q, index);
      auto right = builder.loadQubit(q, next);
      builder.cry(angle, left, right).cx(right, left);
    }
  });
}

} // namespace mqt::bench::detail
