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

void prepareWState(qc::QCProgramBuilder& builder, Value qubits, Value offset,
                   int64_t size) {
  auto count = builder.indexConstant(size);
  auto step = builder.indexConstant(1);
  auto one = builder.floatConstant(1.);
  auto two = builder.floatConstant(2.);

  builder.x(builder.loadQubit(qubits, offset));
  builder.scfFor(0, size - 1, 1, [&](Value index) {
    auto remaining = arith::SubIOp::create(builder, count, index);
    auto integer =
        arith::IndexCastOp::create(builder, builder.getI64Type(), remaining);
    auto floating =
        arith::SIToFPOp::create(builder, builder.getF64Type(), integer);
    auto root = math::SqrtOp::create(builder, floating);
    auto cosine = arith::DivFOp::create(builder, one, root);
    auto angle = arith::MulFOp::create(builder, two,
                                       math::AcosOp::create(builder, cosine));
    auto current = arith::AddIOp::create(builder, offset, index);
    auto next = arith::AddIOp::create(builder, current, step);
    auto left = builder.loadQubit(qubits, current);
    auto right = builder.loadQubit(qubits, next);
    builder.cry(angle, left, right);
    builder.cx(right, left);
  });
}

} // namespace mqt::bench::detail
