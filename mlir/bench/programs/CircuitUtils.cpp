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

#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>

namespace mqt::bench::detail {

using namespace mlir;

void applyFanOut(qc::QCProgramBuilder& builder, Value control, Value targets,
                 int64_t begin, int64_t end) {
  builder.scfFor(begin, end, 1, [&](Value i) {
    builder.cx(control, builder.loadQubit(targets, i));
  });
}

// Visit the edges of a binary heap in breadth-first order. Group siblings
// to keep the indices affine for OpenQASM. An even width has one lone child.
void fanOutTree(qc::QCProgramBuilder& builder, Value data, int64_t size,
                bool inverse) {
  const auto end = ((size - 1) / 2) + 1;
  const auto tail = [&] {
    if (size % 2 == 0) {
      auto parent = builder.loadQubit(data, builder.indexConstant(end - 1));
      builder.cx(parent,
                 builder.loadQubit(data, builder.indexConstant(size - 1)));
    }
  };
  if (inverse) {
    tail();
  }
  auto one = builder.indexConstant(1);
  auto upper = builder.indexConstant(end);
  builder.scfFor(one, upper, one, [&](Value i) {
    if (inverse) {
      i = arith::SubIOp::create(builder, upper, i);
    }
    auto index = arith::SubIOp::create(builder, i, one);
    auto parent = builder.loadQubit(data, index);
    auto right = arith::AddIOp::create(builder, i, i);
    auto left = arith::SubIOp::create(builder, right, one);
    builder.cx(parent, builder.loadQubit(data, left));
    builder.cx(parent, builder.loadQubit(data, right));
  });
  if (!inverse) {
    tail();
  }
}

void measureXParity(qc::QCProgramBuilder& builder, Value data, int64_t size,
                    Value result) {
  // The inverse tree maps the product of X observables to X on the root.
  fanOutTree(builder, data, size, true);
  auto root = builder.loadQubit(data, builder.indexConstant(0));
  builder.h(root).measure(root, result, 0);
}

Value indexToDouble(qc::QCProgramBuilder& builder, Value index) {
  auto integer =
      arith::IndexCastOp::create(builder, builder.getI64Type(), index);
  return arith::SIToFPOp::create(builder, builder.getF64Type(), integer);
}

static void split(qc::QCProgramBuilder& builder, ValueRange registers, Value i,
                  Value j, Value angle) {
  for (auto data : registers) {
    auto left = builder.loadQubit(data, i);
    auto right = builder.loadQubit(data, j);
    builder.cry(angle, left, right).cx(right, left);
  }
}

static double splitAngle(int64_t left, int64_t right) {
  const auto ratio = static_cast<double>(right) / static_cast<double>(left);
  return 2. * std::atan(std::sqrt(ratio));
}

void prepareWState(qc::QCProgramBuilder& builder, Value data, int64_t size) {
  builder.x(builder.loadQubit(data, builder.indexConstant(0)));
  // Each block carries its excitation on the first wire. Halve all full
  // blocks in parallel. Only the last block can need an unequal split.
  for (auto width = std::bit_ceil(static_cast<uint64_t>(size)); width > 1;
       width /= 2) {
    const auto half = static_cast<int64_t>(width / 2);
    const auto tail = static_cast<int64_t>(static_cast<uint64_t>(size) % width);
    const auto end = size - tail;
    auto offset = builder.indexConstant(half);
    if (end != 0) {
      auto angle = builder.floatConstant(std::numbers::pi / 2.);
      builder.scfFor(0, end, static_cast<int64_t>(width), [&](Value i) {
        split(builder, data, i, arith::AddIOp::create(builder, i, offset),
              angle);
      });
    }
    if (tail > half) {
      split(builder, data, builder.indexConstant(end),
            builder.indexConstant(end + half),
            builder.floatConstant(splitAngle(half, tail - half)));
    }
  }
}

void prepareModeRegisters(qc::QCProgramBuilder& builder, ValueRange registers,
                          int64_t size) {
  auto zero = builder.indexConstant(0);
  for (auto data : registers) {
    builder.x(builder.loadQubit(data, zero));
  }
  // Split the excitation between even and odd sites in proportion to
  // their counts. Growing both chains in index order frees the early
  // modes for the XAS probe. Up to four sites a single chain is as fast.
  const int64_t stride = size > 4 ? 2 : 1;
  if (stride == 2) {
    split(builder, registers, zero, builder.indexConstant(1),
          builder.floatConstant(splitAngle(size - size / 2, size / 2)));
  }
  auto step = builder.indexConstant(stride);
  auto last = builder.indexConstant(size - 1);
  builder.scfFor(0, size - stride, 1, [&](Value i) {
    auto span = arith::SubIOp::create(builder, last, i);
    // Leave one site's share here and pass the rest down this chain.
    auto remaining = arith::DivSIOp::create(builder, span, step);
    auto j = arith::AddIOp::create(builder, i, step);
    auto root =
        math::SqrtOp::create(builder, indexToDouble(builder, remaining));
    auto angle = arith::MulFOp::create(builder, builder.floatConstant(2.),
                                       math::AtanOp::create(builder, root));
    split(builder, registers, i, j, angle);
  });
}

} // namespace mqt::bench::detail
