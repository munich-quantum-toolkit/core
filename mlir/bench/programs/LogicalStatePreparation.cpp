/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/LogicalStatePreparation.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value>
logicalStatePreparation(qc::QCProgramBuilder& builder,
                        const LogicalStatePreparation& benchmark) {
  const auto distance = static_cast<int64_t>(benchmark.options().distance);
  const auto sites = distance * (distance - 1);
  const auto vertical = distance * distance;
  const auto horizontal = (distance - 1) * (distance - 1);
  const auto size = vertical + horizontal;
  auto data = builder.allocQubitRegisterStorage(size, "data");
  auto ancillas = builder.allocQubitRegisterStorage(sites, "ancillas");
  auto syndrome = builder.allocClassicalBitRegister(sites, "syndrome");
  auto result = builder.allocClassicalBitRegister(
      static_cast<int64_t>(benchmark.output().width), benchmark.output().name);
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  auto stride = builder.indexConstant(distance);
  auto end = builder.indexConstant(sites);

  // Vertical edges come first. In row-major order, each row has one
  // more site than horizontal edge, so edge i starts at site i + row.
  const auto toggleHorizontalEdges = [&](Value controls) {
    auto width = builder.indexConstant(distance - 1);
    auto start = builder.indexConstant(vertical);
    builder.scfFor(zero, horizontal, one, [&](Value i) {
      auto row = arith::DivUIOp::create(builder, i, width);
      auto left = arith::AddIOp::create(builder, i, row);
      auto right = arith::AddIOp::create(builder, left, one);
      auto edge =
          builder.loadQubit(data, arith::AddIOp::create(builder, start, i));
      builder.cx(builder.loadQubit(controls, left), edge);
      builder.cx(builder.loadQubit(controls, right), edge);
    });
  };

  builder.scfFor(zero, end, one, [&](Value i) {
    auto ancilla = builder.loadQubit(ancillas, i);
    auto below = arith::AddIOp::create(builder, i, stride);
    builder.h(ancilla);
    builder.cx(ancilla, builder.loadQubit(data, i));
    builder.cx(ancilla, builder.loadQubit(data, below));
  });
  toggleHorizontalEdges(ancillas);

  // Measure from bottom to top to find the topmost defect in each column.
  // A column without defects skips the parity loop.
  auto last = builder.indexConstant(sites - 1);
  builder.scfFor(zero, stride, one, [&](Value column) {
    auto first = builder.scfFor(
        column, end, stride, end, [&](Value offset, ValueRange args) {
          auto i = arith::SubIOp::create(builder, last, offset).getResult();
          auto ancilla = builder.loadQubit(ancillas, i);
          builder.h(ancilla);
          auto defect = builder.measure(ancilla, syndrome, i);
          auto start =
              arith::SelectOp::create(builder, defect, i, args.front());
          return SmallVector<Value>{start};
        });
    builder.scfFor(first.front(), sites - distance, stride, [&](Value i) {
      auto next = arith::AddIOp::create(builder, i, stride).getResult();
      auto parity =
          arith::XOrIOp::create(builder, builder.loadClassicalBit(syndrome, i),
                                builder.loadClassicalBit(syndrome, next));
      builder.storeClassicalBit(parity, syndrome, next);
    });
  });
  // Adjacent prefix parities differ exactly at a defect.
  builder.scfFor(zero, end, one, [&](Value i) {
    builder.scfIf(builder.loadClassicalBit(syndrome, i), [&] {
      auto below = arith::AddIOp::create(builder, i, stride);
      builder.z(builder.loadQubit(data, below));
    });
  });

  // Decode vertical prefixes into site bits and the logical Z parity of
  // each column. Remove the site contributions from the horizontal edges.
  builder.scfFor(zero, end, one, [&](Value i) {
    auto below = arith::AddIOp::create(builder, i, stride);
    builder.cx(builder.loadQubit(data, i), builder.loadQubit(data, below));
  });
  toggleHorizontalEdges(data);
  builder.scfFor(zero, end, one,
                 [&](Value i) { builder.h(builder.loadQubit(data, i)); });
  auto failed =
      builder.scfFor(zero, size, one, builder.boolConstant(false),
                     [&](Value i, ValueRange args) {
                       auto bit = builder.measure(builder.loadQubit(data, i));
                       auto any =
                           arith::OrIOp::create(builder, args.front(), bit);
                       return SmallVector<Value>{any};
                     });
  builder.storeClassicalBit(failed.front(), result, zero);
  return {result};
}

} // namespace mqt::bench
