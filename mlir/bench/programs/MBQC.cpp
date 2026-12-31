/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/MBQC.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <numbers>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> mbqc(qc::QCProgramBuilder& builder, const MBQC& benchmark) {
  const auto size = static_cast<int64_t>(benchmark.options().qubits);
  auto cluster = builder.allocQubitRegisterStorage(size, "cluster");
  auto result = builder.allocClassicalBitRegister(
      static_cast<int64_t>(benchmark.output().width), benchmark.output().name);
  auto one = builder.indexConstant(1);
  auto input = builder.loadQubit(cluster, builder.indexConstant(0));

  builder.h(input);
  builder.s(input);
  builder.scfFor(one, size, one,
                 [&](Value i) { builder.h(builder.loadQubit(cluster, i)); });
  // Alternate bonds so the entire cluster takes two CZ layers.
  for (const int64_t start : {1, 2}) {
    builder.scfFor(start, size, 2, [&](Value i) {
      auto previous = arith::SubIOp::create(builder, i, one);
      builder.cz(builder.loadQubit(cluster, i),
                 builder.loadQubit(cluster, previous));
    });
  }

  const auto measureAdaptively = [&](Value index, double angle, Value flip) {
    auto qubit = builder.loadQubit(cluster, index);
    auto rotation =
        arith::SelectOp::create(builder, flip, builder.floatConstant(-angle),
                                builder.floatConstant(angle));
    builder.rz(rotation, qubit);
    builder.h(qubit);
    return builder.measure(qubit);
  };

  builder.h(input);
  auto s1 = builder.measure(input);
  auto s2 = measureAdaptively(one, std::numbers::pi / 4., s1);
  auto s3 =
      measureAdaptively(builder.indexConstant(2), std::numbers::pi / 3., s2);
  auto zCorrection = arith::XOrIOp::create(builder, s1, s3);
  auto s4 = measureAdaptively(builder.indexConstant(3), std::numbers::pi / 6.,
                              zCorrection);
  auto xCorrection = arith::XOrIOp::create(builder, s2, s4);

  auto last = builder.indexConstant(size - 1);
  auto output = builder.loadQubit(cluster, last);
  const auto correct = [&](Value x, Value z) {
    builder.scfIf(x, [&] { builder.x(output); });
    builder.scfIf(z, [&] { builder.z(output); });
  };
  if (size == 5) {
    correct(xCorrection, zCorrection);
  } else {
    // Each H Rz(π/4) step flips the angle for X and swaps the corrections.
    auto first = builder.indexConstant(4);
    auto corrections = scf::ForOp::create(
        builder, first, last, one, ValueRange{xCorrection, zCorrection},
        [&](OpBuilder& b, Location loc, Value i, ValueRange args) {
          auto bit = measureAdaptively(i, std::numbers::pi / 4., args[0]);
          auto x = arith::XOrIOp::create(builder, args[1], bit);
          scf::YieldOp::create(b, loc, ValueRange{x, args[0]});
        });
    correct(corrections.getResult(0), corrections.getResult(1));

    // Undo the additional rotations.
    builder.scfFor(first, last, one, [&](Value) {
      builder.h(output);
      builder.rz(-std::numbers::pi / 4., output);
    });
  }
  builder.rx(-std::numbers::pi / 6., output);
  builder.rz(-std::numbers::pi / 3., output);
  builder.rx(-std::numbers::pi / 4., output);
  builder.sdg(output);
  builder.h(output);
  builder.measure(output, result, 0);
  return {result};
}

} // namespace mqt::bench
