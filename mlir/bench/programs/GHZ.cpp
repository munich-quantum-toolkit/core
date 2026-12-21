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

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

static void prepareStaticGHZ(qc::QCProgramBuilder& b, Value q, int64_t size,
                             GHZTopology topology) {
  auto root = b.loadQubit(q, b.indexConstant(0));
  b.h(root);
  auto one = b.indexConstant(1);
  b.scfFor(one, size, one, [&](Value i) {
    auto control = root;
    if (topology == GHZTopology::Linear) {
      auto previous = arith::SubIOp::create(b, i, one);
      control = b.loadQubit(q, previous);
    }
    b.cx(control, b.loadQubit(q, i));
  });
}

static void prepareMeasurementBasedGHZ(qc::QCProgramBuilder& b, Value q,
                                       int64_t size) {
  auto one = b.indexConstant(1);
  auto two = b.indexConstant(2);
  b.h(b.loadQubit(q, b.indexConstant(0)));
  // Each interior odd qubit records the parity of its even neighbors.
  b.scfFor(one, size - 1, two, [&](Value i) {
    auto left = b.loadQubit(q, arith::SubIOp::create(b, i, one));
    auto odd = b.loadQubit(q, i);
    auto right = b.loadQubit(q, arith::AddIOp::create(b, i, one));
    b.h(right);
    b.cx(left, odd);
    b.cx(right, odd);
  });

  // The incoming parity aligns the left neighbor with qubit zero. The
  // current measurement contributes to the correction for the next pair.
  auto loop = scf::ForOp::create(
      b, one, b.indexConstant(size), two, ValueRange{b.boolConstant(false)},
      [&](OpBuilder& builder, Location loc, Value i, ValueRange args) {
        auto left = b.loadQubit(q, arith::SubIOp::create(b, i, one));
        auto odd = b.loadQubit(q, i);
        auto bit = b.measure(odd);
        b.scfIf(bit, [&] { b.x(odd); });
        b.scfIf(args.front(), [&] { b.x(left); });
        b.cx(left, odd);
        auto parity = arith::XOrIOp::create(b, args.front(), bit);
        scf::YieldOp::create(builder, loc, ValueRange{parity.getResult()});
      });
  if (size % 2 != 0) {
    auto last = b.loadQubit(q, b.indexConstant(size - 1));
    b.scfIf(loop.getResult(0), [&] { b.x(last); });
  }
}

SmallVector<Value> ghz(qc::QCProgramBuilder& b, const GHZ& benchmark) {
  const auto& options = benchmark.options();
  const auto size = static_cast<int64_t>(options.qubits);
  auto q = b.allocQubitRegisterStorage(size, "q");
  auto result = b.allocClassicalBitRegister(size, benchmark.output().name);

  if (options.topology == GHZTopology::MeasurementBased && size > 1) {
    prepareMeasurementBasedGHZ(b, q, size);
  } else {
    prepareStaticGHZ(b, q, size, options.topology);
  }

  if (options.basis == GHZBasis::X) {
    b.scfFor(0, size, 1, [&](Value iv) { b.h(b.loadQubit(q, iv)); });
  }
  b.measureQubitRegister(q, result, size);

  return {result};
}
} // namespace mqt::bench
