/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/ToffoliHeavy.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"

#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> toffoliHeavy(qc::QCProgramBuilder& builder,
                                const ToffoliHeavy& benchmark) {
  const auto size = 3 * static_cast<int64_t>(benchmark.options().triples);
  auto data = builder.allocQubitRegisterStorage(size, "data");
  auto target = builder.allocQubit();
  auto result = builder.allocClassicalBitRegister(1, benchmark.output().name);
  auto one = builder.indexConstant(1);
  auto two = builder.indexConstant(2);

  // Uncompute each call's scratch qubit before the builder releases it.
  auto c3x = builder.createFunction(
      "c3x", SmallVector<Type>(4, qc::QubitType::get(builder.getContext())),
      [&](ValueRange qubits) {
        auto scratch = builder.allocQubit();
        builder.mcx({qubits[0], qubits[1]}, scratch);
        builder.mcx({scratch, qubits[2]}, qubits[3]);
        builder.mcx({qubits[0], qubits[1]}, scratch);
        return SmallVector<Value>{};
      });

  builder.scfFor(0, size, 3, [&](Value i) {
    auto a = builder.loadQubit(data, i);
    auto b = builder.loadQubit(data, arith::AddIOp::create(builder, i, one));
    auto c = builder.loadQubit(data, arith::AddIOp::create(builder, i, two));
    builder.h(a).h(b).h(c);
    builder.call(c3x, {a, b, c, target});
  });
  builder.measure(target, result, 0);
  return {result};
}

} // namespace mqt::bench
