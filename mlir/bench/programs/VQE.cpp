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

#include "bench/VQEAnsatz.hpp"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"
#include "VQEUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <numbers>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> vqe(qc::QCProgramBuilder& builder, const VQE& benchmark) {
  const auto& ansatz = benchmark.ansatz();
  const auto sweeps = static_cast<int64_t>(benchmark.options().sweeps);
  const auto shots = static_cast<int64_t>(benchmark.options().trainingShots);
  const auto size = static_cast<int64_t>(ansatz.options().qubits);
  const auto count = static_cast<int64_t>(ansatz.numParameters());
  auto qubits = builder.allocQubitRegisterStorage(size, "qubits");
  auto result = builder.allocClassicalBitRegister(
      static_cast<int64_t>(benchmark.output().width), benchmark.output().name);
  auto angles = memref::AllocaOp::create(
      builder, MemRefType::get({count}, builder.getF64Type()));
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  auto two = builder.indexConstant(2);
  auto width = builder.indexConstant(size);
  auto zeroScore = builder.intConstant(0);
  auto positive = builder.floatConstant(std::numbers::pi / 2.);
  auto negative = builder.floatConstant(-std::numbers::pi / 2.);
  auto firstStep = builder.floatConstant(std::numbers::pi / 4.);
  // OpenQASM 3 import cannot prove that a loop initializes every angle.
  auto initial = arith::ConstantOp::create(
      builder, builder.getZeroAttr(
                   RankedTensorType::get({count}, builder.getF64Type())));
  bufferization::MaterializeInDestinationOp::create(
      builder, Type{}, initial, angles, /*restrict=*/false, /*writable=*/true);

  const auto prepare = [&](Value basis) -> Value {
    builder.scfFor(zero, width, one, [&](Value i) {
      builder.reset(builder.loadQubit(qubits, i));
    });
    detail::prepareVQEAnsatz(builder, qubits, ansatz, [&](Value index) {
      return memref::LoadOp::create(builder, angles, index);
    });
    auto xBasis =
        arith::CmpIOp::create(builder, arith::CmpIPredicate::eq, basis, one);
    builder.scfIf(xBasis, [&] {
      builder.scfFor(zero, width, one,
                     [&](Value i) { builder.h(builder.loadQubit(qubits, i)); });
    });
    return xBasis;
  };

  // With equal shot budgets, compare counts of unequal Z neighbors and X ones.
  const auto measureBasis = [&](Value basis, ValueRange total) {
    auto xBasis = prepare(basis);
    auto measured = builder.scfFor(
        zero, width, one, {total.front(), builder.boolConstant(false)},
        [&](Value i, ValueRange state) {
          auto bit = builder.measure(builder.loadQubit(qubits, i));
          auto changed = arith::XOrIOp::create(builder, bit, state[1]);
          auto hasNeighbor =
              arith::CmpIOp::create(builder, arith::CmpIPredicate::ne, i, zero);
          auto bond = arith::AndIOp::create(builder, hasNeighbor, changed);
          auto score = arith::SelectOp::create(builder, xBasis, bit, bond);
          auto increment =
              arith::ExtUIOp::create(builder, builder.getI64Type(), score);
          auto sum = arith::AddIOp::create(builder, state[0], increment);
          return SmallVector<Value>{sum, bit};
        });
    return SmallVector<Value>{measured.front()};
  };
  const auto sample = [&](Value, ValueRange total) {
    auto scores = builder.scfFor(zero, two, one, total, measureBasis);
    return SmallVector<Value>{scores.front()};
  };

  builder.scfFor(zero, sweeps, one, [&](Value sweep) {
    auto iteration = arith::AddIOp::create(builder, sweep, one);
    auto integer =
        arith::IndexCastOp::create(builder, builder.getI64Type(), iteration);
    auto divisor =
        arith::SIToFPOp::create(builder, builder.getF64Type(), integer);
    auto step = arith::DivFOp::create(builder, firstStep, divisor);
    builder.scfFor(zero, count, one, [&](Value j) {
      auto current = memref::LoadOp::create(builder, angles, j);
      // Both shifts start at the same angle. The loop yields the positive
      // shift's total first and the negative shift's total second.
      auto scores = builder.scfFor(
          zero, two, one, {zeroScore, zeroScore},
          [&](Value shift, ValueRange previous) {
            auto plus = arith::CmpIOp::create(builder, arith::CmpIPredicate::eq,
                                              shift, zero);
            auto delta =
                arith::SelectOp::create(builder, plus, positive, negative);
            auto shifted = arith::AddFOp::create(builder, current, delta);
            memref::StoreOp::create(builder, shifted, angles, j);
            auto total = builder.scfFor(zero, shots, one, zeroScore, sample);
            return SmallVector<Value>{previous.back(), total.front()};
          });

      auto different = arith::CmpIOp::create(builder, arith::CmpIPredicate::ne,
                                             scores[0], scores[1]);
      builder.scfIf(
          different,
          [&] {
            auto increase = arith::CmpIOp::create(
                builder, arith::CmpIPredicate::slt, scores[0], scores[1]);
            auto up = arith::AddFOp::create(builder, current, step);
            auto down = arith::SubFOp::create(builder, current, step);
            auto updated = arith::SelectOp::create(builder, increase, up, down);
            memref::StoreOp::create(builder, updated, angles, j);
          },
          [&] { memref::StoreOp::create(builder, current, angles, j); });
    });
  });

  // Store Z in the high bits and X in the low bits of the final sample.
  builder.scfFor(zero, two, one, [&](Value basis) {
    auto xBasis = prepare(basis);
    auto offset = arith::SelectOp::create(builder, xBasis, zero, width);
    builder.scfFor(zero, width, one, [&](Value i) {
      auto bit = arith::AddIOp::create(builder, offset, i);
      builder.measure(builder.loadQubit(qubits, i), result, bit);
    });
  });
  return {result};
}

} // namespace mqt::bench
