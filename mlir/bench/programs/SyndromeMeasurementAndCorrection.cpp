/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/SyndromeMeasurementAndCorrection.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

static void injectBitFlips(qc::QCProgramBuilder& builder, Value data,
                           Value coins, Value size, Value limit) {
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  scf::ForOp::create(
      builder, zero, size, one, ValueRange{zero},
      [&](OpBuilder& b, Location loc, Value i, ValueRange args) {
        auto belowLimit = arith::CmpIOp::create(
            builder, arith::CmpIPredicate::slt, args.front(), limit);
        auto draw = scf::IfOp::create(
            builder, belowLimit,
            [&](OpBuilder& nested, Location l) {
              auto coin = builder.loadQubit(coins, i);
              builder.h(coin);
              scf::YieldOp::create(nested, l, builder.measure(coin));
            },
            [&](OpBuilder& nested, Location l) {
              scf::YieldOp::create(nested, l, builder.boolConstant(false));
            });
        auto flip = draw.getResult(0);
        builder.scfIf(flip, [&] { builder.x(builder.loadQubit(data, i)); });
        auto increment = arith::SelectOp::create(builder, flip, one, zero);
        auto count = arith::AddIOp::create(builder, args.front(), increment);
        scf::YieldOp::create(b, loc, ValueRange{count.getResult()});
      });
}

[[nodiscard]] static Value majorityParity(qc::QCProgramBuilder& builder,
                                          Value parities, Value limit) {
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  // The vote counts sum to the next index. One must exceed the limit
  // after at most 2 * limit + 1 votes.
  auto votes = scf::WhileOp::create(
      builder, TypeRange{zero.getType(), zero.getType()},
      ValueRange{zero, zero},
      [&](OpBuilder& b, Location loc, ValueRange args) {
        auto noZeroMajority = arith::CmpIOp::create(
            builder, arith::CmpIPredicate::sle, args[0], limit);
        auto noOneMajority = arith::CmpIOp::create(
            builder, arith::CmpIPredicate::sle, args[1], limit);
        auto undecided =
            arith::AndIOp::create(builder, noZeroMajority, noOneMajority);
        scf::ConditionOp::create(b, loc, undecided, args);
      },
      [&](OpBuilder& b, Location loc, ValueRange args) {
        auto index = arith::AddIOp::create(builder, args[0], args[1]);
        auto parity = builder.loadClassicalBit(parities, index);
        auto zeros = arith::AddIOp::create(
            builder, args[0],
            arith::SelectOp::create(builder, parity, zero, one));
        auto ones = arith::AddIOp::create(
            builder, args[1],
            arith::SelectOp::create(builder, parity, one, zero));
        scf::YieldOp::create(b, loc, ValueRange{zeros, ones});
      });
  return arith::CmpIOp::create(builder, arith::CmpIPredicate::sgt,
                               votes.getResult(1), limit);
}

SmallVector<Value> syndromeMeasurementAndCorrection(
    qc::QCProgramBuilder& builder,
    const SyndromeMeasurementAndCorrection& benchmark) {
  const auto size = static_cast<int64_t>(benchmark.options().dataQubits);
  auto data = builder.allocQubitRegisterStorage(size, "data");
  auto coins = builder.allocQubitRegisterStorage(size, "coins");
  auto ancillas = builder.allocQubitRegisterStorage(size - 1, "ancillas");
  auto reference = builder.allocQubit();
  auto parities = builder.allocClassicalBitRegister(size, "parities");
  auto result = builder.allocClassicalBitRegister(
      static_cast<int64_t>(benchmark.output().width), benchmark.output().name);
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  auto end = builder.indexConstant(size);
  auto limit = builder.indexConstant(size / 2);
  auto first = builder.loadQubit(data, zero);
  const auto fanOut = [&] {
    builder.scfFor(one, end, one, [&](Value i) {
      builder.cx(first, builder.loadQubit(data, i));
    });
  };

  builder.h(reference);
  builder.cx(reference, first);
  fanOut();
  injectBitFlips(builder, data, coins, end, limit);

  // The prefix parity at i is e[0] XOR e[i]. Bit zero starts at zero.
  builder.scfFor(one, end, one, [&](Value i) {
    auto previous = arith::SubIOp::create(builder, i, one);
    auto ancilla = builder.loadQubit(ancillas, previous);
    builder.cx(builder.loadQubit(data, previous), ancilla);
    builder.cx(builder.loadQubit(data, i), ancilla);
    auto bit = builder.measure(ancilla);
    auto parity = arith::XOrIOp::create(
        builder, builder.loadClassicalBit(parities, previous), bit);
    builder.storeClassicalBit(parity, parities, i);
  });

  auto majority = majorityParity(builder, parities, limit);
  builder.scfFor(zero, end, one, [&](Value i) {
    auto flip = arith::XOrIOp::create(
        builder, builder.loadClassicalBit(parities, i), majority);
    builder.scfIf(flip, [&] { builder.x(builder.loadQubit(data, i)); });
  });

  // Undo the encoding and Bell preparation, then check the data and reference.
  fanOut();
  builder.cx(reference, first);
  builder.h(reference);
  auto failed = scf::ForOp::create(
      builder, zero, end, one, ValueRange{builder.measure(reference)},
      [&](OpBuilder& b, Location loc, Value i, ValueRange args) {
        auto bit = builder.measure(builder.loadQubit(data, i));
        auto any = arith::OrIOp::create(builder, args.front(), bit);
        scf::YieldOp::create(b, loc, ValueRange{any.getResult()});
      });
  builder.storeClassicalBit(failed.getResult(0), result, 0);
  return {result};
}

} // namespace mqt::bench
