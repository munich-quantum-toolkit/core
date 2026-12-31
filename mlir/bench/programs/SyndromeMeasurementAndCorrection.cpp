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

#include "CircuitUtils.h"
#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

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

  builder.h(reference);
  builder.cx(reference, first);
  detail::applyFanOut(builder, first, data, 1, size);

  auto noFlip = builder.boolConstant(false);
  const auto countBit = [&](Value count, Value bit) {
    auto increment = arith::SelectOp::create(builder, bit, one, zero);
    return arith::AddIOp::create(builder, count, increment).getResult();
  };
  // Stop drawing coins once the error budget is exhausted.
  builder.scfFor(zero, end, one, zero, [&](Value i, ValueRange args) {
    auto belowLimit = arith::CmpIOp::create(builder, arith::CmpIPredicate::slt,
                                            args.front(), limit);
    auto draw = scf::IfOp::create(
        builder, belowLimit,
        [&](OpBuilder& nested, Location l) {
          auto coin = builder.loadQubit(coins, i);
          builder.h(coin);
          scf::YieldOp::create(nested, l, builder.measure(coin));
        },
        [&](OpBuilder& nested, Location l) {
          scf::YieldOp::create(nested, l, noFlip);
        });
    auto flip = draw.getResult(0);
    builder.scfIf(flip, [&] { builder.x(builder.loadQubit(data, i)); });
    return SmallVector<Value>{countBit(args.front(), flip)};
  });

  // Prefix parity i is e[0] XOR e[i]. Count ones as the checks arrive.
  auto checks = builder.scfFor(
      one, end, one, {noFlip, zero}, [&](Value i, ValueRange args) {
        auto previous = arith::SubIOp::create(builder, i, one);
        auto ancilla = builder.loadQubit(ancillas, previous);
        // Touch the shared qubit first here and last in the next check.
        builder.cx(builder.loadQubit(data, i), ancilla);
        builder.cx(builder.loadQubit(data, previous), ancilla);
        auto parity =
            arith::XOrIOp::create(builder, args[0], builder.measure(ancilla));
        builder.storeClassicalBit(parity, parities, i);
        return SmallVector<Value>{parity, countBit(args[1], parity)};
      });

  auto majority = arith::CmpIOp::create(builder, arith::CmpIPredicate::sgt,
                                        checks[1], limit);
  builder.scfFor(zero, end, one, [&](Value i) {
    auto flip = arith::XOrIOp::create(
        builder, builder.loadClassicalBit(parities, i), majority);
    builder.scfIf(flip, [&] { builder.x(builder.loadQubit(data, i)); });
  });

  // Undo the encoding and Bell preparation, then check the data and reference.
  detail::applyFanOut(builder, first, data, 1, size);
  builder.cx(reference, first);
  builder.h(reference);
  auto referenceBit = builder.measure(reference);
  auto failed = builder.scfFor(
      zero, end, one, referenceBit, [&](Value i, ValueRange args) {
        auto bit = builder.measure(builder.loadQubit(data, i));
        auto any = arith::OrIOp::create(builder, args.front(), bit);
        return SmallVector<Value>{any};
      });
  builder.storeClassicalBit(failed.front(), result, zero);
  return {result};
}

} // namespace mqt::bench
