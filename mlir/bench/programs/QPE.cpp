/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/QPE.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"
#include "QFTUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"

#include <bit>
#include <cstdint>
#include <numbers>

namespace mqt::bench {

using namespace mlir;

[[nodiscard]] static Value controlledPhaseAngle(qc::QCProgramBuilder& builder,
                                                Value residue,
                                                uint64_t denominator) {
  auto numerator =
      arith::UIToFPOp::create(builder, builder.getF64Type(), residue);
  auto turns = arith::DivFOp::create(
      builder, numerator,
      builder.floatConstant(static_cast<double>(denominator)));
  return arith::MulFOp::create(builder, turns,
                               builder.floatConstant(2. * std::numbers::pi));
}

SmallVector<Value> qpe(qc::QCProgramBuilder& builder, const QPE& benchmark) {
  const auto precision = static_cast<int64_t>(benchmark.options().precision);
  const bool iterative = benchmark.options().method == QPEMethod::Iterative;
  auto ancilla = builder.allocQubit();
  auto query = iterative
                   ? builder.allocQubit()
                   : builder.allocQubitRegisterStorage(precision, "query");
  auto result =
      builder.allocClassicalBitRegister(precision, benchmark.output().name);
  builder.x(ancilla);

  auto last = builder.indexConstant(precision - 1);
  const auto& phase = benchmark.options().phase;
  const auto denominator = phase.denominator();

  // Compute one exact starting residue in O(log precision). Products of
  // reduced uint64_t values fit in 128 bits.
  const llvm::APInt modulus(128, denominator);
  llvm::APInt initial(128, phase.numerator());
  llvm::APInt factor(128, 2);
  for (auto exponent = static_cast<uint64_t>(precision - 1); exponent != 0;
       exponent >>= 1U) {
    if ((exponent & 1U) != 0) {
      initial = (initial * factor).urem(modulus);
    }
    factor = (factor * factor).urem(modulus);
  }
  auto initialResidue =
      builder.intConstant(static_cast<int64_t>(initial.getZExtValue()));

  // For d=2^s*m with odd m, high powers reverse by halving and adding
  // ceil(d/2) when (residue>>s) is odd. Pack the lost wrap bits for powers at
  // most s.
  const auto shift = static_cast<unsigned>(
      std::countr_zero(denominator)); // spellchecker:disable-line
  uint64_t wraps = 0;
  auto residue = phase.numerator();
  for (unsigned power = 1; power <= shift; ++power) {
    if (residue >= denominator - residue) {
      wraps |= uint64_t{1} << power;
      residue -= denominator - residue;
    } else {
      residue += residue;
    }
  }
  auto integerOne = builder.intConstant(1);
  auto integerZero = builder.intConstant(0);
  auto halfDenominator = builder.intConstant(
      static_cast<int64_t>((denominator >> 1U) + (denominator & 1U)));
  // Highest powers first let the inverse QFT start on the earliest
  // available query wires. Iterative QPE uses the same order with feedback.
  SmallVector<Value> initialArgs{initialResidue};
  if (iterative) {
    initialArgs.push_back(builder.floatConstant(0.));
  }
  builder.scfFor(
      0, precision, 1, initialArgs, [&](Value index, ValueRange args) {
        auto current = args.front();
        auto angle = controlledPhaseAngle(builder, current, denominator);
        auto control = iterative ? query : builder.loadQubit(query, index);
        builder.h(control);
        builder.cp(angle, control, ancilla);

        Value wrap = current;
        if (shift != 0) {
          auto wrapBits = builder.intConstant(static_cast<int64_t>(wraps));
          auto shiftValue = builder.intConstant(shift);
          auto power = arith::SubIOp::create(builder, last, index);
          auto powerValue =
              arith::IndexCastOp::create(builder, builder.getI64Type(), power);
          // Keep the unused shift operand below 64 for large precisions.
          auto isLowPower = arith::CmpIOp::create(
              builder, arith::CmpIPredicate::ule, powerValue, shiftValue);
          auto boundedPower = arith::AndIOp::create(builder, powerValue,
                                                    builder.intConstant(63));
          auto lowWrap =
              arith::ShRUIOp::create(builder, wrapBits, boundedPower);
          auto highWrap = arith::ShRUIOp::create(builder, current, shiftValue);
          wrap =
              arith::SelectOp::create(builder, isLowPower, lowWrap, highWrap);
        }
        auto carried =
            arith::TruncIOp::create(builder, builder.getI1Type(), wrap);
        auto correction = arith::SelectOp::create(builder, carried,
                                                  halfDenominator, integerZero);
        auto halved = arith::ShRUIOp::create(builder, current, integerOne);
        auto next = arith::AddIOp::create(builder, halved, correction);
        SmallVector<Value> carriedArgs{next};
        if (iterative) {
          auto phaseCorrection = args.back();
          builder.p(phaseCorrection, query);
          builder.h(query);
          auto measured = builder.measure(query, result, index);
          builder.reset(query);
          carriedArgs.push_back(detail::advancePhaseCorrection(
              builder, phaseCorrection, measured, builder.floatConstant(0.5),
              builder.floatConstant(-std::numbers::pi / 2.)));
        }
        return carriedArgs;
      });
  if (!iterative) {
    detail::qft(builder, query, precision, true);
    builder.measureQubitRegister(query, result, precision);
  }
  return {result};
}

} // namespace mqt::bench
