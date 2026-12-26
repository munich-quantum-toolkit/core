/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QFTUtils.h"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <numbers>

namespace mqt::bench::detail {

using namespace mlir;

void phaseRotationLoop(
    qc::QCProgramBuilder& builder, Value lower, Value upper, Value step,
    Value initialAngle, Value scale,
    const function_ref<void(Value angle, Value index)>& body) {
  builder.scfFor(
      lower, upper, step, initialAngle, [&](Value i, ValueRange args) {
        auto angle = args.front();
        body(angle, i);
        return SmallVector<Value>{arith::MulFOp::create(builder, angle, scale)};
      });
}

void phaseAdditionLoop(
    qc::QCProgramBuilder& builder, int64_t width,
    const function_ref<Value(Value target)>& bit,
    const function_ref<void(Value angle, Value target)>& body, bool inverse) {
  auto zero = builder.floatConstant(0.);
  auto half = builder.floatConstant(0.5);
  auto pi =
      builder.floatConstant(inverse ? -std::numbers::pi : std::numbers::pi);
  builder.scfFor(0, width, 1, zero, [&](Value target, ValueRange args) {
    auto angle =
        advancePhaseCorrection(builder, args.front(), bit(target), half, pi);
    body(angle, target);
    return SmallVector<Value>{angle};
  });
}

Value advancePhaseCorrection(qc::QCProgramBuilder& builder, Value correction,
                             Value inputBit, Value half, Value firstAngle) {
  auto scaled = arith::MulFOp::create(builder, correction, half);
  auto bit = arith::UIToFPOp::create(builder, builder.getF64Type(), inputBit);
  auto contribution = arith::MulFOp::create(builder, bit, firstAngle);
  return arith::AddFOp::create(builder, scaled, contribution);
}

void measurePhaseRounds(qc::QCProgramBuilder& builder, Value query,
                        Value result, int64_t prefix, int64_t precision,
                        double firstAngle, function_ref<void(Value)> prepare) {
  auto half = builder.floatConstant(0.5);
  auto angle = builder.floatConstant(firstAngle);
  auto correction = builder.floatConstant(0.);
  const auto rounds = [&](int64_t begin, int64_t end,
                          function_ref<void(Value)> init) {
    if (begin == end) {
      return;
    }
    auto results = builder.scfFor(
        begin, end, 1, correction, [&](Value round, ValueRange args) {
          init(round);
          builder.p(args.front(), query);
          builder.h(query);
          auto bit = builder.measure(query, result, round);
          builder.reset(query);
          auto next =
              advancePhaseCorrection(builder, args.front(), bit, half, angle);
          return SmallVector<Value>{next};
        });
    correction = results.front();
  };
  rounds(0, prefix, [&](Value) { builder.h(query); });
  rounds(prefix, precision, prepare);
}

void qft(qc::QCProgramBuilder& builder, Value qubitRegister, int64_t qubits,
         bool inverse) {
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  auto upper = builder.indexConstant(qubits);
  auto last = builder.indexConstant(qubits - 1);
  auto firstAngle =
      builder.floatConstant((inverse ? -1. : 1.) * std::numbers::pi / 2.);
  auto half = builder.floatConstant(0.5);
  builder.scfFor(zero, upper, one, [&](Value target) {
    if (!inverse) {
      target = arith::SubIOp::create(builder, last, target);
      builder.h(builder.loadQubit(qubitRegister, target));
    }
    auto previous = arith::SubIOp::create(builder, target, one).getResult();
    phaseRotationLoop(
        builder, zero, target, one, firstAngle, half,
        [&](Value angle, Value distance) {
          auto control =
              arith::SubIOp::create(builder, previous, distance).getResult();
          builder.cp(angle, builder.loadQubit(qubitRegister, control),
                     builder.loadQubit(qubitRegister, target));
        });
    if (inverse) {
      builder.h(builder.loadQubit(qubitRegister, target));
    }
  });
}

} // namespace mqt::bench::detail
