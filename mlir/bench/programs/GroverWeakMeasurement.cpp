/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/GroverWeakMeasurement.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "GroverUtils.h"
#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace mqt::bench {

using namespace mlir;

static void groverIteration(qc::QCProgramBuilder& builder,
                            llvm::ArrayRef<Value> search,
                            std::string_view markedBitstring) {
  detail::markPhase(builder, search, markedBitstring);
  for (auto qubit : search) {
    builder.h(qubit);
    builder.x(qubit);
  }
  builder.mcz(search.drop_back(), search.back());
  for (auto qubit : search) {
    builder.x(qubit);
    builder.h(qubit);
  }
}

SmallVector<Value>
groverWeakMeasurement(qc::QCProgramBuilder& builder,
                      const GroverWeakMeasurement& benchmark) {
  const auto& options = benchmark.options();
  const auto width = static_cast<int64_t>(benchmark.qubits());
  auto search = builder.allocQubitRegister(width, "search");
  auto probe = builder.allocQubit();
  auto result =
      builder.allocClassicalBitRegister(width + 1, benchmark.output().name);

  for (auto qubit : search.qubits) {
    builder.h(qubit);
  }

  const auto angle = 2. * std::asin(std::sqrt(*options.measurementStrength));
  llvm::ArrayRef<Value> searchQubits(search.qubits);
  auto budget =
      builder.indexConstant(static_cast<int64_t>(benchmark.maxProbes()));
  auto one = builder.indexConstant(1);
  scf::WhileOp::create(
      builder, builder.getIndexType(), budget,
      [&](OpBuilder&, Location loc, ValueRange remaining) {
        groverIteration(builder, searchQubits, options.markedBitstring);

        // The probe starts in zero and a failed detection leaves it there.
        detail::maskMarkedState(builder, searchQubits, options.markedBitstring);
        builder.mcry(angle, searchQubits, probe);
        detail::maskMarkedState(builder, searchQubits, options.markedBitstring);

        auto detected = builder.measure(probe, result, width);
        auto missed = arith::XOrIOp::create(builder, detected,
                                            builder.boolConstant(true));
        auto more = arith::CmpIOp::create(builder, arith::CmpIPredicate::ugt,
                                          remaining.front(), one);
        auto again = arith::AndIOp::create(builder, missed, more);
        scf::ConditionOp::create(builder, loc, again, remaining);
      },
      [&](OpBuilder&, Location loc, ValueRange remaining) {
        auto next = arith::SubIOp::create(builder, remaining.front(), one);
        scf::YieldOp::create(builder, loc, next.getResult());
      });

  for (size_t index = 0; index < search.qubits.size(); ++index) {
    builder.measure(search[index], result, static_cast<int64_t>(index));
  }
  return {result};
}

} // namespace mqt::bench
