/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/XAS.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "CircuitUtils.h"
#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>
#include <numbers>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> xas(qc::QCProgramBuilder& builder, const XAS& benchmark) {
  const auto sites = static_cast<int64_t>(benchmark.options().sites);
  const auto stride = sites + 1;
  auto q = builder.allocQubitRegisterStorage(2 * stride, "q");
  auto result = builder.allocClassicalBitRegister(2, benchmark.output().name);
  auto zero = builder.indexConstant(0);
  auto one = builder.indexConstant(1);
  auto second = builder.indexConstant(stride);
  auto two = builder.floatConstant(2.);
  auto three = builder.floatConstant(3.);
  auto spacing =
      builder.floatConstant(2. * std::numbers::pi / static_cast<double>(sites));
  auto negativeTime = builder.floatConstant(
      -static_cast<double>(benchmark.options().timeIndex) * XAS::TIME_STEP);

  // Put the imaginary probe first so wire order matches result bit indices.
  builder.scfFor(0, 2 * stride, stride, [&](Value index) {
    auto probe = builder.loadQubit(q, index);
    auto offset = arith::AddIOp::create(builder, index, one);
    builder.h(probe);
    detail::prepareWState(builder, q, offset, sites);
    builder.scfFor(0, sites, 1, [&](Value k) {
      auto integer =
          arith::IndexCastOp::create(builder, builder.getI64Type(), k);
      auto mode =
          arith::SIToFPOp::create(builder, builder.getF64Type(), integer);
      auto momentum = arith::MulFOp::create(builder, spacing, mode);
      auto hopping = arith::MulFOp::create(
          builder, two, math::CosOp::create(builder, momentum));
      auto energy = arith::SubFOp::create(builder, three, hopping);
      auto angle = arith::MulFOp::create(builder, negativeTime, energy);
      auto target = arith::AddIOp::create(builder, offset, k);
      // Exactly one mode is occupied, so the probe sees the offset once.
      builder.cp(angle, probe, builder.loadQubit(q, target));
    });
    auto imaginary =
        arith::CmpIOp::create(builder, arith::CmpIPredicate::eq, index, zero);
    builder.scfIf(imaginary, [&] { builder.sdg(probe); });
    builder.h(probe);
  });
  builder.measure(builder.loadQubit(q, zero), result, 0);
  builder.measure(builder.loadQubit(q, second), result, 1);
  return {result};
}

} // namespace mqt::bench
