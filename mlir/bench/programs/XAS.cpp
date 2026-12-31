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
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>
#include <numbers>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> xas(qc::QCProgramBuilder& builder, const XAS& benchmark) {
  const auto sites = static_cast<int64_t>(benchmark.options().sites);
  // Keep the imaginary probe first to match the result bit order.
  auto imag = builder.allocQubit();
  auto imagModes = builder.allocQubitRegisterStorage(sites, "imag_modes");
  auto real = builder.allocQubit();
  auto realModes = builder.allocQubitRegisterStorage(sites, "real_modes");
  auto result = builder.allocClassicalBitRegister(2, benchmark.output().name);

  builder.h(imag).h(real);
  detail::prepareModeRegisters(builder, {imagModes, realModes}, sites);
  if (benchmark.options().timeIndex != 0) {
    auto two = builder.floatConstant(2.);
    auto three = builder.floatConstant(3.);
    auto spacing = builder.floatConstant(2. * std::numbers::pi /
                                         static_cast<double>(sites));
    auto negativeTime = builder.floatConstant(
        -static_cast<double>(benchmark.options().timeIndex) * XAS::TIME_STEP);

    builder.scfFor(0, sites, 1, [&](Value k) {
      auto mode = detail::indexToDouble(builder, k);
      auto momentum = arith::MulFOp::create(builder, spacing, mode);
      auto hopping = arith::MulFOp::create(
          builder, two, math::CosOp::create(builder, momentum));
      auto energy = arith::SubFOp::create(builder, three, hopping);
      auto angle = arith::MulFOp::create(builder, negativeTime, energy);
      builder.cp(angle, imag, builder.loadQubit(imagModes, k));
      builder.cp(angle, real, builder.loadQubit(realModes, k));
    });
  }
  builder.sdg(imag).h(imag).h(real);
  builder.measure(imag, result, 0);
  builder.measure(real, result, 1);
  return {result};
}

} // namespace mqt::bench
