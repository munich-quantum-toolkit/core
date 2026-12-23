/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/MBQC.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <numbers>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> mbqc(qc::QCProgramBuilder& builder, const MBQC& benchmark) {
  auto cluster = builder.allocQubitRegister(5, "cluster");
  auto result = builder.allocClassicalBitRegister(
      static_cast<int64_t>(benchmark.output().width), benchmark.output().name);

  for (auto qubit : cluster.qubits) {
    builder.h(qubit);
  }
  builder.s(cluster[0]);
  for (size_t i = 1; i < cluster.qubits.size(); ++i) {
    builder.cz(cluster[i - 1], cluster[i]);
  }

  // Raussendorf, Browne, and Briegel, Procedure 2. Measuring in B(φ)
  // requires Rz(-φ) before the X measurement.
  const auto measureAdaptively = [&](Value qubit, double angle, Value flip) {
    auto rotation =
        arith::SelectOp::create(builder, flip, builder.floatConstant(-angle),
                                builder.floatConstant(angle));
    builder.rz(rotation, qubit);
    builder.h(qubit);
    return builder.measure(qubit);
  };

  builder.h(cluster[0]);
  auto s1 = builder.measure(cluster[0]);
  auto s2 = measureAdaptively(cluster[1], std::numbers::pi / 4., s1);
  auto s3 = measureAdaptively(cluster[2], std::numbers::pi / 3., s2);
  auto zCorrection = arith::XOrIOp::create(builder, s1, s3);
  auto s4 = measureAdaptively(cluster[3], std::numbers::pi / 6., zCorrection);
  auto xCorrection = arith::XOrIOp::create(builder, s2, s4);

  auto output = cluster[4];
  builder.scfIf(xCorrection, [&] { builder.x(output); });
  builder.scfIf(zCorrection, [&] { builder.z(output); });

  // Undo the target rotation and the preparation.
  builder.rx(-std::numbers::pi / 6., output);
  builder.rz(-std::numbers::pi / 3., output);
  builder.rx(-std::numbers::pi / 4., output);
  builder.sdg(output);
  builder.h(output);
  builder.measure(output, result, 0);
  return {result};
}

} // namespace mqt::bench
