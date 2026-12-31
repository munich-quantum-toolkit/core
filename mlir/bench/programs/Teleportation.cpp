/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Teleportation.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> teleportation(qc::QCProgramBuilder& builder,
                                 const Teleportation& benchmark) {
  auto reference = builder.allocQubit();
  auto message = builder.allocQubit();
  auto alice = builder.allocQubit();
  auto bob = builder.allocQubit();
  auto result = builder.allocClassicalBitRegister(
      static_cast<int64_t>(benchmark.output().width), benchmark.output().name);

  builder.h(reference).cx(reference, message);
  builder.h(alice).cx(alice, bob);

  builder.cx(message, alice).h(message);

  auto messageMeasurement = builder.measure(message);
  auto aliceMeasurement = builder.measure(alice);
  builder.scfIf(aliceMeasurement, [&] { builder.x(bob); });
  builder.scfIf(messageMeasurement, [&] { builder.z(bob); });

  // Undo the Bell preparation on the reference and Bob's output.
  builder.cx(reference, bob).h(reference);
  auto phaseFlip = builder.measure(reference);
  auto bitFlip = builder.measure(bob);
  auto failed = arith::OrIOp::create(builder, phaseFlip, bitFlip);
  builder.storeClassicalBit(failed, result, 0);
  return {result};
}

} // namespace mqt::bench
