/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/BlockEncoding.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "PauliString.h"
#include "Programs.h"

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>
#include <numbers>

namespace mqt::bench {

using namespace mlir;

void detail::applyBlockEncoding(qc::QCProgramBuilder& builder, Value ancilla,
                                Value data, int64_t size) {
  constexpr auto angle = std::numbers::pi / 3.;
  builder.ry(angle, ancilla);
  applyControlledXString(builder, ancilla, data, size);
  builder.ry(-angle, ancilla);
}

SmallVector<Value> blockEncoding(qc::QCProgramBuilder& builder,
                                 const BlockEncoding& benchmark) {
  auto ancilla = builder.allocQubit();
  const auto size = static_cast<int64_t>(benchmark.options().dataQubits);
  auto data = builder.allocQubitRegisterStorage(size, "data");
  auto first = builder.loadQubit(data, builder.indexConstant(0));
  auto result = builder.allocClassicalBitRegister(
      static_cast<int64_t>(benchmark.output().width), benchmark.output().name);

  detail::applyBlockEncoding(builder, ancilla, data, size);

  auto failure = builder.measure(ancilla, result, 1);
  builder.scfIf(failure, [&] { builder.z(first); });
  detail::measureXParity(builder, data, size, first, result);
  return {result};
}

} // namespace mqt::bench
