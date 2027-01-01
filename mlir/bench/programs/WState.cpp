/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/WState.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "CircuitUtils.h"
#include "Programs.h"

#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> wState(qc::QCProgramBuilder& b, const WState& benchmark) {
  const auto size = static_cast<int64_t>(benchmark.options().qubits);
  auto q = b.allocQubitRegisterStorage(size, "q");
  auto result = b.allocClassicalBitRegister(size, benchmark.output().name);
  detail::prepareWStates(b, q, size);
  b.measureQubitRegister(q, result, size);
  return {result};
}

} // namespace mqt::bench
