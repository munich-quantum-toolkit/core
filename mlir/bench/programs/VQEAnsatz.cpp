/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/VQEAnsatz.hpp"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

SmallVector<Value> vqeAnsatz(qc::QCProgramBuilder& builder,
                             const VQEAnsatz& benchmark) {
  const auto size = static_cast<int64_t>(benchmark.options().qubits);
  const auto count = static_cast<int64_t>(benchmark.numParameters());
  auto thetas = detail::angleInput(builder, "thetas", count);
  auto qubits = builder.allocQubitRegisterStorage(size, "qubits");
  auto result =
      builder.allocClassicalBitRegister(size, benchmark.output().name);
  auto zero = builder.indexConstant(0);
  builder.scfFor(0, count, size, [&](Value offset) {
    auto entangle =
        arith::CmpIOp::create(builder, arith::CmpIPredicate::ne, offset, zero);
    builder.scfIf(entangle,
                  [&] { detail::applyCNOTChain(builder, qubits, size); });
    builder.scfFor(0, size, 1, [&](Value iv) {
      auto index = arith::AddIOp::create(builder, offset, iv);
      auto theta =
          tensor::ExtractOp::create(builder, thetas, ValueRange{index});
      builder.ry(theta, builder.loadQubit(qubits, iv));
    });
  });
  builder.measureQubitRegister(qubits, result, size);
  return {result};
}

} // namespace mqt::bench
