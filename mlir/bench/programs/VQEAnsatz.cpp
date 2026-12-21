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

#include "AngleInput.h"
#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <cstdint>

namespace mqt::bench {

using namespace mlir;

static void entangle(qc::QCProgramBuilder& builder, Value qubits, int64_t size,
                     VQEEntanglement pattern) {
  if (size == 1) {
    return;
  }
  auto one = builder.indexConstant(1);
  auto last = builder.indexConstant(size - 1);
  const auto cx = [&](Value control, Value target) {
    builder.cx(builder.loadQubit(qubits, control),
               builder.loadQubit(qubits, target));
  };
  const auto adjacent = [&](Value control) {
    cx(control, arith::AddIOp::create(builder, control, one));
  };
  switch (pattern) {
  case VQEEntanglement::Circular:
    if (size > 2) {
      cx(last, builder.indexConstant(0));
    }
    [[fallthrough]];
  case VQEEntanglement::Linear:
    builder.scfFor(0, last, one, adjacent);
    break;
  case VQEEntanglement::ReverseLinear:
    builder.scfFor(one, size, one, [&](Value i) {
      adjacent(arith::SubIOp::create(builder, last, i));
    });
    break;
  case VQEEntanglement::Pairwise:
    builder.scfFor(0, last, 2, adjacent);
    builder.scfFor(1, last, 2, adjacent);
    break;
  case VQEEntanglement::Full:
    builder.scfFor(0, last, one, [&](Value control) {
      auto next = arith::AddIOp::create(builder, control, one);
      builder.scfFor(next.getResult(), size, one,
                     [&](Value target) { cx(control, target); });
    });
    break;
  }
}

SmallVector<Value> vqeAnsatz(qc::QCProgramBuilder& builder,
                             const VQEAnsatz& benchmark) {
  const auto& options = benchmark.options();
  const auto size = static_cast<int64_t>(options.qubits);
  const auto axes = options.rotationAxes();
  const auto stride = size * static_cast<int64_t>(axes.size());
  const auto count = static_cast<int64_t>(benchmark.numParameters());
  const detail::AngleInput thetas(builder, "thetas", count);
  auto qubits = builder.allocQubitRegisterStorage(size, "qubits");
  auto result =
      builder.allocClassicalBitRegister(size, benchmark.output().name);
  auto zero = builder.indexConstant(0);
  auto width = builder.indexConstant(size);
  builder.scfFor(0, count, stride, [&](Value offset) {
    auto afterFirst =
        arith::CmpIOp::create(builder, arith::CmpIPredicate::ne, offset, zero);
    builder.scfIf(afterFirst, [&] {
      entangle(builder, qubits, size, options.entanglement);
    });
    builder.scfFor(0, size, 1, [&](Value iv) {
      auto qubit = builder.loadQubit(qubits, iv);
      auto index = arith::AddIOp::create(builder, offset, iv);
      for (const char axis : axes) {
        auto angle = thetas[index];
        switch (axis) {
        case 'x':
          builder.rx(angle, qubit);
          break;
        case 'y':
          builder.ry(angle, qubit);
          break;
        case 'z':
          builder.rz(angle, qubit);
          break;
        default:
          llvm_unreachable("unknown VQE rotation axis");
        }
        index = arith::AddIOp::create(builder, index, width);
      }
    });
  });
  builder.measureQubitRegister(qubits, result, size);
  return {result};
}

} // namespace mqt::bench
