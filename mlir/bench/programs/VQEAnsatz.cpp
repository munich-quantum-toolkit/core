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
#include "VQEUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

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

void detail::prepareVQEAnsatz(qc::QCProgramBuilder& builder, Value qubits,
                              const VQEAnsatz& benchmark,
                              const function_ref<Value(Value)>& readAngle) {
  const auto& options = benchmark.options();
  const auto size = static_cast<int64_t>(options.qubits);
  const auto stride = size * static_cast<int64_t>(options.rotationsPerQubit());
  const auto count = static_cast<int64_t>(benchmark.numParameters());
  auto zero = builder.indexConstant(0);
  auto width = builder.indexConstant(size);
  builder.scfFor(zero, count, stride, [&](Value offset) {
    auto afterFirst =
        arith::CmpIOp::create(builder, arith::CmpIPredicate::ne, offset, zero);
    builder.scfIf(afterFirst, [&] {
      entangle(builder, qubits, size, options.entanglement);
    });
    builder.scfFor(zero, width, 1, [&](Value iv) {
      auto qubit = builder.loadQubit(qubits, iv);
      auto first = arith::AddIOp::create(builder, offset, iv);
      const auto angle = [&](int64_t block) {
        Value index = first;
        if (block != 0) {
          index = arith::AddIOp::create(builder, first,
                                        builder.indexConstant(block * size));
        }
        return readAngle(index);
      };
      switch (options.rotation) {
      case VQERotation::RY:
        builder.ry(angle(0), qubit);
        break;
      case VQERotation::RX:
        builder.rx(angle(0), qubit);
        break;
      case VQERotation::RYRZ:
        builder.ry(angle(0), qubit);
        builder.rz(angle(1), qubit);
        break;
      case VQERotation::RZRYRZ:
        builder.rz(angle(0), qubit);
        builder.ry(angle(1), qubit);
        builder.rz(angle(2), qubit);
        break;
      }
    });
  });
}

SmallVector<Value> vqeAnsatz(qc::QCProgramBuilder& builder,
                             const VQEAnsatz& benchmark) {
  const auto& options = benchmark.options();
  const auto size = static_cast<int64_t>(options.qubits);
  const auto count = static_cast<int64_t>(benchmark.numParameters());
  auto thetas = detail::addAngleInput(builder, "thetas", count);
  if (!thetas) {
    return {};
  }
  auto qubits = builder.allocQubitRegisterStorage(size, "qubits");
  auto result =
      builder.allocClassicalBitRegister(size, benchmark.output().name);
  detail::prepareVQEAnsatz(builder, qubits, benchmark, [&](Value index) {
    return tensor::ExtractOp::create(builder, thetas, index);
  });
  builder.measureQubitRegister(qubits, result, size);
  return {result};
}

} // namespace mqt::bench
