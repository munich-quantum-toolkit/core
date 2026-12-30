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
#include "CircuitUtils.h"
#include "Programs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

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
                              const VQEAnsatz& benchmark, Value angles) {
  const auto& options = benchmark.options();
  const auto size = static_cast<int64_t>(options.qubits);
  const auto stride = size * static_cast<int64_t>(options.rotationsPerQubit());
  const auto count = static_cast<int64_t>(benchmark.numParameters());
  auto zero = builder.indexConstant(0);
  auto width = builder.indexConstant(size);
  const auto rotate = [&](Value offset) {
    builder.scfFor(zero, width, 1, [&](Value iv) {
      auto qubit = builder.loadQubit(qubits, iv);
      auto first =
          builder.createOrFold<arith::AddIOp>(builder.getLoc(), iv, offset);
      const auto angle = [&](int64_t block) -> Value {
        Value index = first;
        if (block != 0) {
          index = arith::AddIOp::create(builder, first,
                                        builder.indexConstant(block * size));
        }
        if (isa<MemRefType>(angles.getType())) {
          return memref::LoadOp::create(builder, angles, index);
        }
        return tensor::ExtractOp::create(builder, angles, index);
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
  };
  rotate(zero);
  builder.scfFor(stride, count, stride, [&](Value offset) {
    entangle(builder, qubits, size, options.entanglement);
    rotate(offset);
  });
}

SmallVector<Value> vqeAnsatz(qc::QCProgramBuilder& builder,
                             const VQEAnsatz& benchmark) {
  const auto size = static_cast<int64_t>(benchmark.options().qubits);
  const auto count = static_cast<int64_t>(benchmark.numParameters());
  auto thetas = detail::addAngleInput(builder, "thetas", count);
  if (!thetas) {
    return {};
  }
  auto qubits = builder.allocQubitRegisterStorage(size, "qubits");
  auto result =
      builder.allocClassicalBitRegister(size, benchmark.output().name);
  detail::prepareVQEAnsatz(builder, qubits, benchmark, thetas);
  builder.measureQubitRegister(qubits, result, size);
  return {result};
}

} // namespace mqt::bench
