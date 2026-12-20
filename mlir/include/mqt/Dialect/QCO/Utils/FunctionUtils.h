/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>

namespace mlir::qco {
/// Compute lengths of split and joined registers before or after conversion
/// to references. A caller supplies the lengths of borrowed arguments.
struct RegisterLengths {
  DenseMap<Value, Value> lengths;
  DenseMap<Value, Value> origins;
  [[nodiscard]] Value source(Value v) const {
    auto root = origins.lookup(v);
    return root ? root : v;
  }
  [[nodiscard]] Value
  length(OpBuilder& builder, Value reg, Location loc,
         function_ref<Value(BlockArgument)> borrowed = nullptr);
};

/// Positions of scalar qubits and qubit tensors in argument order.
[[nodiscard]] SmallVector<unsigned> getQuantumArgumentIndices(TypeRange types);

/// Quantum arguments continue in matching trailing results, in order.
///
/// A malformed signature can still contain individual matching positions.
struct BorrowedQubits {
  struct Pair {
    unsigned argument;
    unsigned result;
  };
  SmallVector<Pair> pairs;
  size_t count;

  BorrowedQubits(TypeRange inputs, TypeRange outputs);
  [[nodiscard]] bool complete() const { return pairs.size() == count; }
};

/// Values forwarded by a block terminator, excluding an SCF condition
/// predicate.
[[nodiscard]] OperandRange getYieldedValues(Block& block);

/// Return the quantum argument continued by @p value.
///
/// QCO functions return one trailing value for every scalar qubit or register
/// argument, in argument order. Generic calls are followed only through that
/// ABI.
[[nodiscard]] FailureOr<unsigned> traceQubitArgument(func::FuncOp function,
                                                     Value value);

/// Return the quantum block argument continued by @p value.
[[nodiscard]] FailureOr<unsigned> traceQubitArgument(Block& block, Value value);
} // namespace mlir::qco
