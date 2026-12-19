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

#include "mqt/Dialect/ZX/IR/ZXOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::zx {

/// Lower a coherent QCO function to an owning ZX diagram in the same context.
///
/// The single block must return exactly its scalar qubit arguments in order.
/// Named f64 arguments denote real parameters, identified by mqt.input_id
/// when present and otherwise by mqt.input_name. The prefix `mqt:` is
/// reserved for encoded IDs. Literals denote their exact binary64 values.
/// Addition, subtraction, negation and scaling by integer literals have
/// ideal real semantics, without intermediate floating-point rounding.
///
/// Leaves the function unchanged. Emits a diagnostic and returns null for
/// invalid IR, unsupported operations or unrepresentable phase coefficients.
[[nodiscard]] OwningOpRef<DiagramOp> convertToZX(func::FuncOp function);

namespace detail {
/// Wire positions for a verified straight-line circuit.
struct CircuitWires {
  const DenseMap<Value, Value>& origins;
  DenseMap<Value, unsigned> positions{};
  SmallVector<unsigned> inputs{};
  SmallVector<unsigned> outputs{};

  Value origin(Value value) const {
    auto root = origins.lookup(value);
    return root ? root : value;
  }
};

/// Lower an already verified function with resolved logical boundaries.
[[nodiscard]] OwningOpRef<DiagramOp> lowerCircuit(func::FuncOp function,
                                                  const CircuitWires& wires);
} // namespace detail
} // namespace mlir::zx
