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

#include <cstddef>
#include <stop_token>

namespace mlir::zx {

/// Lower a coherent QCO function to an owning ZX diagram in the same context.
///
/// The function must have one block and return its scalar qubit arguments
/// in order. Direct, nonrecursive calls and constant-bound scf.for loops
/// can pass qubits and f64 angles. Calls require a verified enclosing module.
/// Conversion visits at most 1,000,000 blocks and operations in total, with
/// at most 64 active calls including the entry function.
///
/// Named f64 arguments denote real parameters, identified by mqt.input_id
/// when present and otherwise by mqt.input_name. The prefix `mqt:` is
/// reserved for encoded IDs. Literals denote their exact binary64 values.
/// Addition, subtraction, negation and scaling by integer literals have
/// ideal real semantics, without intermediate floating-point rounding.
///
/// Leaves the function unchanged. Emits a diagnostic and returns null for
/// invalid IR, unsupported operations, overflow or exhausted visit limits.
[[nodiscard]] OwningOpRef<DiagramOp> convertToZX(func::FuncOp function);

namespace detail {
/// Wire positions for a verified circuit.
struct CircuitWires {
  const DenseMap<Value, Value>& origins;
  DenseMap<Value, unsigned> positions{};
  // Only program inputs have open ports. Outputs list all physical wires
  // in logical order, with workspace last.
  SmallVector<unsigned> inputs{};
  SmallVector<unsigned> outputs{};

  bool hasWorkspace() const { return inputs.size() != outputs.size(); }

  Value origin(Value value) const {
    auto root = origins.lookup(value);
    return root ? root : value;
  }
};

/// Expansion budget for one side of a comparison.
struct Lowering {
  size_t maxSteps = 1'000'000;
  size_t maxCallDepth = 64;
  std::stop_token stop{};
  bool interrupted = false;

  /// Validate a scalar function and lower its circuit.
  [[nodiscard]] OwningOpRef<DiagramOp> lower(func::FuncOp function);
  /// Lower an already verified function with resolved logical boundaries.
  [[nodiscard]] OwningOpRef<DiagramOp> lower(func::FuncOp function,
                                             CircuitWires& wires);
};
} // namespace detail
} // namespace mlir::zx
