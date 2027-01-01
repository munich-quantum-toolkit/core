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

#include "mqt/Dialect/QCO/Utils/VerificationTypes.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>

namespace mlir::zx {

/// Lower a coherent QCO function to an owning ZX diagram in the same context.
///
/// The function must have one block and return its scalar qubit arguments
/// in order. Direct nonrecursive calls, counted scf.for loops and qco.if
/// branches can yield qubits, registers, integers, indices and f64 angles.
/// Loop bounds, steps and branch conditions must resolve during the visit.
/// Calls require a verified enclosing module.
/// Conversion visits at most 1,000,000 blocks and operations in total, with
/// at most 64 active calls including the entry function. The same depth
/// limit applies to nested gate modifiers. Named gates support controls,
/// adjoints and literal integer powers.
///
/// Named f64 arguments denote real parameters, identified by mqt.input_id
/// when present and otherwise by mqt.input_name. The prefix `mqt:` is
/// reserved for encoded IDs. Literals denote their exact binary64 values.
/// Addition, subtraction, negation and scaling by integer literals have
/// ideal real semantics, without intermediate floating-point rounding.
/// Reduced angles atan(tan(x)), division by two or four and scaling by
/// ±1/2 require a representable result modulo 4π at each gate or 2π at
/// each global phase. Constant fractions that fit the exact offset can also
/// be used directly. Concrete casts and nonlinear operations use MLIR
/// constant folding with each input rounded once to the nearest finite f64.
/// Dense table accesses require in-bounds indices.
///
/// Leaves the function unchanged. Emits a diagnostic and returns null for
/// invalid IR, unsupported operations, overflow or exhausted visit limits.
[[nodiscard]] OwningOpRef<DiagramOp> convertToZX(func::FuncOp function);

namespace detail {
/// Wire positions for a verified circuit.
struct CircuitWires {
  const DenseMap<Value, Value>& origins;
  DenseMap<Value, unsigned> positions{};
  // Inputs map program indices to physical wires. Outputs map physical
  // wires back to logical indices, with ancillas last.
  SmallVector<unsigned> inputs{};
  SmallVector<unsigned> outputs{};
  bool hasAncillas() const { return inputs.size() != outputs.size(); }

  Value origin(Value value) const { return origins.lookup_or(value, value); }
};

/// Visit a terminal measurement or register operation with its wire or index.
using ReadoutVisitor = function_ref<LogicalResult(Operation&, int64_t)>;

/// Input domain and expansion budget for a comparison.
struct Lowering {
  qco::VerificationLimits limits{};
  llvm::SmallBitVector zeroInputs{};
  bool interrupted = false;
  /// Bound phase rounding independently in each circuit.
  double maxError = 0.;
  double error = 0.;

  /// Lower an already verified function with resolved logical boundaries.
  /// Transpose for readout only when all program inputs are free.
  [[nodiscard]] OwningOpRef<DiagramOp> lower(func::FuncOp function,
                                             CircuitWires& wires,
                                             ReadoutVisitor readout = nullptr);
};
} // namespace detail
} // namespace mlir::zx
