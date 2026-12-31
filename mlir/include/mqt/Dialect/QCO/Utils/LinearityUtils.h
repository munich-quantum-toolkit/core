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
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"

#include <utility>
#include <vector>

namespace mlir::qco {
class AllocOp;
class SinkOp;

/// Verify linear uses, static roots, and positional quantum state flow.
///
/// Requires ordinary MLIR verification first. Every linear QCO value has
/// exactly one use. Static indices are unique. In a module, static qubits
/// belong in the entry block of the `mqt.entry_point` function. Functions and
/// structured control flow return quantum arguments in order.
/// In SSA regions, an extracted slot stays unavailable until the qubit is
/// reinserted into its original slot.
/// Registers crossing function or structured region boundaries must be
/// complete. Checks recognize folded constants and linear index arithmetic.
/// Unresolved equality and disjointness remain program preconditions.
[[nodiscard]] LogicalResult verifyLinearity(Operation* root);

/// Verify linearity and retain the wire origins used for positional checks.
[[nodiscard]] LogicalResult verifyLinearity(Operation* root,
                                            DenseMap<Value, Value>& origins);

/// Collect quantum wire roots and verify positional quantum state flow.
///
/// Requires ordinary MLIR verification first. Checks register-slot ownership
/// under the index rules of @ref verifyLinearity. Region arguments remain local
/// roots; verified region results continue their corresponding inputs.
[[nodiscard]] LogicalResult collectWireOrigins(Operation* root,
                                               DenseMap<Value, Value>& origins);

/// Check that QCO allocations are released in their defining block.
///
/// Allocations in @p programEntry are exempt. Can run before the function
/// body has been structurally verified.
[[nodiscard]] LogicalResult
verifyScopedAllocations(func::FuncOp function, Block* programEntry = nullptr);

/// Find the sink of a linear allocation and whether the wire ends in zero.
[[nodiscard]] std::pair<SinkOp, bool> findScratchSink(AllocOp alloc);

/// Collect entry-block scalar allocations with a local sink.
[[nodiscard]] LogicalResult
collectScopedQubitReleases(func::FuncOp function,
                           SmallVectorImpl<std::pair<AllocOp, SinkOp>>& scopes);

/// Check tensor lifetimes while the IR remains unchanged.
class TensorLifetimeAnalysis {
public:
  /// Check that extracted slots are restored at calls and region exits.
  [[nodiscard]] bool isComplete(Value tensor);

private:
  // Store the result and each region argument in operand order.
  ArrayRef<Value> getContinuations(OpOperand& use);

  DenseMap<Operation*, std::vector<Value>> continuations_;
};
} // namespace mlir::qco
