/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <utility>

namespace mlir::mqt {

/// Returns whether two index values compute the same value, as CSE would find.
[[nodiscard]] bool sameIndexComputation(Value lhs, Value rhs);

/// Split an index into an SSA base (null for literals) and a constant offset.
[[nodiscard]] std::pair<Value, int64_t> splitRegisterIndex(Value index);

/// Linear terms in an index followed by its constant offset.
using RegisterIndex =
    std::pair<SmallVector<std::pair<Value, uint64_t>, 1>, uint64_t>;

/// Normalize indices against the same opaque SSA values within a register.
class RegisterIndices {
  SmallVector<Value, 2> symbols_;
  llvm::SmallDenseSet<RegisterIndex, 2> slots_;

public:
  [[nodiscard]] bool insert(Value index);
  void erase(Value index);
  [[nodiscard]] bool empty() const { return slots_.empty(); }
};

/// Unknown index relationships remain program preconditions.
[[nodiscard]] bool differentIndices(Value lhs, Value rhs);

/// Convert a floating-point or integer attribute to a double, if present.
[[nodiscard]] std::optional<double> attributeToDouble(Attribute attr);

/// Return the attribute of a direct constant-like value, or a null attribute.
[[nodiscard]] Attribute getLiteral(Value value);

/// Convert a direct constant-like value to a double.
///
/// Rewrite patterns use this check because the rewrite driver folds constant
/// expressions into literals. Queries that read IR without rewriting it use
/// valueToConstantDouble() instead.
[[nodiscard]] std::optional<double> valueToDouble(Value value);

/// Evaluate a constant SSA expression without changing the IR.
///
/// Requires single-result, region-free operations that are memory-effect-free
/// and speculatable with their constant operands. Supports deep expressions and
/// returns null at the first unknown operand or unsuccessful fold.
/// The cache holds an attribute on success and a null attribute on failure.
/// Discard the cache when the evaluated IR changes.
///
/// @param value SSA value to evaluate.
/// @param cache Evaluation results indexed by SSA value.
[[nodiscard]] Attribute valueToConstantAttr(Value value,
                                            DenseMap<Value, Attribute>& cache);

/// Evaluate a constant SSA expression without changing the IR, returning null
/// on failure.
[[nodiscard]] Attribute valueToConstantAttr(Value value);

/// Return the numeric value of a constant SSA expression, if available.
[[nodiscard]] std::optional<double> valueToConstantDouble(Value value);

} // namespace mlir::mqt
