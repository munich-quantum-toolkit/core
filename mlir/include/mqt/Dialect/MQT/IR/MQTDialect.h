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
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringRef.h"

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

#include "mqt/Dialect/MQT/IR/MQTDialect.h.inc" // IWYU pragma: export

namespace mlir::mqt {
/// A program with this module attribute accepts arbitrary qubit inputs.
inline constexpr llvm::StringLiteral ARBITRARY_QUBIT_INPUTS_ATTR =
    "mqt.arbitrary_qubit_inputs";

/// Record the input requirement on the module shared by QC and QCO.
inline void markArbitraryQubitInputs(ModuleOp moduleOp) {
  moduleOp->setAttr(ARBITRARY_QUBIT_INPUTS_ATTR,
                    UnitAttr::get(moduleOp.getContext()));
}

/// Mark arbitrary inputs for this scope without clearing an outer restriction.
[[nodiscard]] inline auto scopedArbitraryQubitInputs(ModuleOp moduleOp,
                                                     bool enable = true) {
  const bool added = enable && !moduleOp->hasAttr(ARBITRARY_QUBIT_INPUTS_ATTR);
  if (added) {
    markArbitraryQubitInputs(moduleOp);
  }
  return llvm::scope_exit([moduleOp, added] {
    if (added) {
      moduleOp->removeAttr(ARBITRARY_QUBIT_INPUTS_ATTR);
    }
  });
}

/// Check the enclosing compilation scope, including nested pipelines.
[[nodiscard]] inline bool hasArbitraryQubitInputs(Operation* op) {
  for (; op != nullptr; op = op->getParentOp()) {
    if (isa<ModuleOp>(op) && op->hasAttr(ARBITRARY_QUBIT_INPUTS_ATTR)) {
      return true;
    }
  }
  return false;
}

/// Return whether an operation is the program entry point.
[[nodiscard]] inline bool isEntryPoint(Operation* operation) {
  return operation != nullptr &&
         operation->hasAttr(MQTDialect::EntryPointAttrHelper::getNameStr());
}

/// Mark an operation as the program entry point.
void setEntryPoint(Operation* operation);

/// Remove the program entry-point marker from an operation.
void removeEntryPoint(Operation* operation);

/// Return whether an operation defines a unitary function.
[[nodiscard]] inline bool isUnitaryFunction(Operation* operation) {
  return operation != nullptr &&
         operation->hasAttr(MQTDialect::UnitaryAttrHelper::getNameStr());
}

/// Mark a function as unitary.
void setUnitaryFunction(Operation* operation);

/// Return the program entry point, or null if the module has none.
[[nodiscard]] inline func::FuncOp getEntryPoint(ModuleOp moduleOp) {
  for (auto function : moduleOp.getOps<func::FuncOp>()) {
    if (isEntryPoint(function)) {
      return function;
    }
  }
  return nullptr;
}

/// Check that the entry function returns no quantum values.
[[nodiscard]] LogicalResult verifyEntryPointResults(func::FuncOp function);

/// Check dynamic quantum allocation placement.
///
/// An allocation in the entry block of the program entry point may live until
/// the program ends. Any other allocation must be released in the block that
/// allocates it. Modules without an entry point must not contain dynamic
/// quantum allocations. Nested modules have separate program scopes.
[[nodiscard]] LogicalResult verifyQuantumAllocations(ModuleOp moduleOp);

/// Check that every dynamic quantum allocation is in the entry block of the
/// program entry point.
///
/// This is stricter than `verifyQuantumAllocations` and serves consumers that
/// need all qubits allocated up front, such as mapping and QIR conversion.
/// Modules without an entry point must not contain dynamic quantum allocations.
[[nodiscard]] LogicalResult
verifyEntryBlockQuantumAllocations(ModuleOp moduleOp);

} // namespace mlir::mqt
