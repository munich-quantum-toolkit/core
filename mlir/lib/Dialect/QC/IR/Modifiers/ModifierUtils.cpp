/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "ModifierUtils.h"

#include "mqt/Dialect/QC/IR/QCOps.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/STLExtras.h"

namespace mlir::qc::detail {

LogicalResult verifyModifierBody(Operation* modifierOp, Block& body) {
  auto unitary = cast<UnitaryOpInterface>(modifierOp);
  if (!llvm::equal(body.getArgumentTypes(), unitary.getTargets().getTypes())) {
    return modifierOp->emitOpError("body argument types must match targets");
  }

  SetVector<Value> captures;
  getUsedValuesDefinedAbove(modifierOp->getRegions(), captures);
  if (llvm::any_of(captures, [](Value value) {
        return isa<QubitType>(value.getType());
      })) {
    return modifierOp->emitOpError(
        "body must not capture qubits from above; use only its aliased block "
        "arguments");
  }

  const auto hasNonUnitaryOperation =
      llvm::any_of(body.without_terminator(), [](Operation& operation) {
        if (isa<UnitaryOpInterface>(operation)) {
          return false;
        }
        const auto isQubit = [](Type type) { return isa<QubitType>(type); };
        return operation.getNumRegions() != 0 ||
               !isMemoryEffectFree(&operation) ||
               llvm::any_of(operation.getOperandTypes(), isQubit) ||
               llvm::any_of(operation.getResultTypes(), isQubit);
      });
  if (hasNonUnitaryOperation) {
    return modifierOp->emitOpError("body must contain only unitary operations "
                                   "and memory-effect-free classical "
                                   "operations without regions");
  }

  return success();
}

} // namespace mlir::qc::detail
