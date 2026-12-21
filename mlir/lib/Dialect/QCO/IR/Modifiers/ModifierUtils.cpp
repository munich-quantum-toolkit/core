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

#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVectorExtras.h"

namespace mlir::qco::detail {

/// Follow unitary ties only after nested operations have been verified.
static bool hasPositionalBodyYields(Block& body) {
  // A valid modifier cannot permute fewer than two wires.
  if (body.getNumArguments() < 2) {
    return true;
  }

  for (auto [argument, yielded] : llvm::zip_equal(
           body.getArguments(), body.getTerminator()->getOperands())) {
    Value origin = yielded;
    Operation* previous = body.getTerminator();
    while (origin != argument) {
      auto unitary = origin.getDefiningOp<UnitaryOpInterface>();
      // SSA dominance is checked after operation verification.
      if (!unitary || unitary->getBlock() != &body ||
          !unitary->isBeforeInBlock(previous)) {
        return false;
      }
      previous = unitary;
      origin = unitary.getInputForOutput(origin);
    }
  }
  return true;
}

LogicalResult verifyModifierBody(Operation* modifierOp, Block& body) {
  auto unitary = cast<UnitaryOpInterface>(modifierOp);
  if (!llvm::equal(body.getArgumentTypes(),
                   unitary.getInputTargets().getTypes())) {
    return modifierOp->emitOpError("body argument types must match targets");
  }
  if (!llvm::equal(body.getTerminator()->getOperandTypes(),
                   body.getArgumentTypes())) {
    return modifierOp->emitOpError("yield types must match body arguments");
  }

  if (!llvm::all_of(
          body.without_terminator(),
          mqt::isUnitaryBodyOperation<UnitaryOpInterface, QubitType>)) {
    return modifierOp->emitOpError("body must contain only unitary operations "
                                   "and memory-effect-free classical "
                                   "operations without regions");
  }

  if (!hasPositionalBodyYields(body)) {
    return modifierOp->emitOpError(
        "yielded qubits must continue body arguments positionally");
  }

  SmallPtrSet<Value, 4> uniqueQubits;
  for (auto qubit : unitary.getInputQubits()) {
    if (!uniqueQubits.insert(qubit).second) {
      return modifierOp->emitOpError("duplicate qubit found");
    }
  }
  return success();
}

void PatternOps::replacePermutedGate(UnitaryOpInterface original,
                                     UnitaryOpInterface replacement,
                                     RewriterBase& rewriter) {
  llvm::SmallDenseMap<Value, Value, 4> outputs;
  for (auto [input, output] : llvm::zip_equal(replacement.getInputQubits(),
                                              replacement.getOutputQubits())) {
    outputs.try_emplace(input, output);
  }
  rewriter.replaceOp(original, llvm::map_to_vector(original.getInputQubits(),
                                                   [&](Value input) {
                                                     return outputs.at(input);
                                                   }));
}

} // namespace mlir::qco::detail
