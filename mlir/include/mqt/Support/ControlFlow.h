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

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace mlir::mqt {

/// Find a block argument or result in a region branch's successor inputs.
inline std::optional<unsigned> getForwardedIndex(Value value,
                                                 ValueRange forwarded) {
  if (forwarded.empty()) {
    return std::nullopt;
  }
  // Loop arguments often follow an induction variable. Keep lookup constant
  // time for contiguous slices, but allow arbitrary successor inputs.
  const auto number = [](Value input) {
    if (auto result = dyn_cast<OpResult>(input)) {
      return result.getResultNumber();
    }
    return cast<BlockArgument>(input).getArgNumber();
  };
  auto index = number(value) - number(forwarded.front());
  if (index >= forwarded.size() || forwarded[index] != value) {
    auto found = llvm::find(forwarded, value);
    if (found == forwarded.end()) {
      return std::nullopt;
    }
    index = static_cast<unsigned>(found - forwarded.begin());
  }
  return index;
}

/// Return the block arguments and results reached by this operand.
///
/// Follow each edge separately because different branches can yield different
/// values for the same result.
inline SmallVector<Value> forwardedSuccessors(OpOperand& operand) {
  auto* user = operand.getOwner();
  if (auto branch = dyn_cast<BranchOpInterface>(user)) {
    if (auto arg =
            branch.getSuccessorBlockArgument(operand.getOperandNumber())) {
      return {*arg};
    }
    return {};
  }
  auto branch = dyn_cast<RegionBranchOpInterface>(user);
  auto point = RegionBranchPoint::parent();
  if (auto terminator = dyn_cast<RegionBranchTerminatorOpInterface>(user)) {
    branch = dyn_cast_or_null<RegionBranchOpInterface>(user->getParentOp());
    point = terminator;
  }
  if (!branch) {
    return {};
  }
  SmallVector<Value> values;
  SmallVector<RegionSuccessor> successors;
  branch.getSuccessorRegions(point, successors);
  for (auto dest : successors) {
    auto operands = branch.getSuccessorOperands(point, dest);
    if (operands.empty()) {
      continue;
    }
    const auto offset =
        operand.getOperandNumber() - operands.getBeginOperandIndex();
    if (offset < operands.size()) {
      values.push_back(branch.getSuccessorInputs(dest)[offset]);
    }
  }
  return values;
}

} // namespace mlir::mqt
