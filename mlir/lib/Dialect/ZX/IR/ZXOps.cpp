/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/ZX/IR/ZXOps.h"

#include "mqt/Dialect/ZX/IR/ZXDialect.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectImplementation.h" // IWYU pragma: keep
#include "mlir/IR/OpImplementation.h"      // IWYU pragma: keep
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h" // IWYU pragma: keep

#include <cstdint>

using namespace mlir;
using namespace mlir::zx;

#include "mqt/Dialect/ZX/IR/ZXOpsDialect.cpp.inc"

void ZXDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "mqt/Dialect/ZX/IR/ZXOpsTypes.cpp.inc"

      >();

  addOperations<
#define GET_OP_LIST
#include "mqt/Dialect/ZX/IR/ZXOps.cpp.inc"

      >();
}

#define GET_TYPEDEF_CLASSES
#include "mqt/Dialect/ZX/IR/ZXOpsTypes.cpp.inc"

LogicalResult DiagramOp::verifyRegions() {
  llvm::SmallDenseSet<StringRef> parameterIds;
  for (auto id : getSignature().getAsRange<StringAttr>()) {
    if (id.getValue().empty() || !parameterIds.insert(id.getValue()).second) {
      return emitOpError("parameter IDs must be nonempty and unique");
    }
  }

  const auto phaseSize = getSignature().size() + 1;
  if (getScalarPhase().size() != phaseSize) {
    return emitOpError("scalar phase size must match the parameter signature");
  }
  SmallVector<int64_t> inputs;
  SmallVector<int64_t> outputs;
  for (auto& op : getBody().getOps()) {
    if (isa<EdgeOp>(op)) {
      continue;
    }
    if (auto spider = dyn_cast<SpiderOp>(op)) {
      if (spider.getPhase().size() != phaseSize) {
        return spider.emitOpError(
            "phase size must match the parameter signature");
      }
      continue;
    }
    if (auto input = dyn_cast<InputOp>(op)) {
      inputs.push_back(input.getIndexAttr().getInt());
    } else if (auto output = dyn_cast<OutputOp>(op)) {
      outputs.push_back(output.getIndexAttr().getInt());
    } else {
      return op.emitOpError("is not permitted in a ZX diagram");
    }
    if (!op.getResult(0).hasOneUse()) {
      return op.emitOpError("must be incident to exactly one wire");
    }
  }
  if (!isPermutationVector(inputs) || !isPermutationVector(outputs)) {
    return emitOpError(
        "expected distinct, consecutive indices from zero on each boundary");
  }
  return success();
}

#define GET_OP_CLASSES
#include "mqt/Dialect/ZX/IR/ZXOps.cpp.inc"
