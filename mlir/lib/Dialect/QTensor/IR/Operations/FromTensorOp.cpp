/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OperationSupport.h"

#include <cassert>
#include <cstdint>

using namespace mlir;
using namespace mlir::qtensor;

void FromElementsOp::build(OpBuilder& builder, OperationState& result,
                           ValueRange elements) {
  assert(!elements.empty() && "Expected at least one element");
  auto resultType = RankedTensorType::get(
      {static_cast<int64_t>(elements.size())}, elements.front().getType());
  build(builder, result, resultType, elements);
}

LogicalResult FromElementsOp::verify() {
  auto type = getResult().getType();
  if (type.hasStaticShape() &&
      type.getNumElements() != static_cast<int64_t>(getElements().size())) {
    return emitOpError("expected one qubit per tensor element");
  }
  return success();
}
