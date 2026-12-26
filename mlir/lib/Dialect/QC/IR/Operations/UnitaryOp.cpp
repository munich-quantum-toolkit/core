/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/DenseUnitary.h"
#include "mqt/Dialect/QC/IR/QCOps.h"

#include "mlir/Support/LogicalResult.h"

using namespace mlir;
using namespace mlir::qc;

LogicalResult UnitaryOp::verify() {
  return mqt::verifyDenseUnitaryMatrix(getOperation(), getMatrix(),
                                       getQubits());
}
