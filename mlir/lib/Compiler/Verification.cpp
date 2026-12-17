/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Verification.h"

#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/Verification.h"

#include "mlir/Support/LogicalResult.h"

namespace mlir {
FailureOr<qco::VerificationResult>
verify(const QCOProgram& left, const QCOProgram& right,
       const qco::VerificationOptions& options) {
  if (!left.isValid() || !right.isValid()) {
    return failure();
  }
  return qco::verify(mqt::getEntryPoint(left.module()),
                     mqt::getEntryPoint(right.module()), options);
}
} // namespace mlir
