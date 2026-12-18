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

#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <cstddef>
#include <vector>

namespace mlir::qco {

/// Internal state for one gate visit. An optional initializer can consume the
/// complete wire origins before the first gate, including for empty circuits.
struct GateWalk {
  function_ref<LogicalResult(DDGate)> visit;
  const DDVisitOptions& options;
  function_ref<LogicalResult(ArrayRef<DDWireRoot>)> initialize;
  std::vector<DDWireRoot> roots;
  size_t steps = 0;
  bool interrupted = false;

  LogicalResult step(Operation* op);
  LogicalResult run(func::FuncOp func, const DDArgumentBindings& bindings);
};

} // namespace mlir::qco
