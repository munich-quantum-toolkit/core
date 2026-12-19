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
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace dd {
class WorkerBudget;
} // namespace dd

namespace mlir::qco {

/// Shared worker slots for DD sampling and verification.
dd::WorkerBudget& workerBudget();

/// A returned Boolean or register element with a concrete terminal source.
struct DDReadoutBit {
  size_t resultIndex;
  size_t bitIndex;
  /// Absent for a scalar, empty for an unnamed register.
  std::optional<StringRef> name;
  std::optional<dd::Qubit> wire;
  std::optional<bool> constant;
};

using ReadoutVisitor = function_ref<LogicalResult(Operation&, int64_t)>;

/// Resolve terminal measurements and register writes during a symbolic walk.
LogicalResult resolveReadout(func::FuncOp func,
                             SmallVectorImpl<DDReadoutBit>& outputs,
                             function_ref<LogicalResult(ReadoutVisitor)> walk);

/// Internal state for one gate visit. An optional initializer can consume the
/// complete wire origins before the first gate, including for empty circuits.
struct GateWalk {
  function_ref<LogicalResult(DDGate)> visit;
  const DDVisitOptions& options;
  function_ref<LogicalResult(ArrayRef<DDWireRoot>)> initialize;
  std::vector<DDWireRoot> roots;
  size_t steps = 0;
  bool interrupted = false;
  /// Opt into terminal readout and receive the returned classical bits.
  SmallVectorImpl<DDReadoutBit>* readout = nullptr;

  LogicalResult step(Operation* op);
  LogicalResult run(func::FuncOp func, const DDArgumentBindings& bindings);
};

/// Resolve wire positions for a coherent or terminal-readout execution.
FailureOr<DDWireLayout> resolveDDWireLayout(func::FuncOp func,
                                            ArrayRef<DDWireRoot> roots,
                                            bool terminalReadout);

} // namespace mlir::qco
