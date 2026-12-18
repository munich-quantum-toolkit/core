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

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/AnalysisManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <cstdint>

namespace mlir::qco {

/// Visit nonrecursive private helpers after their callees.
LogicalResult
visitPrivateHelpers(const CallGraph& graph,
                    function_ref<LogicalResult(func::FuncOp)> visit);

/// Remove scalar qubits a private helper returns unchanged.
void dropForwardedQubits(func::FuncOp function, AnalysisManager analyses);

/// Only storage-free circuits can be scheduled as atomic calls.
enum class CircuitKind : uint8_t { Unsupported, StorageFree, LocalStorage };

[[nodiscard]] CircuitKind
classifyCircuit(func::FuncOp function, const DenseSet<StringAttr>& storageFree,
                bool allowRegisters);

/// Schedule a circuit with local storage and reuse its released qubits.
void scheduleReuse(Block& block);

} // namespace mlir::qco
