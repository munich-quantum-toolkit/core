/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Dialect/QCO/Transforms/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/ValueRange.h"

#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <memory>
#include <optional>

namespace mlir {
class RewriterBase;
namespace func {
class FuncOp;
} // namespace func
} // namespace mlir

namespace mlir::qco {

/// Share local qubits across calls, branches and loops.
///
/// Append scratch allocations after the original program inputs. If the
/// target cannot reset a qubit, keep dirty entry-block lifetimes separate.
void hoistScratchQubits(func::FuncOp entry,
                        llvm::SmallVectorImpl<Operation*>& roots,
                        bool allowEntryReset);

/// Carry extra wires through all paths of a QCO branch or SCF loop.
Operation* extendControlFlow(Operation* op, ValueRange addons,
                             RewriterBase& rewriter);

/// Costs of a complete route before native synthesis, including layout
/// reconciliation at branches and loops.
struct RouteEstimate {
  size_t twoQubitGates;
  size_t twoQubitDepth;
  size_t swaps;
  // Allow for one SWAP fusing differently on each side of a comparison.
  size_t fusionMargin;
  llvm::SmallVector<OwningOpRef<ModuleOp>, 0> alternatives;
};

/// Report the winning estimate when available. The output must outlive
/// the module pass.
[[nodiscard]] std::unique_ptr<Pass>
createMappingPass(const MappingPassOptions& options,
                  std::optional<RouteEstimate>& estimate);

} // namespace mlir::qco
