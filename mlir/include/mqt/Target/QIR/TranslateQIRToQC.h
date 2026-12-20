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

#include "mlir/IR/OwningOpRef.h"

namespace llvm {
class SourceMgr;
}

namespace mlir {
class MLIRContext;
class ModuleOp;

namespace qc {

/// Translate a QIR program with static qubits and Results to QC.
///
/// Read LLVM assembly or bitcode from the main buffer of @p sourceMgr. Lift the
/// branches of the entry point to structured control flow. Build QC in
/// @p context and report translation failures through its diagnostic engine.
[[nodiscard]] OwningOpRef<ModuleOp> translateQIRToQC(llvm::SourceMgr& sourceMgr,
                                                     MLIRContext* context);

} // namespace qc
} // namespace mlir
