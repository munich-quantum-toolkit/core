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

#include "mqt/Dialect/QIR/Utils/QIRProfile.h"

#include "mlir/IR/OwningOpRef.h"

namespace llvm {
class Module;
class SourceMgr;
} // namespace llvm

namespace mlir {
class MLIRContext;
class ModuleOp;

namespace qc {

/// Translate a QIR program with static qubits and Results to QC.
///
/// Read LLVM assembly or bitcode from the main buffer of @p sourceMgr. Lift the
/// branches of the entry point to structured control flow. Build QC in
/// @p context and report translation failures through its diagnostic engine.
/// Constant, null-terminated output labels name the classical registers.
/// Repeated names receive the first free suffix starting with `_1`.
/// If requested, set @p profile to the default profile for re-export.
[[nodiscard]] OwningOpRef<ModuleOp>
translateQIRToQC(llvm::SourceMgr& sourceMgr, MLIRContext* context,
                 QIRProfile* profile = nullptr);

/// Import the entry point of an in-memory LLVM module using the same QIR rules.
[[nodiscard]] OwningOpRef<ModuleOp>
translateQIRToQC(const llvm::Module& llvmModule, MLIRContext* context,
                 QIRProfile* profile = nullptr);

} // namespace qc
} // namespace mlir
