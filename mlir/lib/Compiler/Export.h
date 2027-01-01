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

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"

#include <cstddef>
#include <vector>

namespace llvm {
class ThreadPoolTaskGroup;
} // namespace llvm

namespace mlir {
class OpPassManager;
struct ResultLayout;

// A reusable pipeline has no input yet and must handle every operation.
template <typename... Ops> bool mayContain(ModuleOp input) {
  const auto find = [](Operation* op) {
    return isa<Ops...>(op) ? WalkResult::interrupt() : WalkResult::advance();
  };
  return !input || input.walk(find).wasInterrupted();
}

/// Label allocated program qubits before untargeted optimization removes idle
/// wires.
[[nodiscard]] LogicalResult recordSourceQubitLayout(ModuleOp moduleOp,
                                                    size_t maxQubits);

/// Compile for export. The caller joins cleanup before releasing the IR
/// context.
void addExportCompilation(OpPassManager& pm, const CompilationOptions& options,
                          llvm::ThreadPoolTaskGroup* cleanup);

/// Check whether device compilation needs only gates and qubit storage.
[[nodiscard]] bool isFlatDeviceCircuit(ModuleOp moduleOp,
                                       const CompilerTarget& target);

/// Prepare native QC for an output format and keep it in QC.
///
/// Inline and unroll what the format cannot express. Discard the entry
/// point's global phase for OpenQASM 2, IQM JSON, or when requested.
void populateExportPreparationPipeline(OpPassManager& pm, ProgramFormat output,
                                       bool dropEntryPhase,
                                       MLIRContext& context);

/// Emit IQM JSON from placed QC. With a layout, record how to reconstruct
/// output bits from measurements. Otherwise the measurements themselves must
/// produce the requested bits in order.
[[nodiscard]] FailureOr<IQMJSONProgram>
exportIQMJSON(ModuleOp moduleOp, const CompilerTarget& target,
              ResultLayout* layout = nullptr,
              std::vector<CompilerTarget::Coupling>* requiredRoutes = nullptr);

/// Lower prepared native QC and wrap or emit it in the selected format.
/// Binary sampling may use an implicit readout with extra temporary bits.
[[nodiscard]] FailureOr<CompilerProgram>
finishQCExport(QCProgram qc, ProgramFormat output,
               const TargetEnvironment& environment,
               const CompilationOptions& options, size_t* extraBits);

/// Prepare and export native QC using the selected output format.
///
/// The target environment, if any, is read from the module.
[[nodiscard]] FailureOr<CompilerProgram>
exportQCProgram(QCProgram qc, ProgramFormat output,
                const CompilationOptions& options = {});

} // namespace mlir
