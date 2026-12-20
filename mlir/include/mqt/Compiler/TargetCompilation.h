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

#include "mqt/Compiler/CompilationOptions.h"
#include "mqt/Compiler/Target.h"

#include "llvm/Support/Error.h"

#include <memory>

namespace mlir {

class Pass;

/// Select the connected, calibrated device sites used for qubit placement.
[[nodiscard]] llvm::Expected<CompilerTarget>
getPlacementTarget(const CompilerTarget& target);

/// Register target compilation passes for textual pipelines.
///
/// `mqt-compile-for-target` compiles for the attached environment in one pass.
/// Preparation uses the attached target environment, records source wire order,
/// and performs structural cleanup. Finalization synthesizes and verifies
/// native operations, then drops the optional routing target. Resonator CZ
/// lowering uses the physical target after conversion to QC.
void registerTargetCompilationPasses();

/// Route and synthesize once on the attached target, without selecting a
/// subset of sites or comparing alternative circuits. The same input and
/// layout requirements as createCompileForTargetPass apply.
[[nodiscard]] std::unique_ptr<Pass>
createLowerForTargetPass(const MappingOptions& mapping = {},
                         bool preserveUnitary = false);

/// Synthesize for the attached target without routing or dropping phases.
///
/// Allocated program qubits require all-to-all connectivity. Static device
/// sites keep their IDs and may use an explicit topology. Gate-set targets
/// preserve program qubits and terminal permutations without placement.
[[nodiscard]] std::unique_ptr<Pass>
createSynthesizeForTargetPass(const MappingOptions& mapping = {});

/// Create the `mqt-compile-for-target` pass with the given mapping controls.
///
/// The pass compiles a QCO module for its attached `mqt.target_env`. Device
/// targets restrict placement to usable sites, including virtual resonator
/// couplings. Other targets use target synthesis. Eligible straight-line
/// programs compare Pauli rotation and CNOT-phase alternatives after native
/// lowering. The execution environment is restored afterwards.
/// Register the inliner extensions for callable dialects and provide structured
/// QCO/SCF input. Explicit native-operation targets must provide a single-qubit
/// synthesis basis. Run the pass with layout preservation.
[[nodiscard]] std::unique_ptr<Pass>
createCompileForTargetPass(const MappingOptions& mapping = {},
                           bool preserveUnitary = false);

} // namespace mlir
