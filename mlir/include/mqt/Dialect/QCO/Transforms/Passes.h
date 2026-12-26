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

#include "mqt/Compiler/Target.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Threading.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace mlir {
class Block;
class OpPassManager;
class Operation;
} // namespace mlir

namespace mlir::qco {

/// Lower SCF and QCO index switches to nested Boolean branches.
[[nodiscard]] LogicalResult lowerIndexSwitches(ModuleOp moduleOp);

/// Normalize private helpers to positional borrows by moving fresh storage
/// and returned views to the caller.
[[nodiscard]] LogicalResult normalizeQuantumReturns(ModuleOp moduleOp);

#define GEN_PASS_DECL
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc" // IWYU pragma: export

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc" // IWYU pragma: export

/// Share Clifford basis changes and parities across ordered Pauli rotations.
///
/// Run before inlining and simplification while the CNOT trees are intact.
/// The resulting interactions can connect any pair of participating wires.
void sharePauliRotations(ModuleOp moduleOp);

/// Simplify controlled gates whose control or target has a known state.
///
/// Follows states through branches and counted loops. A reset prepares zero;
/// with @p freshInputs, so does each allocation in @p block.
void simplifyKnownControls(Block& block, bool freshInputs);

/// Count two-qubit interactions in the unplaced entry block.
[[nodiscard]] size_t countInteractions(ModuleOp moduleOp);

/// Return the interaction count if one block can be placed before readout.
[[nodiscard]] size_t placementSize(Block& block);

/// Keep the current body for rewriting and copy it back to the original.
[[nodiscard]] OwningOpRef<ModuleOp> forkCircuit(ModuleOp moduleOp);

/// Reverse commuting Toffolis to bring repeated controls together.
[[nodiscard]] OwningOpRef<ModuleOp> reverseControls(ModuleOp moduleOp);

/// Logical alternatives and rotation plans awaiting target lowering.
struct RoutingCandidates {
  SmallVector<OwningOpRef<ModuleOp>> logical, diagonal;
  OwningOpRef<ModuleOp> pauli, connected, controls, flips;
  bool direct = false;
};

/// Plan rotations before simplification separates the CNOTs.
///
/// Supply the target for routed circuits. A direct sweep rewrites the
/// input in place instead of returning alternative circuits.
[[nodiscard]] RoutingCandidates
prepareRotations(ModuleOp moduleOp, const CompilerTarget* target = nullptr);

/// The output must outlive the module pass.
[[nodiscard]] std::unique_ptr<Pass>
createResynthesizeCliffordForRouting(RoutingCandidates& candidates);

/// Replace fully accessed local registers with scalar wires when all
/// indices are constant and the register stays in one block.
void scalarizeLocalRegisters(ModuleOp moduleOp);

/// Find the last interaction eligible for permutation recovery.
[[nodiscard]] Operation* getTerminalInteraction(Block& block,
                                                const CompilerTarget& target);

/// Track explicit SWAPs and recover decompositions when gates can move.
///
/// Return false if there was no permutation to process.
[[nodiscard]] FailureOr<bool>
elidePermutations(ModuleOp moduleOp, bool terminalOnly,
                  const CompilerTarget* target = nullptr);

/// Build shorter CNOT-phase networks and early cancellations before mapping.
[[nodiscard]] SmallVector<OwningOpRef<ModuleOp>>
createCNOTPhaseCandidates(ModuleOp moduleOp, bool earlyCancellation = true);

/// Does the rewrite save more than one two-qubit gate per qubit
/// and reduce two-qubit depth against every competing network?
[[nodiscard]] bool
preferShorterNetwork(ModuleOp original, ModuleOp rewritten,
                     ArrayRef<OwningOpRef<ModuleOp>> variants, size_t width);

/// Exchange the bodies of two circuits together with their layout attributes.
void exchangeCircuits(ModuleOp first, ModuleOp second);

/// Select the best native alternative that increases neither gate count
/// (one- or two-qubit) nor depth (total or two-qubit) over the input.
void selectNativeImprovement(ModuleOp moduleOp,
                             ArrayRef<OwningOpRef<ModuleOp>> candidates);

/// Reassign a routed native circuit to better calibrated sites.
void improveFidelity(ModuleOp moduleOp, const CompilerTarget& target);

/// Replace the circuit and its layout if a verified alternative improves them.
///
/// Minimize two-qubit count, two-qubit depth, wire depth and total count in
/// order. The logical pass can also limit wire depth to that of the input.
bool selectCircuit(ModuleOp moduleOp,
                   ArrayRef<OwningOpRef<ModuleOp>> candidates,
                   bool preserveDepth);

/// Cancel commuting CX, CY and CZ pairs. With a native single-qubit basis,
/// also reduce pairs separated by numeric local rotations.
bool cancelCommutingPairs(
    ModuleOp moduleOp, const CompilerTarget::SynthesisBasis* basis = nullptr);

/// Combine controls using the attached target. An empty output captures a
/// competing grouping. A saved grouping keeps the original runs intact.
/// The output must outlive the module pass.
[[nodiscard]] std::unique_ptr<Pass>
createCombineControlledGatesForRouting(OwningOpRef<ModuleOp>& alternative);

/// Decompose controls and retain competing pairings and flip trees for routing.
///
/// Pass a null pairing to use product grouping and null flips to factor in
/// place. Supplied outputs must outlive the pass.
[[nodiscard]] std::unique_ptr<Pass>
createDecomposeMultiControlledForRouting(OwningOpRef<ModuleOp>* pairing,
                                         OwningOpRef<ModuleOp>* flips);

/// Capture only the competing pairing for routing.
[[nodiscard]] std::unique_ptr<Pass>
createDecomposeMultiControlledForRouting(OwningOpRef<ModuleOp>& alternative);

/// Check that every two-qubit gate fits @p target at each site pair it can
/// reach through a counted loop over a placed register.
///
/// Requires QCO that passes @ref verifyLinearity.
/// Exchanges the operands of a symmetric gate if only that order fits. Fails
/// without a diagnostic if a gate does not fit or a site cannot be resolved.
[[nodiscard]] LogicalResult orientIndexedGates(ModuleOp moduleOp,
                                               const CompilerTarget& target);

/// Normalize placed QCO, synthesize native gates, and verify target support.
///
/// Requires a valid target environment and placed qubits.
void populateTargetNativeSynthesisPipeline(OpPassManager& pm,
                                           bool preserveUnitary = true,
                                           bool freshInputs = false);

} // namespace mlir::qco
