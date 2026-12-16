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

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Threading.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace mlir {
class Block;
class IRRewriter;
class OpPassManager;
class Operation;
} // namespace mlir

namespace mlir::qco {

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

/// Count two-qubit interactions in the unplaced entry block.
[[nodiscard]] size_t countInteractions(ModuleOp moduleOp);

/// Return the interaction count if one block can be placed before readout.
[[nodiscard]] size_t placementSize(Block& block);

/// Keep the current body for rewriting and copy it back to the original.
[[nodiscard]] OwningOpRef<ModuleOp> forkCircuit(ModuleOp moduleOp);

/// Logical circuits compete first. Extra routes must preserve both depths.
struct RoutingCandidates {
  SmallVector<OwningOpRef<ModuleOp>> logical, guarded;
  OwningOpRef<ModuleOp> pauli, connected, regroup;
  /// Number of rewritten CNOT fans exceeding the maximum site degree.
  size_t oversizedFans = 0;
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

/// Check whether the Clifford rewrite saves a full synthesis window over
/// the original network and all its phase and cancellation alternatives.
[[nodiscard]] bool
preferCliffordRewrite(ModuleOp original, ModuleOp rewritten,
                      ArrayRef<OwningOpRef<ModuleOp>> variants, size_t width);

/// Exchange the bodies of two circuits together with their layout attributes.
void exchangeCircuits(ModuleOp first, ModuleOp second);

/// Replace the circuit and its layout if a verified alternative improves them.
///
/// Minimize two-qubit count, two-qubit depth, total count and wire depth in
/// order. Guarded alternatives must preserve both depths of the best
/// ordinary circuit. The logical pass can also limit total depth.
bool selectCircuit(ModuleOp moduleOp,
                   ArrayRef<OwningOpRef<ModuleOp>> candidates,
                   bool preserveDepth,
                   ArrayRef<OwningOpRef<ModuleOp>> guarded = {});

/// Cancel commuting CX, CY and CZ pairs and return whether any were removed.
bool cancelCommutingPairs(ModuleOp moduleOp);

/// Simplify controls after explicit resets, preserving native groups.
void simplifyResetControls(Block& block, IRRewriter& rewriter,
                           const CompilerTarget* target);

/// Cancel commuting controlled Paulis of the selected width and report
/// removals.
bool cancelCommutingPairs(Block& block, IRRewriter& rewriter, bool multi,
                          const CompilerTarget* target);

/// Keep existing runs or save a competing grouping for native comparison.
///
/// The optional output must outlive the module pass.
struct ControlGrouping {
  OwningOpRef<ModuleOp>* alternative = nullptr;
  bool preserveRuns = false;
};

/// Combine controls without changing target-native operations or their bodies.
[[nodiscard]] std::unique_ptr<Pass>
createCombineControlledGates(const CompilerTarget& target,
                             ControlGrouping grouping = {});

/// Fuse single-qubit runs in the native basis without assigning physical sites.
[[nodiscard]] std::unique_ptr<Pass>
createFuseSingleQubitUnitaryRuns(const CompilerTarget& target);

/// Fuse before placement only when both IR and native two-qubit counts shrink.
///
/// Native support is checked without assigning physical sites.
[[nodiscard]] std::unique_ptr<Pass>
createFuseTwoQubitGates(const CompilerTarget& target);

/// Create multi-controlled decomposition for one compiler target.
///
/// Supported operations remain native on all-to-all targets and on static
/// programs. Other operations use the target-independent decomposition.
[[nodiscard]] std::unique_ptr<Pass>
createDecomposeMultiControlled(const CompilerTarget& target,
                               uint64_t minQubits = 3);

/// Normalize placed QCO, synthesize native gates, and verify target support.
///
/// Requires a valid target environment and placed qubits.
void populateTargetNativeSynthesisPipeline(OpPassManager& pm);

} // namespace mlir::qco
