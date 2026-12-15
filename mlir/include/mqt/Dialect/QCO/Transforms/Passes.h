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

/// A diagonal network can serialize otherwise independent interactions.
/// Require its native depth to be no greater than the ordinary winner's.
struct PauliRotationCandidate {
  OwningOpRef<ModuleOp> circuit;
  bool diagonal = false;
};

/// Build an alternative after inlining, before simplification.
///
/// Compare native costs for diagonal parity sharing. When routing, also try
/// changing the interaction order or sharing Pauli rotations across axes.
/// Keep the original circuit for comparison. Clone only on the first rewrite.
[[nodiscard]] PauliRotationCandidate
createPauliRotationCandidate(ModuleOp moduleOp, bool routed);

/// Keep logical rewrites for comparison after routing. Direct placement
/// still updates the input. The output must outlive the module pass.
[[nodiscard]] std::unique_ptr<Pass> createResynthesizeCliffordForRouting(
    SmallVectorImpl<OwningOpRef<ModuleOp>>& alternatives);

/// Keep graph-based Clifford synthesis separate from logical rewrites.
/// The mapper still chooses the sites. Compare this circuit and its routes
/// last, with the native depth of the best ordinary circuit as the limit.
struct CliffordCandidates {
  SmallVector<OwningOpRef<ModuleOp>> logical;
  OwningOpRef<ModuleOp> connected;
  /// Number of rewritten CNOT fans that exceed the maximum device degree.
  size_t oversizedFans = 0;
};

/// The output must outlive the module pass.
[[nodiscard]] std::unique_ptr<Pass>
createResynthesizeCliffordForRouting(CliffordCandidates& candidates);

/// Replace fully accessed local registers with scalar wires when all
/// indices are constant and the register stays in one block.
void scalarizeLocalRegisters(ModuleOp moduleOp);

/// Find the last interaction eligible for permutation recovery.
[[nodiscard]] Operation* getTerminalInteraction(Block& block,
                                                const CompilerTarget& target);

/// Track explicit SWAPs and recover decompositions when gates can move.
[[nodiscard]] LogicalResult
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
/// order. Limit increases in total wire depth and two-qubit depth
/// independently. Return whether the circuit changed.
bool selectCircuit(ModuleOp moduleOp,
                   ArrayRef<OwningOpRef<ModuleOp>> candidates,
                   bool preserveDepth, bool preserveTwoQubitDepth = false);

/// Cancel commuting CX, CY and CZ pairs and return whether any were removed.
bool cancelCommutingPairs(ModuleOp moduleOp);

/// Simplify controls after explicit resets, preserving native groups.
void simplifyResetControls(Block& block, IRRewriter& rewriter,
                           const CompilerTarget* target);

/// Cancel commuting controlled Paulis of the selected width and report
/// removals.
bool cancelCommutingPairs(Block& block, IRRewriter& rewriter, bool multi,
                          const CompilerTarget* target);

/// Combine controls without changing target-native operations or their bodies.
[[nodiscard]] std::unique_ptr<Pass>
createCombineControlledGates(const CompilerTarget& target);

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
