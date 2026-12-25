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

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

namespace mlir::qc {
class QCProgramBuilder;

/// Creates an empty QC Program.
SmallVector<Value> emptyQC(QCProgramBuilder& b);

/// Calls a reusable unitary rotation.
Value reusableUnitaryFunction(QCProgramBuilder& b);

/// Calls a reusable reset function.
Value reusableResetFunction(QCProgramBuilder& b);

// --- Qubit Management ----------------------------------------------------- //

/// Allocates a single qubit.
Value allocQubit(QCProgramBuilder& b);

/// Allocates a single qubit without measuring it.
SmallVector<Value> allocQubitNoMeasure(QCProgramBuilder& b);

/// Allocates a qubit register of size `1`.
Value alloc1QubitRegister(QCProgramBuilder& b);

/// Allocates a qubit register of size `2`.
Value allocQubitRegister(QCProgramBuilder& b);

/// Allocates two qubit registers of size `2` and `3`.
Value allocMultipleQubitRegisters(QCProgramBuilder& b);

/// Allocates two qubit registers of size `2` and `3` and applies operations.
Value allocMultipleQubitRegistersWithOps(QCProgramBuilder& b);

/// Allocates a large qubit register.
Value allocLargeRegister(QCProgramBuilder& b);

/// Allocates two inline qubits.
Value staticQubits(QCProgramBuilder& b);

/// Allocates two inline qubits without measuring them.
SmallVector<Value> staticQubitsNoMeasure(QCProgramBuilder& b);

/// Allocates two static qubits and applies operations.
Value staticQubitsWithOps(QCProgramBuilder& b);

/// Allocates two static qubits and applies parametric gates.
Value staticQubitsWithParametricOps(QCProgramBuilder& b);

/// Allocates two static qubits and applies a two-target gate.
Value staticQubitsWithTwoTargetOps(QCProgramBuilder& b);

/// Allocates two static qubits and applies a controlled gate.
Value staticQubitsWithCtrl(QCProgramBuilder& b);

/// Allocates a static qubit and applies an inverse modifier.
Value staticQubitsWithInv(QCProgramBuilder& b);

/// Allocates duplicate static qubits and applies operations on both.
Value staticQubitsWithDuplicates(QCProgramBuilder& b);

/// Same as `staticQubitsWithDuplicates`, but with canonical static qubit
/// retrievals.
Value staticQubitsCanonical(QCProgramBuilder& b);

/// Allocates and explicitly deallocates a single qubit.
SmallVector<Value> allocDeallocPair(QCProgramBuilder& b);

// --- Invalid / mixed addressing (unit tests) --------------------------------

/// Triggers a fatal error by allocating a qubit after a static one.
Value mixedStaticThenDynamicQubit(QCProgramBuilder& b);

/// Triggers a fatal error by using a static qubit after a dynamic register.
Value mixedDynamicRegisterThenStaticQubit(QCProgramBuilder& b);

// --- MeasureOp ------------------------------------------------------------ //

/// Measures a single qubit into a single classical bit.
Value singleMeasurementToSingleBit(QCProgramBuilder& b);

/// Repeatedly measures a single qubit into the same classical bit.
Value repeatedMeasurementToSameBit(QCProgramBuilder& b);

/// Repeatedly measures a single qubit into different classical bits.
SmallVector<Value> repeatedMeasurementToDifferentBits(QCProgramBuilder& b);

/// Measures multiple qubits into multiple classical bits.
SmallVector<Value>
multipleClassicalRegistersAndMeasurements(QCProgramBuilder& b);

/// Measures one bit of a two-bit register.
Value partialMeasurementToRegister(QCProgramBuilder& b);

/// Measures qubits into a classical register at a dynamic bit index.
Value dynamicallyIndexedMeasurement(QCProgramBuilder& b);

/// Measures a single qubit into a single classical bit, without explicitly
/// allocating a quantum or classical register.
Value measurementWithoutRegisters(QCProgramBuilder& b);

// --- ResetOp -------------------------------------------------------------- //

/// Resets a single qubit without any operations being applied.
Value resetQubitWithoutOp(QCProgramBuilder& b);

/// Resets multiple qubits without any operations being applied.
Value resetMultipleQubitsWithoutOp(QCProgramBuilder& b);

/// Repeatedly resets a single qubit without any operations being applied.
Value repeatedResetWithoutOp(QCProgramBuilder& b);

/// Resets a single qubit after a single operation.
SmallVector<Value> resetQubitAfterSingleOp(QCProgramBuilder& b);

/// Resets multiple qubits after a single operation.
SmallVector<Value> resetMultipleQubitsAfterSingleOp(QCProgramBuilder& b);

/// Repeatedly resets a single qubit after a single operation.
SmallVector<Value> repeatedResetAfterSingleOp(QCProgramBuilder& b);

// --- GPhaseOp ------------------------------------------------------------- //

/// Creates a circuit with just a global phase.
SmallVector<Value> globalPhase(QCProgramBuilder& b);

/// Creates a circuit with just a global phase and a single measured qubit.
Value globalPhaseAndMeasure(QCProgramBuilder& b);

/// Creates a controlled global phase gate with a single control qubit.
Value singleControlledGlobalPhase(QCProgramBuilder& b);

/// Creates a multi-controlled global phase gate with multiple control qubits.
Value multipleControlledGlobalPhase(QCProgramBuilder& b);

/// Creates a circuit with a nested controlled global phase gate.
Value nestedControlledGlobalPhase(QCProgramBuilder& b);

/// Creates a circuit with a trivial controlled global phase gate.
Value trivialControlledGlobalPhase(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a global phase gate.
SmallVector<Value> inverseGlobalPhase(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a controlled global
/// phase gate.
Value inverseMultipleControlledGlobalPhase(QCProgramBuilder& b);

// --- IdOp ----------------------------------------------------------------- //

/// Creates a circuit with just an identity gate.
Value identity(QCProgramBuilder& b);

/// Creates a controlled identity gate with a single control qubit.
Value singleControlledIdentity(QCProgramBuilder& b);

/// Creates an identity gate on a single qubit in a two-qubit register.
Value twoQubitsOneIdentity(QCProgramBuilder& b);

/// Creates an identity gate on a single qubit in a three-qubit register.
Value threeQubitsOneIdentity(QCProgramBuilder& b);

/// Creates a multi-controlled identity gate with multiple control qubits.
Value multipleControlledIdentity(QCProgramBuilder& b);

/// Creates a barrier operation on a single qubit in a two-qubit register.
Value twoQubitsOneBarrier(QCProgramBuilder& b);

/// Creates a circuit with a nested controlled identity gate.
Value nestedControlledIdentity(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to an identity gate.
Value inverseIdentity(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a controlled identity
/// gate.
Value inverseMultipleControlledIdentity(QCProgramBuilder& b);

/// Creates a circuit with pow(2.0) wrapping id (should pass through).
Value powId(QCProgramBuilder& b);

// --- XOp ------------------------------------------------------------------ //

/// Creates a circuit with just an X gate.
Value x(QCProgramBuilder& b);

/// Creates a circuit with a single controlled X gate.
Value singleControlledX(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled X gate.
Value multipleControlledX(QCProgramBuilder& b);

/// Creates a circuit with a nested controlled X gate.
Value nestedControlledX(QCProgramBuilder& b);

/// Creates a circuit with a trivial controlled X gate.
Value trivialControlledX(QCProgramBuilder& b);

/// Creates a circuit with repeated controlled X gates.
Value repeatedControlledX(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to an X gate.
Value inverseX(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a controlled X gate.
Value inverseMultipleControlledX(QCProgramBuilder& b);

/// Creates a circuit with pow(0.5) wrapping an X gate (folds to gphase + RX).
Value powHalfX(QCProgramBuilder& b);

/// Creates the reference for powHalfX: sx (X^(1/2) = SX exactly).
Value powHalfXRef(QCProgramBuilder& b);

// --- YOp ------------------------------------------------------------------ //

/// Creates a circuit with just a Y gate.
Value y(QCProgramBuilder& b);

/// Creates a circuit with a single controlled Y gate.
Value singleControlledY(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled Y gate.
Value multipleControlledY(QCProgramBuilder& b);

// --- ZOp ------------------------------------------------------------------ //

/// Creates a circuit with just a Z gate.
Value z(QCProgramBuilder& b);

/// Creates a circuit with a single controlled Z gate.
Value singleControlledZ(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled Z gate.
Value multipleControlledZ(QCProgramBuilder& b);

// --- HOp ------------------------------------------------------------------ //

/// Creates a circuit with just an H gate.
Value h(QCProgramBuilder& b);

/// Creates a circuit with a single controlled H gate.
Value singleControlledH(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled H gate.
Value multipleControlledH(QCProgramBuilder& b);

/// Creates a circuit with just an H gate and no qubit register.
Value hWithoutRegister(QCProgramBuilder& b);

// --- SOp ------------------------------------------------------------------ //

/// Creates a circuit with just an S gate.
Value s(QCProgramBuilder& b);

/// Creates a circuit with a single controlled S gate.
Value singleControlledS(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled S gate.
Value multipleControlledS(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to an S gate.
Value inverseS(QCProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping an S gate (folds to P(π) = Z).
Value powTwoS(QCProgramBuilder& b);

/// Creates a circuit with pow(1/3) wrapping an S gate (default: p(π/6)).
Value powThirdS(QCProgramBuilder& b);

/// Creates the reference for powThirdS: p(π/6).
Value powThirdSRef(QCProgramBuilder& b);

// --- SdgOp ---------------------------------------------------------------- //

/// Creates a circuit with just an Sdg gate.
Value sdg(QCProgramBuilder& b);

/// Creates a circuit with a single controlled Sdg gate.
Value singleControlledSdg(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled Sdg gate.
Value multipleControlledSdg(QCProgramBuilder& b);

// --- TOp ------------------------------------------------------------------ //

/// Creates a circuit with just a T gate.
Value t_(QCProgramBuilder& b); // NOLINT(*-identifier-naming)

/// Creates a circuit with a single controlled T gate.
Value singleControlledT(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled T gate.
Value multipleControlledT(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a T gate.
Value inverseT(QCProgramBuilder& b);

// --- TdgOp ---------------------------------------------------------------- //

/// Creates a circuit with just a Tdg gate.
Value tdg(QCProgramBuilder& b);

/// Creates a circuit with a single controlled Tdg gate.
Value singleControlledTdg(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled Tdg gate.
Value multipleControlledTdg(QCProgramBuilder& b);

// --- SXOp ----------------------------------------------------------------- //

/// Creates a circuit with just an SX gate.
Value sx(QCProgramBuilder& b);

/// Creates a circuit with a single controlled SX gate.
Value singleControlledSx(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled SX gate.
Value multipleControlledSx(QCProgramBuilder& b);

// --- SXdgOp --------------------------------------------------------------- //

/// Creates a circuit with just an SXdg gate.
Value sxdg(QCProgramBuilder& b);

/// Creates a circuit with a single controlled SXdg gate.
Value singleControlledSxdg(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled SXdg gate.
Value multipleControlledSxdg(QCProgramBuilder& b);

/// Creates the reference for powTwoSxdg: x (SXdg^2 = X exactly).
Value powTwoSxdgRef(QCProgramBuilder& b);

// --- RXOp ----------------------------------------------------------------- //

/// Creates a circuit with just an RX gate.
Value rx(QCProgramBuilder& b);

/// Creates a circuit with a single controlled RX gate.
Value singleControlledRx(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled RX gate.
Value multipleControlledRx(QCProgramBuilder& b);

// --- RYOp ----------------------------------------------------------------- //

/// Creates a circuit with just an RY gate.
Value ry(QCProgramBuilder& b);

/// Creates a circuit with a single controlled RY gate.
Value singleControlledRy(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled RY gate.
Value multipleControlledRy(QCProgramBuilder& b);

// --- RZOp ----------------------------------------------------------------- //

/// Creates a circuit with just an RZ gate.
Value rz(QCProgramBuilder& b);

/// Creates a circuit with a single controlled RZ gate.
Value singleControlledRz(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled RZ gate.
Value multipleControlledRz(QCProgramBuilder& b);

// --- POp ------------------------------------------------------------------ //

/// Creates a circuit with just a P gate.
Value p(QCProgramBuilder& b);

/// Creates a circuit with a single controlled P gate.
Value singleControlledP(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled P gate.
Value multipleControlledP(QCProgramBuilder& b);

// --- ROp ------------------------------------------------------------------ //

/// Creates a circuit with just an R gate.
Value r(QCProgramBuilder& b);

/// Creates a circuit with a single controlled R gate.
Value singleControlledR(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled R gate.
Value multipleControlledR(QCProgramBuilder& b);

// --- U2Op ----------------------------------------------------------------- //

/// Creates a circuit with just a U2 gate.
Value u2(QCProgramBuilder& b);

/// Creates a circuit with a single controlled U2 gate.
Value singleControlledU2(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled U2 gate.
Value multipleControlledU2(QCProgramBuilder& b);

// --- UOp ------------------------------------------------------------------ //

/// Creates a circuit with just a U gate.
Value u(QCProgramBuilder& b);

/// Creates a circuit with a single controlled U gate.
Value singleControlledU(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled U gate.
Value multipleControlledU(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a U gate.
Value inverseU(QCProgramBuilder& b);

// --- SWAPOp --------------------------------------------------------------- //

/// Creates a circuit with just a SWAP gate.
Value swap(QCProgramBuilder& b);

/// Creates a circuit with a single controlled SWAP gate.
Value singleControlledSwap(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled SWAP gate.
Value multipleControlledSwap(QCProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping a SWAP gate (even hermitian → erase).
Value powEvenSwap(QCProgramBuilder& b);

/// Creates a circuit with pow(3) wrapping a SWAP gate (odd hermitian → SWAP).
Value powOddSwap(QCProgramBuilder& b);

// --- iSWAPOp -------------------------------------------------------------- //

/// Creates a circuit with just an iSWAP gate.
Value iswap(QCProgramBuilder& b);

/// Creates a circuit with a single controlled iSWAP gate.
Value singleControlledIswap(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled iSWAP gate.
Value multipleControlledIswap(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to an iSWAP gate.
Value inverseIswap(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a controlled iSWAP
/// gate.
Value inverseMultipleControlledIswap(QCProgramBuilder& b);

/// Creates a circuit with pow(0.5) wrapping an iSWAP gate (folds to
/// xx_plus_yy(-π/2, 0)).
Value powHalfIswap(QCProgramBuilder& b);

/// Creates the reference for powHalfIswap: xx_plus_yy(-π/2, 0) directly.
Value powHalfIswapRef(QCProgramBuilder& b);

// --- DCXOp ---------------------------------------------------------------- //

/// Creates a circuit with just a DCX gate.
Value dcx(QCProgramBuilder& b);

/// Creates a circuit with a single controlled DCX gate.
Value singleControlledDcx(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled DCX gate.
Value multipleControlledDcx(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a DCX gate.
Value inverseDcx(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a controlled DCX gate.
Value inverseMultipleControlledDcx(QCProgramBuilder& b);

// --- ECROp ---------------------------------------------------------------- //

/// Creates a circuit with just an ECR gate.
Value ecr(QCProgramBuilder& b);

/// Creates a circuit with a single controlled ECR gate.
Value singleControlledEcr(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled ECR gate.
Value multipleControlledEcr(QCProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping an ECR gate (even hermitian → erase).
Value powEvenEcr(QCProgramBuilder& b);

// --- RXXOp ---------------------------------------------------------------- //

/// Creates a circuit with just an RXX gate.
Value rxx(QCProgramBuilder& b);

/// Creates a circuit with a single controlled RXX gate.
Value singleControlledRxx(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled RXX gate.
Value multipleControlledRxx(QCProgramBuilder& b);

/// Creates a circuit with a triple-controlled RXX gate.
Value tripleControlledRxx(QCProgramBuilder& b);

/// Creates a circuit with a four-controlled RXX gate.
Value fourControlledRxx(QCProgramBuilder& b);

// --- RYYOp ---------------------------------------------------------------- //

/// Creates a circuit with just an RYY gate.
Value ryy(QCProgramBuilder& b);

/// Creates a circuit with a single controlled RYY gate.
Value singleControlledRyy(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled RYY gate.
Value multipleControlledRyy(QCProgramBuilder& b);

// --- RZXOp ---------------------------------------------------------------- //

/// Creates a circuit with just an RZX gate.
Value rzx(QCProgramBuilder& b);

/// Creates a circuit with a single controlled RZX gate.
Value singleControlledRzx(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled RZX gate.
Value multipleControlledRzx(QCProgramBuilder& b);

// --- RZZOp ---------------------------------------------------------------- //

/// Creates a circuit with just an RZZ gate.
Value rzz(QCProgramBuilder& b);

/// Creates a circuit with a single controlled RZZ gate.
Value singleControlledRzz(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled RZZ gate.
Value multipleControlledRzz(QCProgramBuilder& b);

// --- XXPlusYYOp ----------------------------------------------------------- //

/// Creates a circuit with just an XXPlusYY gate.
Value xxPlusYY(QCProgramBuilder& b);

/// Creates a circuit with a single controlled XXPlusYY gate.
Value singleControlledXxPlusYY(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled XXPlusYY gate.
Value multipleControlledXxPlusYY(QCProgramBuilder& b);

// --- XXMinusYYOp ---------------------------------------------------------- //

/// Creates a circuit with just an XXMinusYY gate.
Value xxMinusYY(QCProgramBuilder& b);

/// Creates a circuit with a single controlled XXMinusYY gate.
Value singleControlledXxMinusYY(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled XXMinusYY gate.
Value multipleControlledXxMinusYY(QCProgramBuilder& b);

// --- RCCXOp --------------------------------------------------------------- //

/// Creates a circuit with just an RCCX gate.
Value rccx(QCProgramBuilder& b);

/// Creates a circuit with a single controlled RCCX gate.
Value singleControlledRccx(QCProgramBuilder& b);

/// Creates a circuit with a multi-controlled RCCX gate.
Value multipleControlledRccx(QCProgramBuilder& b);

// --- BarrierOp ------------------------------------------------------------ //

/// Creates a circuit with a barrier.
Value barrier(QCProgramBuilder& b);

/// Creates a circuit with a barrier on two qubits.
Value barrierTwoQubits(QCProgramBuilder& b);

/// Creates a circuit with a barrier on multiple qubits.
Value barrierMultipleQubits(QCProgramBuilder& b);

/// Creates a circuit with a single controlled barrier.
Value singleControlledBarrier(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a barrier.
Value inverseBarrier(QCProgramBuilder& b);

/// Creates a circuit with pow(2.0) wrapping barrier (should pass through).
Value powBarrier(QCProgramBuilder& b);

// --- CtrlOp --------------------------------------------------------------- //

/// Creates a circuit with a trivial ctrl modifier.
Value trivialCtrl(QCProgramBuilder& b);

/// Creates a circuit with an empty ctrl modifier.
Value emptyCtrl(QCProgramBuilder& b);

/// Creates a circuit with nested ctrl modifiers.
Value nestedCtrl(QCProgramBuilder& b);

/// Creates a circuit with triple nested ctrl modifiers.
Value tripleNestedCtrl(QCProgramBuilder& b);

/// Creates a circuit with double nested ctrl modifiers with two qubits each.
Value doubleNestedCtrlTwoQubits(QCProgramBuilder& b);

/// Creates a circuit with control modifiers interleaved by an inverse modifier.
Value ctrlInvSandwich(QCProgramBuilder& b);

/// Creates a circuit with a control modifier applied to two gates.
Value ctrlTwo(QCProgramBuilder& b);

/// Creates a circuit with a control modifier applied to three gates that use
/// the targets out of order, repeat one of them, and swap the qubits of a
/// two-qubit gate.
Value ctrlThree(QCProgramBuilder& b);

/// Creates a circuit with a control modifier applied to a controlled and a
/// non-controlled gate.
Value ctrlTwoMixed(QCProgramBuilder& b);

/// Creates a circuit with nested control modifiers applied to two gates.
Value nestedCtrlTwo(QCProgramBuilder& b);

/// Creates a circuit with a control modifier applied to a inverse modifier
/// applied to two gates.
Value ctrlInvTwo(QCProgramBuilder& b);

/// Exercises modifier-body reuse with reordered control and target aliases.
Value modifierBodyReuseReordered(QCProgramBuilder& b);

/// Canonical reference for modifierBodyReuseReordered.
Value modifierBodyReuseReorderedRef(QCProgramBuilder& b);

// --- InvOp ---------------------------------------------------------------- //

/// Creates a circuit with an empty inverse modifier.
Value emptyInv(QCProgramBuilder& b);

/// Creates a circuit with an empty power modifier.
Value emptyPow(QCProgramBuilder& b);

/// Creates a circuit with nested inverse modifiers.
Value nestedInv(QCProgramBuilder& b);

/// Creates a circuit with triple nested inverse modifiers.
Value tripleNestedInv(QCProgramBuilder& b);

/// Creates a circuit with inverse modifiers interleaved by a control modifier.
Value invCtrlSandwich(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to two gates.
Value invTwo(QCProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a control modifier
/// applied to two gates.
Value invCtrlTwo(QCProgramBuilder& b);

// --- PowOp ---------------------------------------------------------------- //

/// Creates a circuit with pow(1.0) modifier (should inline to just the gate).
Value pow1Inline(QCProgramBuilder& b);

/// Creates a circuit with pow(0.0) modifier (should erase to identity).
Value pow0Erase(QCProgramBuilder& b);

/// Creates a circuit with nested pow modifiers (should merge exponents).
Value nestedPow(QCProgramBuilder& b);

/// Creates a circuit with pow(6.0) as the merged reference for nestedPow.
Value powSingleExponent(QCProgramBuilder& b);

/// Creates pow(0.5){pow(2){X}}, which is identity under principal-branch
/// matrix-power semantics and must not be flattened to pow(1){X}.
Value nestedPowBranchCut(QCProgramBuilder& b);

/// Creates a circuit with pow(2.0) wrapping a two-qubit RXX gate.
Value powRxx(QCProgramBuilder& b);

/// Creates the reference for powRxx: RXX with twice the rotation angle.
Value powRxxRef(QCProgramBuilder& b);

/// Creates a circuit with pow(-2.0) wrapping an RX gate (negative exponent).
Value negPowRx(QCProgramBuilder& b);

/// Creates a circuit with pow(2.0) wrapping RX(-0.123) (reference for
/// negPowRx and invPowRx — inv folds into angle negation).
Value powRxNeg(QCProgramBuilder& b);

/// Creates a circuit with pow(-0.5) wrapping H (negative non-integer exponent).
///
/// Expected to remain unchanged: fractional exponent on a unitary with
/// eigenvalue -1 cannot safely apply NegPowToInvPow.
Value negPowH(QCProgramBuilder& b);

/// Creates a circuit with inv wrapping pow(0.5) wrapping H.
///
/// MovePowOutside emits pow(-0.5){H} (not wrapping in inv).
Value invPowHFrac(QCProgramBuilder& b);

/// Creates a circuit with pow(-0.5) wrapping H (reference for invPowHFrac).
Value powHFracNeg(QCProgramBuilder& b);

/// Creates inv wrapping pow(2){H}.
///
/// The even power folds to the identity inside the modifier, leaving the inv
/// body empty so it is erased (reference: emptyQC).
Value invPowEvenH(QCProgramBuilder& b);

/// Creates inv wrapping pow(2){SWAP}.
///
/// The even power folds to the identity inside the modifier, leaving the inv
/// body empty so it is erased (reference: emptyQC).
Value invPowEvenSwap(QCProgramBuilder& b);

/// Creates inv wrapping pow(2){Z}.
///
/// Z^2 folds to the identity inside the modifier, leaving the inv body empty so
/// it is erased (reference: emptyQC).
Value invPowSquaredZ(QCProgramBuilder& b);

/// Creates a circuit with inv wrapping pow (should reorder to pow wrapping
/// inv).
Value invPowRx(QCProgramBuilder& b);

/// Creates inv(pow(0.5){swap}) whose inner pow aliases the inv's qubits in
/// swapped order.
Value invPowReordered(QCProgramBuilder& b);

/// Creates the reference for invPowReordered: pow(-0.5) over the swapped
/// qubits.
Value invPowReorderedRef(QCProgramBuilder& b);

/// Creates a nested pow with an integral outer exponent whose inner pow aliases
/// the outer pow's qubits in swapped order.
Value mergeNestedPowReordered(QCProgramBuilder& b);

/// Creates the reference for mergeNestedPowReordered: pow(1.0) over the swapped
/// qubits.
Value mergeNestedPowReorderedRef(QCProgramBuilder& b);

/// Creates a circuit with pow wrapping ctrl wrapping RX (should move ctrl
/// outside).
Value powCtrlRx(QCProgramBuilder& b);

/// Creates a circuit with ctrl wrapping pow wrapping RX (reference for
/// powCtrlRx).
Value ctrlPowRx(QCProgramBuilder& b);

/// Creates a circuit with pow(-2) wrapping inv wrapping iSWAP.
///
/// Exercises NegPowToInvPow: inv{iswap} survives InvOp canonicalization,
/// FoldPowIntoGate fails (inner is InvOp), so NegPowToInvPow fires.
Value negPowInvIswap(QCProgramBuilder& b);

/// Reference for negPowInvIswap: xx_plus_yy(-2π, 0) (the fully folded form).
Value negPowInvIswapRef(QCProgramBuilder& b);

/// Creates a circuit with ctrl wrapping pow(1/3) wrapping SX.
///
/// Canonicalization expands pow(p){SX} to gphase+rx inside ctrl.
Value ctrlPowSx(QCProgramBuilder& b);

/// Creates the reference for ctrlPowSx: controlled gphase(π/12) and RX(π/6).
Value ctrlPowSxRef(QCProgramBuilder& b);

/// pow(2) with a two-unitary body (x; rxx).
///
/// The optimizer leaves multi-unitary pow bodies untouched; checks verification
/// and the QC ↔ QCO round-trip.
Value powTwo(QCProgramBuilder& b);

/// Creates a circuit with a power modifier applied to two gates that act on
/// disjoint qubits.
Value powTwoDisjoint(QCProgramBuilder& b);

/// Creates a circuit with a non-integer power modifier applied to two gates
/// that act on disjoint qubits.
Value powHalfDisjoint(QCProgramBuilder& b);

/// pow(0) with a two-unitary body (x; rxx) — folds to identity (erased at top
/// level).
Value pow0Two(QCProgramBuilder& b);

// --- IfOp ----------------------------------------------------------------- //

/// Creates a circuit with a simple if operation with one qubit.
SmallVector<Value> simpleIf(QCProgramBuilder& b);

/// Creates a circuit with an if operation with an else branch.
SmallVector<Value> ifElse(QCProgramBuilder& b);

/// Creates a circuit with an if operation with two qubits.
SmallVector<Value> ifTwoQubits(QCProgramBuilder& b);

/// Creates a circuit that measures a qubit inside an if operation.
SmallVector<Value> ifWithMeasurement(QCProgramBuilder& b);

/// Creates a circuit with an if operation conditioned on a bit loaded from a
/// classical bit register.
SmallVector<Value> ifWithCreg(QCProgramBuilder& b);

/// Creates a circuit with an if operation with a nested for operation with
/// a register.
Value nestedIfOpForLoop(QCProgramBuilder& b);

// --- IndexSwitchOp -------------------------------------------------------- //

/// Creates a circuit with an index switch operation with one qubit.
SmallVector<Value> simpleIndexSwitch(QCProgramBuilder& b);

/// Creates a circuit with an index switch operation with multiple cases.
Value indexSwitchMultiCase(QCProgramBuilder& b);

// --- WhileOp -------------------------------------------------------------- //

/// Creates a circuit with a while operation using a while loop.
Value simpleWhileReset(QCProgramBuilder& b);

/// Creates a circuit with a while operation using a do-while loop.
Value simpleDoWhileReset(QCProgramBuilder& b);

// --- ForOp ---------------------------------------------------------------- //

/// Creates a circuit with a simple for operation with a register.
Value simpleForLoop(QCProgramBuilder& b);

/// Creates a circuit with a for operation with a register and a qubit and a
/// nested if operation.
Value nestedForLoopIfOp(QCProgramBuilder& b);

/// Creates a circuit with a for operation with a register and a nested while
/// operation.
Value nestedForLoopWhileOp(QCProgramBuilder& b);

/// Creates a circuit with a for operation with a register and a nested index
/// switch operation.
Value nestedForLoopSwitchOp(QCProgramBuilder& b);

/// Creates a circuit with a for operation with a register and a qubit and a
/// nested ctrl operation where the qubit is separately allocated from the
/// register.
Value nestedForLoopCtrlOpWithSeparateQubit(QCProgramBuilder& b);

/// Creates a circuit with a for operation with a register and a qubit and a
/// nested ctrl operation where the qubit is extracted from the register.
Value nestedForLoopCtrlOpWithExtractedQubit(QCProgramBuilder& b);

// --- Qubit Reuse ---------------------------------------------------------- //

/// Creates a circuit with two qubits and a H gate applied to both.
SmallVector<Value> hGateOnMultipleQubits(QCProgramBuilder& b);

/// Prepare a Bell pair and measure both qubits.
SmallVector<Value> measuredBellPair(QCProgramBuilder& b);

} // namespace mlir::qc
