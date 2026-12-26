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

SmallVector<Value> emptyQC(QCProgramBuilder& b);

/// Calls a reusable unitary rotation.
Value reusableUnitaryFunction(QCProgramBuilder& b);

/// Calls a reusable reset function.
Value reusableResetFunction(QCProgramBuilder& b);

// --- Qubit Management ----------------------------------------------------- //

Value allocQubit(QCProgramBuilder& b);

SmallVector<Value> allocQubitNoMeasure(QCProgramBuilder& b);

Value alloc1QubitRegister(QCProgramBuilder& b);

/// Allocates a qubit register of size `2`.
Value allocQubitRegister(QCProgramBuilder& b);

/// Allocates two qubit registers of size `2` and `3`.
Value allocMultipleQubitRegisters(QCProgramBuilder& b);

/// Allocates two qubit registers of size `2` and `3` and applies operations.
Value allocMultipleQubitRegistersWithOps(QCProgramBuilder& b);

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

Value singleMeasurementToSingleBit(QCProgramBuilder& b);

Value repeatedMeasurementToSameBit(QCProgramBuilder& b);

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

Value resetQubitWithoutOp(QCProgramBuilder& b);

Value resetMultipleQubitsWithoutOp(QCProgramBuilder& b);

Value repeatedResetWithoutOp(QCProgramBuilder& b);

SmallVector<Value> resetQubitAfterSingleOp(QCProgramBuilder& b);

SmallVector<Value> resetMultipleQubitsAfterSingleOp(QCProgramBuilder& b);

SmallVector<Value> repeatedResetAfterSingleOp(QCProgramBuilder& b);

// --- GPhaseOp ------------------------------------------------------------- //

SmallVector<Value> globalPhase(QCProgramBuilder& b);

/// Creates a circuit with just a global phase and a single measured qubit.
Value globalPhaseAndMeasure(QCProgramBuilder& b);

Value singleControlledGlobalPhase(QCProgramBuilder& b);

Value multipleControlledGlobalPhase(QCProgramBuilder& b);

Value nestedControlledGlobalPhase(QCProgramBuilder& b);

Value trivialControlledGlobalPhase(QCProgramBuilder& b);

SmallVector<Value> inverseGlobalPhase(QCProgramBuilder& b);

Value inverseMultipleControlledGlobalPhase(QCProgramBuilder& b);

// --- IdOp ----------------------------------------------------------------- //

Value identity(QCProgramBuilder& b);

Value singleControlledIdentity(QCProgramBuilder& b);

/// Creates an identity gate on a single qubit in a two-qubit register.
Value twoQubitsOneIdentity(QCProgramBuilder& b);

/// Creates an identity gate on a single qubit in a three-qubit register.
Value threeQubitsOneIdentity(QCProgramBuilder& b);

Value multipleControlledIdentity(QCProgramBuilder& b);

/// Creates a barrier operation on a single qubit in a two-qubit register.
Value twoQubitsOneBarrier(QCProgramBuilder& b);

Value nestedControlledIdentity(QCProgramBuilder& b);

Value inverseIdentity(QCProgramBuilder& b);

Value inverseMultipleControlledIdentity(QCProgramBuilder& b);

/// Creates a circuit with pow(2.0) wrapping id (should pass through).
Value powId(QCProgramBuilder& b);

// --- XOp ------------------------------------------------------------------ //

Value x(QCProgramBuilder& b);

Value singleControlledX(QCProgramBuilder& b);

Value multipleControlledX(QCProgramBuilder& b);

Value nestedControlledX(QCProgramBuilder& b);

Value trivialControlledX(QCProgramBuilder& b);

Value repeatedControlledX(QCProgramBuilder& b);

Value inverseX(QCProgramBuilder& b);

Value inverseMultipleControlledX(QCProgramBuilder& b);

/// Creates a circuit with pow(0.5) wrapping an X gate (folds to gphase + RX).
Value powHalfX(QCProgramBuilder& b);

/// Creates the reference for powHalfX: sx (X^(1/2) = SX exactly).
Value powHalfXRef(QCProgramBuilder& b);

// --- YOp ------------------------------------------------------------------ //

Value y(QCProgramBuilder& b);

Value singleControlledY(QCProgramBuilder& b);

Value multipleControlledY(QCProgramBuilder& b);

// --- ZOp ------------------------------------------------------------------ //

Value z(QCProgramBuilder& b);

Value singleControlledZ(QCProgramBuilder& b);

Value multipleControlledZ(QCProgramBuilder& b);

// --- HOp ------------------------------------------------------------------ //

Value h(QCProgramBuilder& b);

Value singleControlledH(QCProgramBuilder& b);

Value multipleControlledH(QCProgramBuilder& b);

Value hWithoutRegister(QCProgramBuilder& b);

// --- SOp ------------------------------------------------------------------ //

Value s(QCProgramBuilder& b);

Value singleControlledS(QCProgramBuilder& b);

Value multipleControlledS(QCProgramBuilder& b);

Value inverseS(QCProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping an S gate (folds to P(π) = Z).
Value powTwoS(QCProgramBuilder& b);

/// Creates a circuit with pow(1/3) wrapping an S gate (default: p(π/6)).
Value powThirdS(QCProgramBuilder& b);

/// Creates the reference for powThirdS: p(π/6).
Value powThirdSRef(QCProgramBuilder& b);

// --- SdgOp ---------------------------------------------------------------- //

Value sdg(QCProgramBuilder& b);

Value singleControlledSdg(QCProgramBuilder& b);

Value multipleControlledSdg(QCProgramBuilder& b);

// --- TOp ------------------------------------------------------------------ //

Value t_(QCProgramBuilder& b); // NOLINT(*-identifier-naming)

Value singleControlledT(QCProgramBuilder& b);

Value multipleControlledT(QCProgramBuilder& b);

Value inverseT(QCProgramBuilder& b);

// --- TdgOp ---------------------------------------------------------------- //

Value tdg(QCProgramBuilder& b);

Value singleControlledTdg(QCProgramBuilder& b);

Value multipleControlledTdg(QCProgramBuilder& b);

// --- SXOp ----------------------------------------------------------------- //

Value sx(QCProgramBuilder& b);

Value singleControlledSx(QCProgramBuilder& b);

Value multipleControlledSx(QCProgramBuilder& b);

// --- SXdgOp --------------------------------------------------------------- //

Value sxdg(QCProgramBuilder& b);

Value singleControlledSxdg(QCProgramBuilder& b);

Value multipleControlledSxdg(QCProgramBuilder& b);

// --- RXOp ----------------------------------------------------------------- //

Value rx(QCProgramBuilder& b);

Value singleControlledRx(QCProgramBuilder& b);

Value multipleControlledRx(QCProgramBuilder& b);

// --- RYOp ----------------------------------------------------------------- //

Value ry(QCProgramBuilder& b);

Value singleControlledRy(QCProgramBuilder& b);

Value multipleControlledRy(QCProgramBuilder& b);

// --- RZOp ----------------------------------------------------------------- //

Value rz(QCProgramBuilder& b);

Value singleControlledRz(QCProgramBuilder& b);

Value multipleControlledRz(QCProgramBuilder& b);

// --- POp ------------------------------------------------------------------ //

Value p(QCProgramBuilder& b);

Value singleControlledP(QCProgramBuilder& b);

Value multipleControlledP(QCProgramBuilder& b);

// --- ROp ------------------------------------------------------------------ //

Value r(QCProgramBuilder& b);

Value singleControlledR(QCProgramBuilder& b);

Value multipleControlledR(QCProgramBuilder& b);

// --- U2Op ----------------------------------------------------------------- //

Value u2(QCProgramBuilder& b);

Value singleControlledU2(QCProgramBuilder& b);

Value multipleControlledU2(QCProgramBuilder& b);

// --- UOp ------------------------------------------------------------------ //

Value u(QCProgramBuilder& b);

Value singleControlledU(QCProgramBuilder& b);

Value multipleControlledU(QCProgramBuilder& b);

Value inverseU(QCProgramBuilder& b);

// --- SWAPOp --------------------------------------------------------------- //

Value swap(QCProgramBuilder& b);

Value singleControlledSwap(QCProgramBuilder& b);

Value multipleControlledSwap(QCProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping a SWAP gate (even hermitian → erase).
Value powEvenSwap(QCProgramBuilder& b);

/// Creates a circuit with pow(3) wrapping a SWAP gate (odd hermitian → SWAP).
Value powOddSwap(QCProgramBuilder& b);

// --- iSWAPOp -------------------------------------------------------------- //

Value iswap(QCProgramBuilder& b);

Value singleControlledIswap(QCProgramBuilder& b);

Value multipleControlledIswap(QCProgramBuilder& b);

Value inverseIswap(QCProgramBuilder& b);

Value inverseMultipleControlledIswap(QCProgramBuilder& b);

/// Creates a circuit with pow(0.5) wrapping an iSWAP gate (folds to
/// xx_plus_yy(-π/2, 0)).
Value powHalfIswap(QCProgramBuilder& b);

/// Creates the reference for powHalfIswap: xx_plus_yy(-π/2, 0) directly.
Value powHalfIswapRef(QCProgramBuilder& b);

// --- DCXOp ---------------------------------------------------------------- //

Value dcx(QCProgramBuilder& b);

Value singleControlledDcx(QCProgramBuilder& b);

Value multipleControlledDcx(QCProgramBuilder& b);

Value inverseDcx(QCProgramBuilder& b);

Value inverseMultipleControlledDcx(QCProgramBuilder& b);

// --- ECROp ---------------------------------------------------------------- //

Value ecr(QCProgramBuilder& b);

Value singleControlledEcr(QCProgramBuilder& b);

Value multipleControlledEcr(QCProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping an ECR gate (even hermitian → erase).
Value powEvenEcr(QCProgramBuilder& b);

// --- RXXOp ---------------------------------------------------------------- //

Value rxx(QCProgramBuilder& b);

Value singleControlledRxx(QCProgramBuilder& b);

Value multipleControlledRxx(QCProgramBuilder& b);

Value tripleControlledRxx(QCProgramBuilder& b);

Value fourControlledRxx(QCProgramBuilder& b);

// --- RYYOp ---------------------------------------------------------------- //

Value ryy(QCProgramBuilder& b);

Value singleControlledRyy(QCProgramBuilder& b);

Value multipleControlledRyy(QCProgramBuilder& b);

// --- RZXOp ---------------------------------------------------------------- //

Value rzx(QCProgramBuilder& b);

Value singleControlledRzx(QCProgramBuilder& b);

Value multipleControlledRzx(QCProgramBuilder& b);

// --- RZZOp ---------------------------------------------------------------- //

Value rzz(QCProgramBuilder& b);

Value singleControlledRzz(QCProgramBuilder& b);

Value multipleControlledRzz(QCProgramBuilder& b);

// --- XXPlusYYOp ----------------------------------------------------------- //

Value xxPlusYY(QCProgramBuilder& b);

Value singleControlledXxPlusYY(QCProgramBuilder& b);

Value multipleControlledXxPlusYY(QCProgramBuilder& b);

// --- XXMinusYYOp ---------------------------------------------------------- //

Value xxMinusYY(QCProgramBuilder& b);

Value singleControlledXxMinusYY(QCProgramBuilder& b);

Value multipleControlledXxMinusYY(QCProgramBuilder& b);

// --- RCCXOp --------------------------------------------------------------- //

Value rccx(QCProgramBuilder& b);

Value singleControlledRccx(QCProgramBuilder& b);

Value multipleControlledRccx(QCProgramBuilder& b);

// --- BarrierOp ------------------------------------------------------------ //

Value barrier(QCProgramBuilder& b);

Value barrierTwoQubits(QCProgramBuilder& b);

Value barrierMultipleQubits(QCProgramBuilder& b);

Value singleControlledBarrier(QCProgramBuilder& b);

Value inverseBarrier(QCProgramBuilder& b);

/// Creates a circuit with pow(2.0) wrapping barrier (should pass through).
Value powBarrier(QCProgramBuilder& b);

// --- CtrlOp --------------------------------------------------------------- //

Value trivialCtrl(QCProgramBuilder& b);

Value emptyCtrl(QCProgramBuilder& b);

Value nestedCtrl(QCProgramBuilder& b);

Value tripleNestedCtrl(QCProgramBuilder& b);

/// Creates a circuit with double nested ctrl modifiers with two qubits each.
Value doubleNestedCtrlTwoQubits(QCProgramBuilder& b);

/// Creates a circuit with control modifiers interleaved by an inverse modifier.
Value ctrlInvSandwich(QCProgramBuilder& b);

Value ctrlTwo(QCProgramBuilder& b);

/// Creates a circuit with a control modifier applied to three gates that use
/// the targets out of order, repeat one of them, and swap the qubits of a
/// two-qubit gate.
Value ctrlThree(QCProgramBuilder& b);

/// Creates a circuit with a control modifier applied to a controlled and a
/// non-controlled gate.
Value ctrlTwoMixed(QCProgramBuilder& b);

Value nestedCtrlTwo(QCProgramBuilder& b);

/// Creates a circuit with a control modifier applied to a inverse modifier
/// applied to two gates.
Value ctrlInvTwo(QCProgramBuilder& b);

/// Exercises modifier-body reuse with reordered control and target aliases.
Value modifierBodyReuseReordered(QCProgramBuilder& b);

/// Canonical reference for modifierBodyReuseReordered.
Value modifierBodyReuseReorderedRef(QCProgramBuilder& b);

// --- InvOp ---------------------------------------------------------------- //

Value emptyInv(QCProgramBuilder& b);

Value emptyPow(QCProgramBuilder& b);

Value nestedInv(QCProgramBuilder& b);

Value tripleNestedInv(QCProgramBuilder& b);

/// Creates a circuit with inverse modifiers interleaved by a control modifier.
Value invCtrlSandwich(QCProgramBuilder& b);

Value invTwo(QCProgramBuilder& b);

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

SmallVector<Value> ifElse(QCProgramBuilder& b);

SmallVector<Value> ifTwoQubits(QCProgramBuilder& b);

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

Value indexSwitchMultiCase(QCProgramBuilder& b);

// --- WhileOp -------------------------------------------------------------- //

Value simpleWhileReset(QCProgramBuilder& b);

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
