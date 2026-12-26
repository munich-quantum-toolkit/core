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

namespace mlir::qco {
class QCOProgramBuilder;

SmallVector<Value> emptyQCO(QCOProgramBuilder& builder);

/// Calls a reusable unitary rotation.
Value reusableUnitaryFunction(QCOProgramBuilder& b);

/// Calls a reusable reset function.
Value reusableResetFunction(QCOProgramBuilder& b);

// --- Qubit Management ----------------------------------------------------- //

Value allocQubit(QCOProgramBuilder& b);

/// Allocates two individual qubits.
Value alloc2Qubits(QCOProgramBuilder& b);

SmallVector<Value> allocQubitNoMeasure(QCOProgramBuilder& b);

Value alloc1QubitRegister(QCOProgramBuilder& b);

Value alloc2QubitRegister(QCOProgramBuilder& b);

Value alloc3QubitRegister(QCOProgramBuilder& b);

/// Allocates two inline qubits.
Value staticQubits(QCOProgramBuilder& b);

/// Allocates two inline qubits without measuring them.
SmallVector<Value> staticQubitsNoMeasure(QCOProgramBuilder& b);

/// Allocates two static qubits and applies operations.
Value staticQubitsWithOps(QCOProgramBuilder& b);

/// Allocates two static qubits and applies parametric gates.
Value staticQubitsWithParametricOps(QCOProgramBuilder& b);

/// Allocates two static qubits and applies a two-target gate.
Value staticQubitsWithTwoTargetOps(QCOProgramBuilder& b);

/// Allocates two static qubits and applies a controlled gate.
Value staticQubitsWithCtrl(QCOProgramBuilder& b);

/// Allocates a static qubit and applies an inverse modifier.
Value staticQubitsWithInv(QCOProgramBuilder& b);

/// Allocates and explicitly sinks a single qubit.
SmallVector<Value> allocSinkPair(QCOProgramBuilder& b);

/// Allocates two qubits and performs a set of dead gates on them.
SmallVector<Value> deadGatesProgram(QCOProgramBuilder& b);

/// Allocates a qubit and uses a bunch of dead gates together with ResetOps.
SmallVector<Value> deadGatesResetProgram(QCOProgramBuilder& b);

/// Allocates two qubits and performs a set of dead gates on them, including
/// `if` operations.
Value deadGatesWithIfOpProgram(QCOProgramBuilder& b);

/// Allocates two qubits and performs only non-dead `if` operations.
Value deadGatesWithIfOpSimplified(QCOProgramBuilder& b);

// --- Invalid / mixed addressing (unit tests) --------------------------------

/// Triggers a fatal error by allocating a qubit after a static one.
Value mixedStaticThenDynamicQubit(QCOProgramBuilder& b);

/// Triggers a fatal error by using a static qubit after a dynamic register.
Value mixedDynamicRegisterThenStaticQubit(QCOProgramBuilder& b);

// --- MeasureOp ------------------------------------------------------------ //

Value singleMeasurementToSingleBit(QCOProgramBuilder& b);

Value repeatedMeasurementToSameBit(QCOProgramBuilder& b);

SmallVector<Value> repeatedMeasurementToDifferentBits(QCOProgramBuilder& b);

/// Measures multiple qubits into multiple classical bits.
SmallVector<Value>
multipleClassicalRegistersAndMeasurements(QCOProgramBuilder& b);

/// Measures one bit of a two-bit register.
Value partialMeasurementToRegister(QCOProgramBuilder& b);

/// Measures qubits into a classical register at a dynamic bit index.
Value dynamicallyIndexedMeasurement(QCOProgramBuilder& b);

/// Measures a single qubit into a single classical bit, without explicitly
/// allocating a quantum or classical register.
Value measurementWithoutRegisters(QCOProgramBuilder& b);

// --- ResetOp -------------------------------------------------------------- //

Value resetQubitWithoutOp(QCOProgramBuilder& b);

Value resetMultipleQubitsWithoutOp(QCOProgramBuilder& b);

Value repeatedResetWithoutOp(QCOProgramBuilder& b);

SmallVector<Value> resetQubitAfterSingleOp(QCOProgramBuilder& b);

SmallVector<Value> resetMultipleQubitsAfterSingleOp(QCOProgramBuilder& b);

SmallVector<Value> repeatedResetAfterSingleOp(QCOProgramBuilder& b);

// --- GPhaseOp ------------------------------------------------------------- //

SmallVector<Value> globalPhase(QCOProgramBuilder& b);

Value singleControlledGlobalPhase(QCOProgramBuilder& b);

Value multipleControlledGlobalPhase(QCOProgramBuilder& b);

SmallVector<Value> inverseGlobalPhase(QCOProgramBuilder& b);

Value inverseMultipleControlledGlobalPhase(QCOProgramBuilder& b);

/// Creates a circuit with pow(3.0) wrapping a global-phase gate (scales θ).
SmallVector<Value> powGphaseScaled(QCOProgramBuilder& b);

/// Creates the reference for powGphaseScaled: gphase(3*0.123).
SmallVector<Value> powGphaseScaledRef(QCOProgramBuilder& b);

/// Creates a circuit with pow(-3.0) wrapping gphase (negative exponent).
SmallVector<Value> negPowGphase(QCOProgramBuilder& b);

/// Reference for negPowGphase: gphase(-3.0 * 0.123).
SmallVector<Value> negPowGphaseRef(QCOProgramBuilder& b);

// --- IdOp ----------------------------------------------------------------- //

Value identity(QCOProgramBuilder& b);

Value singleControlledIdentity(QCOProgramBuilder& b);

Value multipleControlledIdentity(QCOProgramBuilder& b);

Value nestedControlledIdentity(QCOProgramBuilder& b);

Value trivialControlledIdentity(QCOProgramBuilder& b);

Value inverseIdentity(QCOProgramBuilder& b);

Value inverseMultipleControlledIdentity(QCOProgramBuilder& b);

/// Creates a circuit with pow(2.0) wrapping id (should pass through).
Value powId(QCOProgramBuilder& b);

// --- XOp ------------------------------------------------------------------ //

Value x(QCOProgramBuilder& b);

Value singleControlledX(QCOProgramBuilder& b);

Value multipleControlledX(QCOProgramBuilder& b);

Value nestedControlledX(QCOProgramBuilder& b);

Value trivialControlledX(QCOProgramBuilder& b);

Value repeatedControlledX(QCOProgramBuilder& b);

Value inverseX(QCOProgramBuilder& b);

Value inverseMultipleControlledX(QCOProgramBuilder& b);

Value twoX(QCOProgramBuilder& b);

Value controlledTwoX(QCOProgramBuilder& b);

Value inverseTwoX(QCOProgramBuilder& b);

Value inverseGphaseX(QCOProgramBuilder& b);

Value inverseGphaseBarrier(QCOProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to two consecutive
/// barriers.
Value inverseTwoBarriersInInv(QCOProgramBuilder& b);

/// Creates a circuit with pow(0.5) wrapping an X gate (folds to gphase + RX).
Value powHalfX(QCOProgramBuilder& b);

/// Creates the reference for powHalfX: sx (X^(1/2) = SX exactly).
Value powHalfXRef(QCOProgramBuilder& b);

/// Creates a circuit with pow(-0.5) wrapping an X gate (r == -0.5 → sxdg).
Value powNegHalfX(QCOProgramBuilder& b);

/// Creates a circuit with pow(1/3) wrapping an X gate (general: gphase + rx).
Value powThirdX(QCOProgramBuilder& b);

/// Creates the reference for powThirdX: gphase(π/6) + rx(π/3).
Value powThirdXRef(QCOProgramBuilder& b);

// --- YOp ------------------------------------------------------------------ //

Value y(QCOProgramBuilder& b);

Value singleControlledY(QCOProgramBuilder& b);

Value multipleControlledY(QCOProgramBuilder& b);

Value inverseY(QCOProgramBuilder& b);

Value twoY(QCOProgramBuilder& b);

/// Creates a circuit with pow(0.5) wrapping a Y gate (folds to gphase + RY).
Value powHalfY(QCOProgramBuilder& b);

/// Creates the reference for powHalfY: gphase(π/4) followed by ry(π/2).
Value powHalfYRef(QCOProgramBuilder& b);

// --- ZOp ------------------------------------------------------------------ //

Value z(QCOProgramBuilder& b);

Value singleControlledZ(QCOProgramBuilder& b);

Value multipleControlledZ(QCOProgramBuilder& b);

Value inverseZ(QCOProgramBuilder& b);

Value twoZ(QCOProgramBuilder& b);

/// Creates a circuit with pow(0.5) wrapping a Z gate (folds to P(π/2) = S).
Value powHalfZ(QCOProgramBuilder& b);

/// Creates a circuit with pow(1.5) wrapping a Z gate.
///
/// Exercises normalizeAngle past π (1.5π normalises to -π/2 → sdg).
Value powThreeHalvesZ(QCOProgramBuilder& b);

/// Creates a circuit with pow(1/3) wrapping a Z gate (falls through to P gate).
Value powThirdZ(QCOProgramBuilder& b);

/// Creates the reference for powThirdZ: p(π/3).
Value powThirdZRef(QCOProgramBuilder& b);

// --- HOp ------------------------------------------------------------------ //

Value h(QCOProgramBuilder& b);

Value singleControlledH(QCOProgramBuilder& b);

Value multipleControlledH(QCOProgramBuilder& b);

Value inverseH(QCOProgramBuilder& b);

Value twoH(QCOProgramBuilder& b);

Value hWithoutRegister(QCOProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping an H gate (even hermitian → erase).
Value powEvenH(QCOProgramBuilder& b);

/// Creates a circuit with pow(3) wrapping an H gate (odd hermitian → H).
Value powOddH(QCOProgramBuilder& b);

// --- SOp ------------------------------------------------------------------ //

Value s(QCOProgramBuilder& b);

Value singleControlledS(QCOProgramBuilder& b);

Value multipleControlledS(QCOProgramBuilder& b);

Value inverseS(QCOProgramBuilder& b);

Value sThenSdg(QCOProgramBuilder& b);

Value twoS(QCOProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping an S gate (folds to P(π) = Z).
Value powTwoS(QCOProgramBuilder& b);

/// Creates a circuit with pow(4.0) wrapping an S gate.
///
/// Exercises tryReplaceWithNamedPhaseGate erase path (angle=2π → identity).
Value powFourS(QCOProgramBuilder& b);

/// Creates a circuit with pow(0.5) wrapping an S gate.
///
/// Exercises tryReplaceWithNamedPhaseGate TOp path (angle=π/4 → t).
Value powHalfS(QCOProgramBuilder& b);

/// Creates a circuit with pow(1/3) wrapping an S gate (default: p(π/6)).
Value powThirdS(QCOProgramBuilder& b);

/// Creates the reference for powThirdS: p(π/6).
Value powThirdSRef(QCOProgramBuilder& b);

// --- SdgOp ---------------------------------------------------------------- //

Value sdg(QCOProgramBuilder& b);

Value singleControlledSdg(QCOProgramBuilder& b);

Value multipleControlledSdg(QCOProgramBuilder& b);

Value inverseSdg(QCOProgramBuilder& b);

Value sdgThenS(QCOProgramBuilder& b);

Value twoSdg(QCOProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping an Sdg gate (folds to P(-π) = Z).
Value powTwoSdg(QCOProgramBuilder& b);

/// Creates a circuit with pow(0.5) wrapping an Sdg gate.
///
/// Exercises tryReplaceWithNamedPhaseGate TdgOp path (angle=-π/4 → tdg).
Value powHalfSdg(QCOProgramBuilder& b);

/// Creates a circuit with pow(1/3) wrapping an Sdg gate (default: p(-π/6)).
Value powThirdSdg(QCOProgramBuilder& b);

/// Creates the reference for powThirdSdg: p(-π/6).
Value powThirdSdgRef(QCOProgramBuilder& b);

// --- TOp ------------------------------------------------------------------ //

Value t_(QCOProgramBuilder& b); // NOLINT(*-identifier-naming)

Value singleControlledT(QCOProgramBuilder& b);

Value multipleControlledT(QCOProgramBuilder& b);

Value inverseT(QCOProgramBuilder& b);

Value tThenTdg(QCOProgramBuilder& b);

Value twoT(QCOProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping a T gate (folds to P(π/2) = S).
Value powTwoT(QCOProgramBuilder& b);

/// Creates a circuit with pow(1/3) wrapping a T gate (default: p(π/12)).
Value powThirdT(QCOProgramBuilder& b);

/// Creates the reference for powThirdT: p(π/12).
Value powThirdTRef(QCOProgramBuilder& b);

// --- TdgOp ---------------------------------------------------------------- //

Value tdg(QCOProgramBuilder& b);

Value singleControlledTdg(QCOProgramBuilder& b);

Value multipleControlledTdg(QCOProgramBuilder& b);

Value inverseTdg(QCOProgramBuilder& b);

Value tdgThenT(QCOProgramBuilder& b);

Value twoTdg(QCOProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping a Tdg gate (folds to P(-π/2) = Sdg).
Value powTwoTdg(QCOProgramBuilder& b);

/// Creates a circuit with pow(1/3) wrapping a Tdg gate (default: p(-π/12)).
Value powThirdTdg(QCOProgramBuilder& b);

/// Creates the reference for powThirdTdg: p(-π/12).
Value powThirdTdgRef(QCOProgramBuilder& b);

// --- SXOp ----------------------------------------------------------------- //

Value sx(QCOProgramBuilder& b);

Value singleControlledSx(QCOProgramBuilder& b);

Value multipleControlledSx(QCOProgramBuilder& b);

Value inverseSx(QCOProgramBuilder& b);

Value sxThenSxdg(QCOProgramBuilder& b);

Value twoSx(QCOProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping an SX gate (folds to X: SX^2 = X).
Value powTwoSx(QCOProgramBuilder& b);

/// Creates the reference for powTwoSx: x (SX^2 = X exactly).
Value powTwoSxRef(QCOProgramBuilder& b);

/// Creates a circuit with pow(1/3) wrapping an SX gate (default: gphase+rx).
Value powThirdSx(QCOProgramBuilder& b);

/// Creates the reference for powThirdSx: gphase(π/12) + rx(π/6).
Value powThirdSxRef(QCOProgramBuilder& b);

// --- SXdgOp --------------------------------------------------------------- //

Value sxdg(QCOProgramBuilder& b);

Value singleControlledSxdg(QCOProgramBuilder& b);

Value multipleControlledSxdg(QCOProgramBuilder& b);

Value inverseSxdg(QCOProgramBuilder& b);

Value sxdgThenSx(QCOProgramBuilder& b);

Value twoSxdg(QCOProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping an SXdg gate (folds to X: SXdg^2 =
/// X).
Value powTwoSxdg(QCOProgramBuilder& b);

/// Creates the reference for powTwoSxdg: x (SXdg^2 = X exactly).
Value powTwoSxdgRef(QCOProgramBuilder& b);

/// Creates a circuit with pow(1/3) wrapping an SXdg gate (default: gphase+rx).
Value powThirdSxdg(QCOProgramBuilder& b);

/// Creates the reference for powThirdSxdg: gphase(-π/12) + rx(-π/6).
Value powThirdSxdgRef(QCOProgramBuilder& b);

// --- RXOp ----------------------------------------------------------------- //

Value rx(QCOProgramBuilder& b);

Value singleControlledRx(QCOProgramBuilder& b);

Value multipleControlledRx(QCOProgramBuilder& b);

Value inverseRx(QCOProgramBuilder& b);

Value twoRxOppositePhase(QCOProgramBuilder& b);

Value rxPiOver2(QCOProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping rx(0.123) (folds to rx(0.246)).
Value powRxScaled(QCOProgramBuilder& b);

/// Creates the reference for powRxScaled: rx(0.246) directly.
Value rxScaled(QCOProgramBuilder& b);

// --- RYOp ----------------------------------------------------------------- //

Value ry(QCOProgramBuilder& b);

Value singleControlledRy(QCOProgramBuilder& b);

Value multipleControlledRy(QCOProgramBuilder& b);

Value inverseRy(QCOProgramBuilder& b);

Value twoRyOppositePhase(QCOProgramBuilder& b);

Value ryPiOver2(QCOProgramBuilder& b);

// --- RZOp ----------------------------------------------------------------- //

Value rz(QCOProgramBuilder& b);

Value singleControlledRz(QCOProgramBuilder& b);

Value multipleControlledRz(QCOProgramBuilder& b);

Value inverseRz(QCOProgramBuilder& b);

Value twoRzOppositePhase(QCOProgramBuilder& b);

// --- POp ------------------------------------------------------------------ //

Value p(QCOProgramBuilder& b);

Value singleControlledP(QCOProgramBuilder& b);

Value multipleControlledP(QCOProgramBuilder& b);

Value inverseP(QCOProgramBuilder& b);

Value twoPOppositePhase(QCOProgramBuilder& b);

// --- ROp ------------------------------------------------------------------ //

Value r(QCOProgramBuilder& b);

Value singleControlledR(QCOProgramBuilder& b);

Value multipleControlledR(QCOProgramBuilder& b);

Value inverseR(QCOProgramBuilder& b);

/// Creates a circuit with pow(3.0) wrapping an R gate (scales θ, preserves φ).
Value powRScaled(QCOProgramBuilder& b);

/// Creates the reference for powRScaled: r(3*0.123, 0.456).
Value powRScaledRef(QCOProgramBuilder& b);

Value canonicalizeRToRx(QCOProgramBuilder& b);

Value canonicalizeRToRy(QCOProgramBuilder& b);

/// Creates a circuit with two R gates in a row with the same `phi`.
Value twoR(QCOProgramBuilder& b);

// --- U2Op ----------------------------------------------------------------- //

Value u2(QCOProgramBuilder& b);

Value singleControlledU2(QCOProgramBuilder& b);

Value multipleControlledU2(QCOProgramBuilder& b);

Value canonicalizeU2ToH(QCOProgramBuilder& b);

Value canonicalizeU2ToRx(QCOProgramBuilder& b);

Value canonicalizeU2ToRy(QCOProgramBuilder& b);

// --- UOp ------------------------------------------------------------------ //

Value u(QCOProgramBuilder& b);

Value singleControlledU(QCOProgramBuilder& b);

Value multipleControlledU(QCOProgramBuilder& b);

Value inverseU(QCOProgramBuilder& b);

Value canonicalizeUToP(QCOProgramBuilder& b);

Value canonicalizeUToRx(QCOProgramBuilder& b);

Value canonicalizeUToRy(QCOProgramBuilder& b);

Value canonicalizeUToU2(QCOProgramBuilder& b);

// --- SWAPOp --------------------------------------------------------------- //

Value swap(QCOProgramBuilder& b);

Value singleControlledSwap(QCOProgramBuilder& b);

Value multipleControlledSwap(QCOProgramBuilder& b);

Value inverseSwap(QCOProgramBuilder& b);

Value twoSwap(QCOProgramBuilder& b);

Value twoSwapSwappedTargets(QCOProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping a SWAP gate (even hermitian → erase).
Value powEvenSwap(QCOProgramBuilder& b);

/// Creates a circuit with pow(3) wrapping a SWAP gate (odd hermitian → SWAP).
Value powOddSwap(QCOProgramBuilder& b);

// --- iSWAPOp -------------------------------------------------------------- //

Value iswap(QCOProgramBuilder& b);

Value singleControlledIswap(QCOProgramBuilder& b);

Value multipleControlledIswap(QCOProgramBuilder& b);

Value inverseIswap(QCOProgramBuilder& b);

Value inverseMultipleControlledIswap(QCOProgramBuilder& b);

/// Creates a circuit with pow(0.5) wrapping an iSWAP gate (folds to
/// xx_plus_yy(-π/2, 0)).
Value powHalfIswap(QCOProgramBuilder& b);

/// Creates the reference for powHalfIswap: xx_plus_yy(-π/2, 0) directly.
Value powHalfIswapRef(QCOProgramBuilder& b);

// --- DCXOp ---------------------------------------------------------------- //

Value dcx(QCOProgramBuilder& b);

Value singleControlledDcx(QCOProgramBuilder& b);

Value multipleControlledDcx(QCOProgramBuilder& b);

Value inverseDcx(QCOProgramBuilder& b);

Value inverseMultipleControlledDcx(QCOProgramBuilder& b);

Value twoDcxSwappedTargets(QCOProgramBuilder& b);

// --- ECROp ---------------------------------------------------------------- //

Value ecr(QCOProgramBuilder& b);

Value singleControlledEcr(QCOProgramBuilder& b);

Value multipleControlledEcr(QCOProgramBuilder& b);

Value inverseEcr(QCOProgramBuilder& b);

Value twoEcr(QCOProgramBuilder& b);

/// Creates a circuit with pow(2) wrapping an ECR gate (even hermitian → erase).
Value powEvenEcr(QCOProgramBuilder& b);

/// Creates a circuit with pow(3) wrapping an ECR gate (odd hermitian → ECR).
Value powOddEcr(QCOProgramBuilder& b);

// --- RXXOp ---------------------------------------------------------------- //

Value rxx(QCOProgramBuilder& b);

Value singleControlledRxx(QCOProgramBuilder& b);

Value multipleControlledRxx(QCOProgramBuilder& b);

Value inverseRxx(QCOProgramBuilder& b);

Value inverseMultipleControlledRxx(QCOProgramBuilder& b);

Value tripleControlledRxx(QCOProgramBuilder& b);

Value fourControlledRxx(QCOProgramBuilder& b);

Value twoRxx(QCOProgramBuilder& b);

Value twoRxxSwappedTargets(QCOProgramBuilder& b);

Value twoRxxOppositePhase(QCOProgramBuilder& b);

Value twoRxxOppositePhaseSwappedTargets(QCOProgramBuilder& b);

// --- RYYOp ---------------------------------------------------------------- //

Value ryy(QCOProgramBuilder& b);

Value singleControlledRyy(QCOProgramBuilder& b);

Value multipleControlledRyy(QCOProgramBuilder& b);

Value inverseRyy(QCOProgramBuilder& b);

Value twoRyy(QCOProgramBuilder& b);

Value twoRyySwappedTargets(QCOProgramBuilder& b);

Value twoRyyOppositePhase(QCOProgramBuilder& b);

Value twoRyyOppositePhaseSwappedTargets(QCOProgramBuilder& b);

// --- RZXOp ---------------------------------------------------------------- //

Value rzx(QCOProgramBuilder& b);

Value singleControlledRzx(QCOProgramBuilder& b);

Value multipleControlledRzx(QCOProgramBuilder& b);

Value inverseRzx(QCOProgramBuilder& b);

Value twoRzxOppositePhase(QCOProgramBuilder& b);

// --- RZZOp ---------------------------------------------------------------- //

Value rzz(QCOProgramBuilder& b);

Value singleControlledRzz(QCOProgramBuilder& b);

Value multipleControlledRzz(QCOProgramBuilder& b);

Value inverseRzz(QCOProgramBuilder& b);

Value twoRzz(QCOProgramBuilder& b);

Value twoRzzSwappedTargets(QCOProgramBuilder& b);

Value twoRzzOppositePhase(QCOProgramBuilder& b);

Value twoRzzOppositePhaseSwappedTargets(QCOProgramBuilder& b);

// --- XXPlusYYOp ----------------------------------------------------------- //

Value xxPlusYY(QCOProgramBuilder& b);

Value singleControlledXxPlusYY(QCOProgramBuilder& b);

Value multipleControlledXxPlusYY(QCOProgramBuilder& b);

Value inverseXxPlusYY(QCOProgramBuilder& b);

/// Creates a circuit with pow(3.0) wrapping an XX+YY gate (scales θ).
Value powXxPlusYYScaled(QCOProgramBuilder& b);

/// Creates the reference for powXxPlusYYScaled: xx_plus_yy(3*0.123, 0.456).
Value powXxPlusYYScaledRef(QCOProgramBuilder& b);

Value twoXxPlusYYOppositePhase(QCOProgramBuilder& b);

// --- XXMinusYYOp ---------------------------------------------------------- //

Value xxMinusYY(QCOProgramBuilder& b);

Value singleControlledXxMinusYY(QCOProgramBuilder& b);

Value multipleControlledXxMinusYY(QCOProgramBuilder& b);

Value inverseXxMinusYY(QCOProgramBuilder& b);

/// Creates a circuit with pow(3.0) wrapping an XX-YY gate (scales θ).
Value powXxMinusYYScaled(QCOProgramBuilder& b);

/// Creates the reference for powXxMinusYYScaled: xx_minus_yy(3*0.123, 0.456).
Value powXxMinusYYScaledRef(QCOProgramBuilder& b);

Value twoXxMinusYYOppositePhase(QCOProgramBuilder& b);

Value twoXxMinusYYSwappedTargets(QCOProgramBuilder& b);

// --- RCCXOp --------------------------------------------------------------- //

Value rccx(QCOProgramBuilder& b);

/// Creates a circuit with pow(2.0) wrapping an RCCX gate.
Value powEvenRccx(QCOProgramBuilder& b);

/// Creates a circuit with pow(3.0) wrapping an RCCX gate.
Value powOddRccx(QCOProgramBuilder& b);

Value twoRccx(QCOProgramBuilder& b);

Value singleControlledRccx(QCOProgramBuilder& b);

Value multipleControlledRccx(QCOProgramBuilder& b);

Value nestedControlledRccx(QCOProgramBuilder& b);

Value inverseRccx(QCOProgramBuilder& b);

// --- BarrierOp ------------------------------------------------------------ //

Value barrier(QCOProgramBuilder& b);

Value barrierTwoQubits(QCOProgramBuilder& b);

Value barrierMultipleQubits(QCOProgramBuilder& b);

Value singleControlledBarrier(QCOProgramBuilder& b);

Value inverseBarrier(QCOProgramBuilder& b);

/// Creates a circuit with pow(2.0) wrapping barrier (should pass through).
Value powBarrier(QCOProgramBuilder& b);

/// Creates a circuit with two barriers in a row with overlapping qubits.
Value twoBarrier(QCOProgramBuilder& b);

// --- CtrlOp --------------------------------------------------------------- //

Value trivialCtrl(QCOProgramBuilder& b);

Value emptyCtrl(QCOProgramBuilder& b);

Value nestedCtrl(QCOProgramBuilder& b);

Value tripleNestedCtrl(QCOProgramBuilder& b);

/// Creates a circuit with double nested ctrl modifiers with two qubits each.
Value doubleNestedCtrlTwoQubits(QCOProgramBuilder& b);

/// Creates a circuit with control modifiers interleaved by an inverse modifier.
Value ctrlInvSandwich(QCOProgramBuilder& b);

Value ctrlTwo(QCOProgramBuilder& b);

/// Creates the reference for `ctrlTwo` after unrolling.
Value ctrlTwoUnrolled(QCOProgramBuilder& b);

/// Creates a circuit with a control modifier applied to three gates that use
/// the targets out of order, repeat one of them, and swap the qubits of a
/// two-qubit gate.
Value ctrlThree(QCOProgramBuilder& b);

/// Creates a circuit with a control modifier applied to a controlled and a
/// non-controlled gate.
Value ctrlTwoMixed(QCOProgramBuilder& b);

Value nestedCtrlTwo(QCOProgramBuilder& b);

/// Creates a circuit with a control modifier applied to an inverse modifier
/// applied to two gates.
Value ctrlInvTwo(QCOProgramBuilder& b);

// --- InvOp ---------------------------------------------------------------- //

Value emptyInv(QCOProgramBuilder& b);

Value emptyPow(QCOProgramBuilder& b);

Value nestedInv(QCOProgramBuilder& b);

Value tripleNestedInv(QCOProgramBuilder& b);

/// Creates a circuit with inverse modifiers interleaved by a control modifier.
Value invCtrlSandwich(QCOProgramBuilder& b);

Value invTwo(QCOProgramBuilder& b);

/// Creates the reference for `invTwo` after unrolling.
Value invTwoUnrolled(QCOProgramBuilder& b);

Value powTwo(QCOProgramBuilder& b);

/// Creates a circuit with a power modifier applied to two gates that act on
/// disjoint qubits.
Value powTwoDisjoint(QCOProgramBuilder& b);

/// Creates a circuit with a non-integer power modifier applied to two gates
/// that act on disjoint qubits.
Value powHalfDisjoint(QCOProgramBuilder& b);

/// Creates a circuit with an inverse modifier applied to a control modifier
/// applied to two gates.
Value invCtrlTwo(QCOProgramBuilder& b);

/// Exercises modifier-body reuse with reordered control and target aliases.
Value modifierBodyReuseReordered(QCOProgramBuilder& b);

/// Canonical reference for modifierBodyReuseReordered.
Value modifierBodyReuseReorderedRef(QCOProgramBuilder& b);

// --- PowOp ---------------------------------------------------------------- //

/// Creates a circuit with pow(1.0) modifier (should inline to just the gate).
Value pow1Inline(QCOProgramBuilder& b);

/// Creates a circuit with pow(0.0) modifier (should erase to identity).
Value pow0Erase(QCOProgramBuilder& b);

/// pow(0) with a two-unitary body (x; rxx) — folds to identity (erased at top
/// level).
Value pow0Two(QCOProgramBuilder& b);

/// Creates a circuit with nested pow modifiers (should merge exponents).
Value nestedPow(QCOProgramBuilder& b);

/// Creates a circuit with pow(6.0) as the merged reference for nestedPow.
Value powSingleExponent(QCOProgramBuilder& b);

/// Creates pow(0.5){pow(2){X}}, which is identity under principal-branch
/// matrix-power semantics and must not be flattened to pow(1){X}.
Value nestedPowBranchCut(QCOProgramBuilder& b);

/// Creates a circuit with pow(2.0) wrapping a two-qubit RXX gate.
Value powRxx(QCOProgramBuilder& b);

/// Creates a circuit with pow(-2.0) wrapping an RX gate (negative exponent).
Value negPowRx(QCOProgramBuilder& b);

/// Creates a circuit with pow(2.0) wrapping RX(-0.123) (reference for
/// negPowRx and invPowRx — inv folds into angle negation).
Value powRxNeg(QCOProgramBuilder& b);

/// Creates a circuit with pow(-0.5) wrapping H (negative non-integer exponent).
///
/// Expected to remain unchanged: fractional exponent on a unitary with
/// eigenvalue -1 cannot safely apply NegPowToInvPow.
Value negPowH(QCOProgramBuilder& b);

/// Creates a circuit with inv wrapping pow(0.5) wrapping H.
///
/// MovePowOutside emits pow(-0.5){H} (not wrapping in inv).
Value invPowHFrac(QCOProgramBuilder& b);

/// Creates a circuit with pow(-0.5) wrapping H (reference for invPowHFrac).
Value powHFracNeg(QCOProgramBuilder& b);

/// Creates inv wrapping pow(2){H}.
///
/// The even power folds to the identity inside the modifier, leaving the inv
/// body empty so it is erased (reference: emptyQCO).
Value invPowEvenH(QCOProgramBuilder& b);

/// Creates inv wrapping pow(2){SWAP}.
///
/// The even power folds to the identity inside the modifier, leaving the inv
/// body empty so it is erased (reference: emptyQCO).
Value invPowEvenSwap(QCOProgramBuilder& b);

/// Creates inv wrapping pow(2){Z}.
///
/// Z^2 folds to the identity inside the modifier, leaving the inv body empty so
/// it is erased (reference: emptyQCO).
Value invPowSquaredZ(QCOProgramBuilder& b);

/// Creates a circuit with inv wrapping pow (should reorder to pow wrapping
/// inv).
Value invPowRx(QCOProgramBuilder& b);

/// Creates inv(pow(0.5){swap}) whose inner pow aliases the inv's qubits in
/// swapped order.
Value invPowReordered(QCOProgramBuilder& b);

/// Creates the reference for invPowReordered: pow(-0.5) over the swapped
/// qubits.
Value invPowReorderedRef(QCOProgramBuilder& b);

/// Square a nested power that uses two qubits in reverse order and leaves
/// the third qubit idle.
Value mergeNestedPowReordered(QCOProgramBuilder& b);

/// Creates the reference for mergeNestedPowReordered: pow(1.0) over the swapped
/// qubits.
Value mergeNestedPowReorderedRef(QCOProgramBuilder& b);

/// Creates a circuit with pow wrapping ctrl wrapping RX (should move ctrl
/// outside).
Value powCtrlRx(QCOProgramBuilder& b);

/// Creates a circuit with ctrl wrapping pow wrapping RX (reference for
/// powCtrlRx).
Value ctrlPowRx(QCOProgramBuilder& b);

/// Creates a circuit with pow(-2) wrapping inv wrapping iSWAP.
///
/// Exercises NegPowToInvPow: inv{iswap} survives InvOp canonicalization,
/// FoldPowIntoGate fails (inner is InvOp), so NegPowToInvPow fires.
Value negPowInvIswap(QCOProgramBuilder& b);

/// Reference for negPowInvIswap: xx_plus_yy(-2π, 0) (the fully folded form).
Value negPowInvIswapRef(QCOProgramBuilder& b);

/// Creates a circuit with ctrl wrapping pow(1/3) wrapping SX.
///
/// The fold pow(p){SX} → gphase+rx is suppressed inside ctrl (would emit two
/// ops), so the pow survives canonicalization and reaches ConvertQCOPowOp.
Value ctrlPowSx(QCOProgramBuilder& b);

// --- IfOp ---------------------------------------------------------------- //

/// Creates a circuit with a simple if operation with one qubit.
SmallVector<Value> simpleIf(QCOProgramBuilder& b);

SmallVector<Value> ifElse(QCOProgramBuilder& b);

SmallVector<Value> ifTwoQubits(QCOProgramBuilder& b);

SmallVector<Value> ifWithMeasurement(QCOProgramBuilder& b);

/// Creates a circuit with an if operation conditioned on a bit loaded from a
/// classical bit register.
SmallVector<Value> ifWithCreg(QCOProgramBuilder& b);

/// Creates a circuit with an if operation with one qubit and one register.
Value ifOneQubitOneTensor(QCOProgramBuilder& b);

/// Creates a circuit with an if operation with one register.
Value ifOneTensor(QCOProgramBuilder& b);

Value constantTrueIf(QCOProgramBuilder& b);

Value constantFalseIf(QCOProgramBuilder& b);

/// Creates a circuit with a nested if operation in the then branch that uses
/// the same condition.
SmallVector<Value> nestedTrueIf(QCOProgramBuilder& b);

/// Creates a circuit with a nested if operation in the else branch that uses
/// the same condition.
SmallVector<Value> nestedFalseIf(QCOProgramBuilder& b);

/// Creates a circuit with an if operation with a nested for operation with
/// a register.
Value nestedIfOpForLoop(QCOProgramBuilder& b);

// --- IndexSwitchOp ------------------------------------------------------- //

/// Creates a circuit with an index switch operation with one qubit.
SmallVector<Value> simpleIndexSwitch(QCOProgramBuilder& b);

Value indexSwitchMultiCase(QCOProgramBuilder& b);

// --- WhileOp -------------------------------------------------------------- //

Value simpleWhileReset(QCOProgramBuilder& b);

Value simpleDoWhileReset(QCOProgramBuilder& b);

// --- ForOp ---------------------------------------------------------------- //

/// Creates a circuit with a simple for operation with a register.
Value simpleForLoop(QCOProgramBuilder& b);

/// Creates a circuit with a for operation with a register and a qubit and a
/// nested if operation.
Value nestedForLoopIfOp(QCOProgramBuilder& b);

/// Creates a circuit with a for operation with a register and a nested while
/// operation.
Value nestedForLoopWhileOp(QCOProgramBuilder& b);

/// Creates a circuit with a for operation carrying a complete QTensor and a
/// nested while operation.
Value nestedForLoopWhileOpCompleteTensorState(QCOProgramBuilder& b);

/// Creates a circuit with a for operation with a register and a nested index
/// switch operation.
Value nestedForLoopSwitchOp(QCOProgramBuilder& b);
Value nestedForLoopSwitchOpCompleteTensorState(QCOProgramBuilder& b);

/// Creates a circuit with a for operation with a register and a qubit and a
/// nested ctrl operation where the qubit is separately allocated from the
/// register.
Value nestedForLoopCtrlOpWithSeparateQubit(QCOProgramBuilder& b);

/// Creates a circuit with a for operation with a register and a qubit and a
/// nested ctrl operation where the qubit is extracted from the register.
Value nestedForLoopCtrlOpWithExtractedQubit(QCOProgramBuilder& b);

// --- QTensor Operations -------------------------------------------------- //

/// Allocates a tensor of size `3`.
SmallVector<Value> qtensorAlloc(QCOProgramBuilder& b);

/// Allocates and explicitly deallocates a tensor.
SmallVector<Value> qtensorDealloc(QCOProgramBuilder& b);

SmallVector<Value> qtensorInsert(QCOProgramBuilder& b);

/// Extracts a qubit from a tensor and inserts it immediately at the same index.
SmallVector<Value> qtensorExtractInsertSameIndex(QCOProgramBuilder& b);

/// Inserts a qubit into a tensor and extracts it immediately at the same index.
SmallVector<Value> qtensorInsertExtractSameIndex(QCOProgramBuilder& b);

/// Extracts three qubits with ascending index (0, 1, 2), performs a
/// computation, and finally inserts the qubits in ascending order (0, 1, 2).
SmallVector<Value> qtensorChain(QCOProgramBuilder& b);

/// Performs the same computation as the `qtensorChain` function, but uses
/// qubits immediately after the extract and inserts the qubits in descending
/// order (2, 1, 0).
SmallVector<Value> qtensorAlternativeChain(QCOProgramBuilder& b);

Value controlledXH(QCOProgramBuilder& b);

Value controlledInverseHT(QCOProgramBuilder& b);

Value inverseTwoRxRy(QCOProgramBuilder& b);

Value inverseCxThenRz(QCOProgramBuilder& b);

Value inverseDcxThenRz(QCOProgramBuilder& b);

Value inverseGphaseBarrierX(QCOProgramBuilder& b);

Value inverseNestedInvHAndT(QCOProgramBuilder& b);

Value inverseNestedInvHAndX(QCOProgramBuilder& b);

Value inverseThreeWireRxRyRz(QCOProgramBuilder& b);

Value inverseThreeWireNestedTwoInv(QCOProgramBuilder& b);

Value inverseWithThreeQubitOpInBody(QCOProgramBuilder& b);

} // namespace mlir::qco
