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

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <string>

// NOLINTBEGIN(readability-identifier-naming)
namespace mlir::qasm {

struct OpenQASMProgram {
  llvm::StringRef name;
  llvm::StringRef source;
};

/// OpenQASM programs expected to traverse QC, optimized QCO, reconstructed QC,
/// and Adaptive QIR.
[[nodiscard]] llvm::ArrayRef<OpenQASMProgram> standardPipelinePrograms();

/// OpenQASM programs that additionally round-trip through jeff.
[[nodiscard]] llvm::ArrayRef<OpenQASMProgram> jeffCompatiblePrograms();

/// Straight-line compiler programs that additionally support Base QIR.
[[nodiscard]] llvm::ArrayRef<OpenQASMProgram> baseProfilePrograms();

extern const std::string allocQubit;

/// Allocates a qubit register of size `2`.
extern const std::string allocQubitRegister;

/// Allocates two qubit registers of size `2` and `3`.
extern const std::string allocMultipleQubitRegisters;

extern const std::string allocLargeRegister;

extern const std::string singleMeasurementToSingleBit;

extern const std::string repeatedMeasurementToSameBit;

extern const std::string repeatedMeasurementToDifferentBits;

/// Measures multiple qubits into multiple classical bits.
extern const std::string multipleClassicalRegistersAndMeasurements;

extern const std::string resetQubitAfterSingleOp;

extern const std::string resetMultipleQubitsAfterSingleOp;

extern const std::string repeatedResetAfterSingleOp;

extern const std::string globalPhase;

extern const std::string inverseGlobalPhase;

extern const std::string identity;

extern const std::string singleControlledIdentity;

extern const std::string multipleControlledIdentity;

extern const std::string x;

extern const std::string twoX;

extern const std::string singleControlledX;

extern const std::string singleNegControlledX;

extern const std::string multipleControlledX;

extern const std::string tripleControlledXOpenQASM2;

/// Creates a circuit with an X gate that is positively and negatively
/// controlled.
extern const std::string mixedControlledX;

/// Creates a circuit with two X gates that are positively and negatively
/// controlled.
extern const std::string twoMixedControlledX;

extern const std::string inverseX;

extern const std::string inverseMultipleControlledX;

extern const std::string powTwoX;

extern const std::string powZeroX;

extern const std::string negativePowS;

/// Creates a circuit with controlled, power, and inverse modifiers applied to
/// an S gate.
extern const std::string controlledInversePowS;

extern const std::string nestedPowX;

/// Creates a circuit with a power modifier applied to a custom gate.
extern const std::string customPowHS;

/// Creates a circuit with a power modifier broadcast over an X gate.
extern const std::string broadcastPowX;

extern const std::string floatingPowX;

extern const std::string booleanPowX;

/// Creates a circuit with an exactly representable large power exponent.
extern const std::string exactLargePowX;

/// Creates a circuit with an inexact large power exponent.
extern const std::string inexactLargePowX;

/// Creates a circuit with nested power modifiers whose exponents overflow.
extern const std::string overflowingNestedPowX;

extern const std::string y;

extern const std::string z;

extern const std::string h;

extern const std::string s;

extern const std::string sdg;

extern const std::string t_;

extern const std::string tdg;

extern const std::string sx;

extern const std::string sxdg;

extern const std::string rx;

extern const std::string ry;

extern const std::string rz;

extern const std::string p;

extern const std::string r;

extern const std::string u2;

extern const std::string singleControlledU2;

extern const std::string u;

extern const std::string swap;

extern const std::string iswap;

extern const std::string inverseIswap;

extern const std::string inverseMultipleControlledIswap;

extern const std::string dcx;

extern const std::string multipleControlledDcx;

extern const std::string ecr;

extern const std::string rxx;

extern const std::string ryy;

extern const std::string rzx;

extern const std::string rzz;

extern const std::string xxPlusYY;

extern const std::string xxMinusYY;

extern const std::string rccx;

extern const std::string multipleControlledRccx;

extern const std::string barrier;

/// Creates a circuit with a barrier on two qubits.
extern const std::string barrierTwoQubits;

/// Creates a circuit with a barrier on multiple qubits.
extern const std::string barrierMultipleQubits;

extern const std::string ctrlTwo;

/// Creates a circuit with a control modifier applied to a controlled and a
/// non-controlled gate.
extern const std::string ctrlTwoMixed;

/// Creates a circuit with a simple if operation with one qubit.
extern const std::string simpleIf;

extern const std::string ifElse;

extern const std::string ifTwoQubits;

extern const std::string ifWithMeasurement;

/// Creates a circuit with an if operation with a negated condition.
extern const std::string ifNot;

/// Creates a measurement-controlled while loop.
extern const std::string simpleWhileReset;

/// Broadcasts a controlled gate over a register and scalar qubit.
extern const std::string broadcastRegisterAndQubit;

/// Broadcasts a custom compound gate over a register and scalar qubit.
extern const std::string broadcastCompoundGate;

/// Exercises arithmetic precedence in gate parameters.
extern const std::string expressionArithmetic;

/// Exercises unary negation in a gate parameter.
extern const std::string expressionUnaryMinus;

/// Exercises the built-in pi, tau, and Euler constants.
extern const std::string expressionBuiltinConstants;

/// Exercises scalar mathematical functions in gate parameters.
extern const std::string expressionMathFunctions;

/// Exercises population count and dynamic whole-bit-register rotation.
extern const std::string bitVectorBuiltins;

/// Exercises runtime ceiling and floor through the compiler pipeline.
extern const std::string runtimeScalarRounding;

/// Exercises nested scalar mathematical functions.
extern const std::string expressionNestedMathFunctions;

/// Uses a constant floating-point variable as a gate parameter.
extern const std::string expressionConstFloat;

/// Reassigns a mutable floating-point variable used by a gate.
extern const std::string expressionMutableFloat;

/// Exercises constant integer arithmetic used as an index.
extern const std::string expressionConstIntArithmetic;

/// Uses a mutable integer as a dynamic qubit index.
extern const std::string expressionDynamicIntIndex;

/// Creates a conditional from a Boolean literal.
extern const std::string conditionLiteral;

/// Creates a conditional directly from a measurement.
extern const std::string conditionMeasurement;

/// Combines two measurement conditions with logical conjunction.
extern const std::string conditionAnd;

/// Combines two measurement conditions with logical disjunction.
extern const std::string conditionOr;

/// Exercises precedence among negation, conjunction, and disjunction.
extern const std::string conditionNotAndOr;

/// Creates a conditional from a mutable Boolean variable.
extern const std::string conditionBoolVariable;

/// Creates a conditional from an indexed classical bit.
extern const std::string conditionIndexedBit;

/// Combines a while loop with a compound measurement condition.
extern const std::string conditionWhileAnd;

} // namespace mlir::qasm
// NOLINTEND(readability-identifier-naming)
