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

#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/GatePowering.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Support/Pauli.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>

namespace mlir::qco {

/// Return the exact named inverse of a fixed QCO gate on the same wires.
[[nodiscard]] std::optional<TypeID> getFixedGateInverseType(Operation* op);

/// Return the axis preserved on every operand of a known Pauli rotation.
[[nodiscard]] inline mqt::PauliAxis getCommutingAxis(Operation* op) {
  using enum mqt::PauliAxis;
  if (isa<RZOp, POp, ZOp, SOp, SdgOp, TOp, TdgOp, RZZOp>(op)) {
    return Z;
  }
  if (isa<XOp, SXOp, SXdgOp, RXOp, RXXOp>(op)) {
    return X;
  }
  return isa<YOp, RYOp, RYYOp>(op) ? Y : I;
}

/// Ordered generator of a Pauli gate or single-angle rotation.
/// The unused second wire of a single-qubit gate carries the identity.
[[nodiscard]] inline std::array<mqt::PauliAxis, 2> getPauliAxes(Operation* op) {
  using enum mqt::PauliAxis;
  if (isa<RZXOp>(op)) {
    return {Z, X};
  }
  const auto axis = getCommutingAxis(op);
  return {axis, op->getNumResults() == 2 ? axis : I};
}

/// Match a rotation whose only parameter adds on the same ordered wires.
[[nodiscard]] inline bool isSingleAngleRotation(Operation* op) {
  return isa<POp, RXOp, RYOp, RZOp, RXXOp, RYYOp, RZZOp, RZXOp>(op);
}

/// Return the finite literal angle of a single-angle rotation, or zero for Id.
[[nodiscard]] inline std::optional<double>
getLiteralRotationAngle(Operation* op) {
  if (isa<IdOp>(op)) {
    return 0.;
  }
  if (op->getNumOperands() >= 2 && isSingleAngleRotation(op)) {
    const auto angle = mqt::valueToDouble(op->getOperands().back());
    return angle && std::isfinite(*angle) ? angle : std::nullopt;
  }
  return std::nullopt;
}

/// Signed eigenphase of a named single-qubit gate with eigenvalue one.
[[nodiscard]] inline double fixedGateAngle(Operation* op) {
  const auto period =
      mqt::getFixedGatePowerPeriod(op->getName().stripDialect());
  assert(period && "expected a fixed gate with known power period");
  return (isa<SdgOp, TdgOp, SXdgOp>(op) ? -2. : 2.) * std::numbers::pi / period;
}

/// Return the only gate of a one-target control with no supporting operations.
[[nodiscard]] inline Operation* getSingleTargetGate(CtrlOp op) {
  if (!op) {
    return nullptr;
  }
  auto& body = *op.getBody();
  return body.getNumArguments() == 1 &&
                 body.front().getNextNode() == &body.back()
             ? &body.front()
             : nullptr;
}

/// Match a single controlled X, excluding multi-gate control bodies.
[[nodiscard]] inline bool isCX(CtrlOp op) {
  return isa_and_present<XOp>(getSingleTargetGate(op)) &&
         op->getNumOperands() == 2;
}

/// Match a single-qubit gate diagonal in the computational basis.
[[nodiscard]] inline bool isDiagonalSingleQubitGate(Operation* op) {
  return isa_and_present<ZOp, SOp, SdgOp, TOp, TdgOp, POp, RZOp, IdOp>(op);
}

/// Look through controls and inverses with a single unitary in each body.
[[nodiscard]] inline Operation* stripControlsAndInverses(Operation* op) {
  while (isa_and_present<CtrlOp, InvOp>(op)) {
    op = mqt::getSoleBodyUnitary<UnitaryOpInterface>(op->getRegion(0).front());
  }
  return op;
}

/// Match a diagonal gate, including controls and inverses.
[[nodiscard]] inline bool isDiagonalGate(Operation* op) {
  return isDiagonalSingleQubitGate(stripControlsAndInverses(op));
}

/// Match a controlled X with one or more controls and no other body operations.
[[nodiscard]] inline bool isControlledX(CtrlOp op) {
  return isa_and_present<XOp>(getSingleTargetGate(op)) &&
         op->getNumOperands() > 1;
}

/// A controlled X rewrite also erases the target and the terminator.
[[nodiscard]] inline bool isPlainControlledX(CtrlOp op, size_t controls) {
  return isControlledX(op) && op.getNumControls() == controls &&
         op->getDiscardableAttrs().empty() &&
         llvm::all_of(*op.getBody(), [](Operation& nested) {
           return nested.getDiscardableAttrs().empty();
         });
}

/// Remove zero rotations and merge consecutive literal P, RX, RY and RZ gates.
void populateSingleQubitRotationPatterns(RewritePatternSet& patterns,
                                         bool rzOnly = false);

/// Fold QCO if operations with literal conditions, without changing signatures.
void populateFoldStaticIfPatterns(RewritePatternSet& patterns);

/// Check if given quantum operation is unused (i.e., only used by sinks
/// or resets and has no memory effects).
///
/// @param op The operation to check.
/// @return bool True if the operation is unused, false otherwise.
inline bool checkDeadGate(Operation* op) {
  if (!isMemoryEffectFree(op)) {
    // This ignores operations and regions that have children with memory
    // effects, which should never be considered dead.
    return false;
  }
  return llvm::all_of(op->getUsers(), [](Operation* user) {
    return isa<SinkOp, ResetOp>(user);
  });
}

/// Check whether @p type carries a linear qubit value.
[[nodiscard]] inline bool isLinearQubitType(Type type) {
  if (isa<QubitType>(type)) {
    return true;
  }
  const auto shapedType = dyn_cast<ShapedType>(type);
  return isa<RankedTensorType, VectorType>(type) && shapedType.getRank() == 1 &&
         isa<QubitType>(shapedType.getElementType());
}

/// Collect scalar qubits and optionally quantum tensors in signature order.
[[nodiscard]] inline SmallVector<Value>
getQubitValues(ValueRange values, bool includeTensors = false) {
  return llvm::filter_to_vector(values, [includeTensors](Value value) {
    auto type = value.getType();
    return includeTensors ? isQubitOrTensor(type) : isa<QubitType>(type);
  });
}

/// Return the corresponding quantum value, ignoring classical positions.
///
/// Requires positional quantum signatures validated by @ref verifyLinearity.
/// Runs in linear time in the input and output signature widths.
[[nodiscard]] inline Value getCorrespondingQuantumValue(ValueRange inputs,
                                                        ValueRange outputs,
                                                        unsigned inputIndex) {
  auto ordinal = llvm::count_if(inputs.take_front(inputIndex), [](Value value) {
    return isLinearQubitType(value.getType());
  });
  for (auto output : outputs) {
    if (isLinearQubitType(output.getType()) && ordinal-- == 0) {
      return output;
    }
  }
  llvm_unreachable("expected corresponding quantum value");
}

/// Maximum dense modifier matrix width.
///
/// Controlled matrices include controls in this bound; @ref composeBodyMatrix
/// applies it to the target body.
inline constexpr size_t kMaxModifierTargetQubits = 10;

/// Composes compile-time unitaries in a modifier body on @p numTargets
/// wires.
///
/// Block arguments map to wire indices `0..numTargets-1` (MSB-first,
/// matching @ref Matrix2x2::embedInNqubit). Returns the composed unitary in
/// program order, including idle targets. Supports one- and two-qubit
/// embeddings and full-width operations whose input order matches the
/// modifier's wires. Returns `std::nullopt` for reordered yields, unsupported
/// embeddings, unknown parameters, or widths above @ref
/// kMaxModifierTargetQubits.
[[nodiscard]] std::optional<DynamicMatrix> composeBodyMatrix(Block& block,
                                                             size_t numTargets);

/// Check whether two parameter values match.
///
/// Identical SSA values always match. Otherwise, if both are constants, they
/// are compared with @ref mqt::PARAMETER_COMPARISON_TOLERANCE.
///
/// @param lhs The first parameter value.
/// @param rhs The second parameter value.
/// @return true if the values match.
static bool valuesMatchWithinTolerance(Value lhs, Value rhs) {
  if (lhs == rhs) {
    return true;
  }
  const auto lhsVal = mlir::mqt::valueToDouble(lhs);
  const auto rhsVal = mlir::mqt::valueToDouble(rhs);
  return lhsVal && rhsVal &&
         std::abs(*lhsVal - *rhsVal) <= mqt::PARAMETER_COMPARISON_TOLERANCE;
}

/// Cancel inverse pairs and combine repeated fixed gates during optimization.
void populateFixedGatePatterns(RewritePatternSet& patterns);

/// Merge two compatible one-target, one-parameter operations.
///
/// Merge constant angles only when their sum satisfies the arithmetic error
/// bound in @ref mqt::addConstantAngles. Dynamic parameters have no known
/// bound.
///
/// @tparam OpType The type of the operation to be merged.
/// @param op The operation instance.
/// @param rewriter The pattern rewriter.
/// @return LogicalResult Success or failure of the merge.
template <typename OpType>
LogicalResult mergeOneTargetOneParameter(OpType op, PatternRewriter& rewriter) {
  // Check if the successor is the same operation
  auto nextOp = dyn_cast<OpType>(*op.getOutputQubit(0).user_begin());
  if (!nextOp || op->getBlock() != nextOp->getBlock()) {
    return failure();
  }

  const auto lhs = mqt::valueToDouble(op.getOperand(1));
  const auto rhs = mqt::valueToDouble(nextOp.getOperand(1));
  const auto sum =
      lhs && rhs ? mqt::addConstantAngles(*lhs, *rhs) : std::nullopt;
  if (!sum) {
    return failure();
  }

  rewriter.setInsertionPoint(op);
  auto newParameter = mqt::constantFromScalar(rewriter, op.getLoc(), *sum);
  rewriter.modifyOpInPlace(op, [&] { op->setOperand(1, newParameter); });

  // Replace the second operation with the result of the first operation
  rewriter.replaceOp(nextOp, op.getResult());
  return success();
}

/// Search for and remove gates when their outputs are no longer used
/// before the next `ResetOp` or `SinkOp`.
///
/// @param qubit The value that was an input to a `ResetOp` or `SinkOp` from
/// which the search is started.
/// @param rewriter The pattern rewriter.
/// @return LogicalResult Success or failure of the elimination.
inline LogicalResult tryEliminateDeadGateValue(Value qubit,
                                               PatternRewriter& rewriter) {
  auto* currentOp = qubit.getDefiningOp();
  auto success = false;
  while (currentOp != nullptr) {
    if (!checkDeadGate(currentOp)) {
      break;
    }

    qubit =
        TypeSwitch<Operation*, Value>(currentOp)
            .Case<MeasureOp>([&](auto measureOp) {
              auto newValue = measureOp.getQubitIn();
              rewriter.replaceAllUsesWith(measureOp.getQubitOut(), newValue);
              rewriter.eraseOp(measureOp);
              return newValue;
            })
            .Case<IfOp>([&](auto ifOp) {
              auto newValue = ifOp.getInputForOutput(qubit);
              rewriter.replaceAllUsesWith(ifOp.getLinearResults(),
                                          ifOp.getQubits());
              rewriter.eraseOp(ifOp);
              return newValue;
            })
            .Case<ResetOp>([&](auto resetOp) {
              auto newValue = resetOp.getQubitIn();
              rewriter.replaceOp(resetOp, resetOp->getOperands());
              return newValue;
            })
            .Case<UnitaryOpInterface>([&](auto unitaryOp) {
              auto newValue = unitaryOp.getInputForOutput(qubit);
              rewriter.replaceOp(unitaryOp, unitaryOp.getInputQubits());
              return newValue;
            })
            .Default([&](auto) { return nullptr; });

    if (qubit == nullptr) {
      break;
    }
    currentOp = qubit.getDefiningOp();
    success = true;
  }
  return mlir::success(success);
}

} // namespace mlir::qco
