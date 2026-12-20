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

#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include <cstddef>

namespace mlir {

class Block;
class Operation;

namespace qco::detail {

/// Verify a QCO modifier body after nested operations have been verified.
[[nodiscard]] LogicalResult verifyModifierBody(Operation* modifierOp,
                                               Block& body);

/// The QCO operations and accessors that the shared modifier patterns use.
struct PatternOps {
  using CtrlOp = qco::CtrlOp;
  using PowOp = qco::PowOp;
  using InvOp = qco::InvOp;
  using UnitaryOpInterface = qco::UnitaryOpInterface;
  using GPhaseOp = qco::GPhaseOp;
  using IdOp = qco::IdOp;
  using BarrierOp = qco::BarrierOp;
  using XOp = qco::XOp;
  using YOp = qco::YOp;
  using ZOp = qco::ZOp;
  using HOp = qco::HOp;
  using SOp = qco::SOp;
  using SdgOp = qco::SdgOp;
  using TOp = qco::TOp;
  using TdgOp = qco::TdgOp;
  using SXOp = qco::SXOp;
  using SXdgOp = qco::SXdgOp;
  using RXOp = qco::RXOp;
  using RYOp = qco::RYOp;
  using RZOp = qco::RZOp;
  using POp = qco::POp;
  using ROp = qco::ROp;
  using UOp = qco::UOp;
  using U2Op = qco::U2Op;
  using ECROp = qco::ECROp;
  using RCCXOp = qco::RCCXOp;
  using SWAPOp = qco::SWAPOp;
  using iSWAPOp = qco::iSWAPOp;
  using RXXOp = qco::RXXOp;
  using RYYOp = qco::RYYOp;
  using RZXOp = qco::RZXOp;
  using RZZOp = qco::RZZOp;
  using XXPlusYYOp = qco::XXPlusYYOp;
  using XXMinusYYOp = qco::XXMinusYYOp;

  /// Return the i-th target qubit operand of @p gate.
  static Value getTarget(UnitaryOpInterface gate, const size_t i) {
    return gate.getInputTarget(i);
  }

  /// Return the qubit operands of the modifier @p op.
  static OperandRange getQubits(UnitaryOpInterface op) {
    return op.getInputQubits();
  }

  static CtrlOp
  createCtrl(OpBuilder& builder, Location loc, ValueRange controls,
             ValueRange targets,
             function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
    return CtrlOp::create(builder, loc, controls, targets, bodyBuilder);
  }

  /// Replace a modifier while retaining the correspondence of its input wires.
  static void replacePermutedModifier(UnitaryOpInterface original,
                                      UnitaryOpInterface replacement,
                                      RewriterBase& rewriter);

  /// Create a power modifier with the body that @p bodyBuilder builds.
  static PowOp
  createPow(OpBuilder& builder, Location loc, ValueRange qubits,
            const mqt::FloatParameter& exponent,
            function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
    return PowOp::create(builder, loc, qubits, exponent, bodyBuilder);
  }

  /// Create an inverse modifier with the body that @p bodyBuilder builds.
  static InvOp
  createInv(OpBuilder& builder, Location loc, ValueRange qubits,
            function_ref<SmallVector<Value>(ValueRange)> bodyBuilder) {
    return InvOp::create(builder, loc, qubits, bodyBuilder);
  }
};

} // namespace qco::detail

} // namespace mlir
