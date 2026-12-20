/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"

#include <complex>
#include <numbers>
#include <type_traits>

namespace mlir::qco {

static bool isInversePair(Operation* first, Operation* second) {
  auto outputs = first->getResults();
  auto inputs = second->getOperands();
  // DCX inverts on swapped wires. SWAP accepts either order.
  if (isa<DCXOp>(first)) {
    return isa<DCXOp>(second) && llvm::equal(outputs, llvm::reverse(inputs));
  }
  if (getFixedGateInverseType(first) != second->getName().getTypeID()) {
    return false;
  }
  return outputs == inputs ||
         (isa<SWAPOp>(first) && llvm::equal(outputs, llvm::reverse(inputs)));
}

template <typename Gate, typename Square = void>
static LogicalResult simplifyFixedGatePair(Gate op, PatternRewriter& rewriter) {
  auto* next = *op.getOutputQubit(0).user_begin();
  if constexpr (!std::is_void_v<Square>) {
    if (isa<Gate>(next)) {
      rewriter.replaceOp(next, op.getOutputQubits());
      rewriter.replaceOpWithNewOp<Square>(op, op.getQubitIn());
      return success();
    }
  }
  if (!isInversePair(op, next)) {
    return failure();
  }
  rewriter.replaceOp(next, next->getOperands());
  rewriter.replaceOp(op, op.getInputQubits());
  return success();
}

void populateFixedGatePatterns(RewritePatternSet& patterns) {
  patterns.add(simplifyFixedGatePair<XOp>);
  patterns.add(simplifyFixedGatePair<YOp>);
  patterns.add(simplifyFixedGatePair<ZOp>);
  patterns.add(simplifyFixedGatePair<HOp>);
  patterns.add(simplifyFixedGatePair<SOp, ZOp>);
  patterns.add(simplifyFixedGatePair<SdgOp, ZOp>);
  patterns.add(simplifyFixedGatePair<TOp, SOp>);
  patterns.add(simplifyFixedGatePair<TdgOp, SdgOp>);
  patterns.add(simplifyFixedGatePair<SXOp, XOp>);
  patterns.add(simplifyFixedGatePair<SXdgOp, XOp>);
  patterns.add(simplifyFixedGatePair<SWAPOp>);
  patterns.add(simplifyFixedGatePair<DCXOp>);
  patterns.add(simplifyFixedGatePair<ECROp>);
  patterns.add(simplifyFixedGatePair<RCCXOp>);
}

Matrix2x2 IdOp::getUnitaryMatrix() { return Matrix2x2::identity(); }

Matrix2x2 XOp::getUnitaryMatrix() {
  return Matrix2x2::fromElements(0, 1,  // row 0
                                 1, 0); // row 1
}

Matrix2x2 YOp::getUnitaryMatrix() {
  using namespace std::complex_literals;

  return Matrix2x2::fromElements(0, -1i, // row 0
                                 1i, 0); // row 1
}

Matrix2x2 ZOp::getUnitaryMatrix() {
  return Matrix2x2::fromElements(1, 0,   // row 0
                                 0, -1); // row 1
}

Matrix2x2 HOp::getUnitaryMatrix() {
  constexpr auto x = 1.0 / std::numbers::sqrt2;
  return Matrix2x2::fromElements(x, x,   // row 0
                                 x, -x); // row 1
}

Matrix2x2 SOp::getUnitaryMatrix() {
  using namespace std::complex_literals;

  return Matrix2x2::fromElements(1, 0,   // row 0
                                 0, 1i); // row 1
}

Matrix2x2 SdgOp::getUnitaryMatrix() {
  return SOp::getUnitaryMatrix().adjoint();
}

Matrix2x2 TOp::getUnitaryMatrix() {
  const auto m11 = std::polar(1.0, std::numbers::pi / 4);
  return Matrix2x2::fromElements(1, 0,    // row 0
                                 0, m11); // row 1
}

Matrix2x2 TdgOp::getUnitaryMatrix() {
  return TOp::getUnitaryMatrix().adjoint();
}

Matrix2x2 SXOp::getUnitaryMatrix() {
  constexpr auto diag = std::complex{0.5, 0.5};
  constexpr auto offDiag = std::complex{0.5, -0.5};
  return Matrix2x2::fromElements(diag, offDiag,  // row 0
                                 offDiag, diag); // row 1
}

Matrix2x2 SXdgOp::getUnitaryMatrix() {
  return SXOp::getUnitaryMatrix().adjoint();
}

Matrix4x4 SWAPOp::getUnitaryMatrix() {
  return Matrix4x4::fromElements(1, 0, 0, 0,  // row 0
                                 0, 0, 1, 0,  // row 1
                                 0, 1, 0, 0,  // row 2
                                 0, 0, 0, 1); // row 3
}

Matrix4x4 iSWAPOp::getUnitaryMatrix() {
  using namespace std::complex_literals;

  return Matrix4x4::fromElements(1, 0, 0, 0,  // row 0
                                 0, 0, 1i, 0, // row 1
                                 0, 1i, 0, 0, // row 2
                                 0, 0, 0, 1); // row 3
}

Matrix4x4 DCXOp::getUnitaryMatrix() {
  return Matrix4x4::fromElements(1, 0, 0, 0,  // row 0
                                 0, 0, 1, 0,  // row 1
                                 0, 0, 0, 1,  // row 2
                                 0, 1, 0, 0); // row 3
}

Matrix4x4 ECROp::getUnitaryMatrix() {
  using namespace std::complex_literals;

  constexpr auto m0 = 0i;
  constexpr auto m1 = std::complex<double>{1.0 / std::numbers::sqrt2};
  constexpr auto mi = std::complex<double>{0.0, 1.0 / std::numbers::sqrt2};
  return Matrix4x4::fromElements(m0, m0, m1, mi,   // row 0
                                 m0, m0, mi, m1,   // row 1
                                 m1, -mi, m0, m0,  // row 2
                                 -mi, m1, m0, m0); // row 3
}

const DynamicMatrix& RCCXOp::getUnitaryMatrix() {
  static const DynamicMatrix MATRIX = [] {
    auto unitary = DynamicMatrix::identity(8);
    unitary(5, 5) = -1.0;
    unitary(6, 6) = 0.0;
    unitary(7, 7) = 0.0;
    unitary(6, 7) = {0.0, -1.0};
    unitary(7, 6) = {0.0, 1.0};
    return unitary;
  }();
  return MATRIX;
}

} // namespace mlir::qco
