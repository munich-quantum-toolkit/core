/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/QCOUtils.h"

#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace mlir::qco {

std::optional<TypeID> getFixedGateInverseType(Operation* op) {
  return llvm::TypeSwitch<Operation*, std::optional<TypeID>>(op)
      .Case<HOp, XOp, YOp, ZOp, SWAPOp, ECROp, RCCXOp>(
          [](auto gate) { return gate->getName().getTypeID(); })
      .Case([](SOp) { return TypeID::get<SdgOp>(); })
      .Case([](SdgOp) { return TypeID::get<SOp>(); })
      .Case([](TOp) { return TypeID::get<TdgOp>(); })
      .Case([](TdgOp) { return TypeID::get<TOp>(); })
      .Case([](SXOp) { return TypeID::get<SXdgOp>(); })
      .Case([](SXdgOp) { return TypeID::get<SXOp>(); })
      .Default([](auto*) { return std::nullopt; });
}

bool hasLinearQubitCapture(Operation* operation) {
  bool hasCapture = false;
  visitUsedValuesDefinedAbove(operation->getRegions(), [&](OpOperand* operand) {
    hasCapture |= isLinearQubitType(operand->get().getType());
  });
  return hasCapture;
}

LogicalResult verifyQubitScope(Operation* operation) {
  if (hasLinearQubitCapture(operation)) {
    return operation->emitOpError(
        "regions must not capture QCO linear values from above; pass them as "
        "region arguments");
  }
  return success();
}

std::optional<DynamicMatrix> composeBodyMatrix(Block& block,
                                               size_t numTargets) {
  if (numTargets > kMaxDenseMatrixQubits ||
      block.getNumArguments() != numTargets) {
    return std::nullopt;
  }

  llvm::SmallDenseMap<Value, uint16_t, 8> wireIds;
  for (auto [i, arg] : llvm::enumerate(block.getArguments())) {
    wireIds[arg] = static_cast<uint16_t>(i);
  }

  std::optional<DynamicMatrix> acc;
  Complex global{1.0, 0.0};
  for (Operation& op : block.without_terminator()) {
    if (isa<CallOp>(op)) {
      return std::nullopt;
    }
    if (auto phase = dyn_cast<GPhaseOp>(op)) {
      const auto scalar = phase.getUnitaryMatrix();
      if (!scalar) {
        return std::nullopt;
      }
      global *= *scalar;
      continue;
    }
    auto gate = dyn_cast<UnitaryOpInterface>(op);
    if (!gate) {
      if (llvm::any_of(op.getOperandTypes(), llvm::IsaPred<QubitType>) ||
          llvm::any_of(op.getResultTypes(), llvm::IsaPred<QubitType>)) {
        return std::nullopt;
      }
      continue;
    }

    SmallVector<uint16_t, kMaxDenseMatrixQubits> wires;
    for (auto [input, output] :
         llvm::zip_equal(gate.getInputQubits(), gate.getOutputQubits())) {
      const auto it = wireIds.find(input);
      if (it == wireIds.end()) {
        return std::nullopt;
      }
      wires.push_back(it->second);
      wireIds[output] = wires.back();
    }
    if (isa<BarrierOp>(op)) {
      continue;
    }

    // Embed the first gate directly and apply subsequent gates in place.
    if (wires.size() == 1) {
      const auto matrix = gate.getUnitaryMatrix<Matrix2x2>();
      if (!matrix) {
        return std::nullopt;
      }
      if (acc) {
        acc->premultiplyByEmbedded(matrix->entries(), wires, {});
      } else {
        acc = matrix->embedInNqubit(numTargets, wires[0]);
      }
    } else if (wires.size() == 2) {
      const auto matrix = gate.getUnitaryMatrix<Matrix4x4>();
      if (!matrix) {
        return std::nullopt;
      }
      if (acc) {
        acc->premultiplyByEmbedded(matrix->entries(), wires, {});
      } else {
        acc = matrix->embedInNqubit(numTargets, wires[0], wires[1]);
      }
    } else {
      if (!llvm::equal(wires, llvm::seq(numTargets))) {
        return std::nullopt;
      }
      auto matrix = gate.getUnitaryMatrix<DynamicMatrix>();
      if (!matrix) {
        return std::nullopt;
      }
      if (acc) {
        acc->premultiplyBy(*matrix);
      } else {
        acc.swap(matrix);
      }
    }
  }

  auto yield = dyn_cast<YieldOp>(block.getTerminator());
  if (!yield || yield.getTargets().size() != numTargets) {
    return std::nullopt;
  }
  for (auto [i, value] : llvm::enumerate(yield.getTargets())) {
    if (wireIds.lookup_or(value, numTargets) != i) {
      return std::nullopt;
    }
  }
  if (!acc) {
    acc = DynamicMatrix::identity(static_cast<int64_t>(1ULL << numTargets));
  }
  *acc *= global;
  return acc;
}

} // namespace mlir::qco
