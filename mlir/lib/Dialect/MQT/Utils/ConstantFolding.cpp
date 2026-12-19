/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

#include <cassert>
#include <cstddef>
#include <optional>
#include <utility>

namespace mlir::mqt {

bool sameIndexComputation(Value lhs, Value rhs) {
  if (lhs == rhs) {
    return true;
  }
  if (isa<BlockArgument>(lhs) || isa<BlockArgument>(rhs)) {
    return false;
  }
  // Compare each pair of SSA producers once, even when both operands of an
  // expression reuse the same subexpression.
  llvm::SmallSetVector<std::pair<Value, Value>, 8> pending;
  pending.insert({lhs, rhs});
  for (size_t i = 0; i < pending.size(); ++i) {
    auto [a, b] = pending[i];
    if (a == b) {
      continue;
    }
    auto* aOp = a.getDefiningOp();
    auto* bOp = b.getDefiningOp();
    if (aOp == nullptr || bOp == nullptr ||
        cast<OpResult>(a).getResultNumber() !=
            cast<OpResult>(b).getResultNumber() ||
        !isMemoryEffectFree(aOp) || !isMemoryEffectFree(bOp) ||
        !OperationEquivalence::isEquivalentTo(
            aOp, bOp,
            [&](Value x, Value y) {
              pending.insert({x, y});
              return success();
            },
            nullptr, OperationEquivalence::IgnoreLocations)) {
      return false;
    }
  }
  return true;
}

std::optional<double> attributeToDouble(Attribute attr) {
  if (auto floatAttr = dyn_cast_if_present<FloatAttr>(attr)) {
    return floatAttr.getValueAsDouble();
  }
  if (auto intAttr = dyn_cast_if_present<IntegerAttr>(attr)) {
    const bool isSigned = !intAttr.getType().isUnsignedInteger();
    APFloat value(APFloat::IEEEdouble(), APInt::getZero(64));
    value.convertFromAPInt(intAttr.getValue(), isSigned,
                           APFloat::rmNearestTiesToEven);
    return value.convertToDouble();
  }
  return std::nullopt;
}

static Attribute getLiteral(Operation* op) {
  // ConstantLike operations have no operands.
  if (op == nullptr || op->getNumOperands() != 0) {
    return {};
  }
  if (auto literal = dyn_cast<arith::ConstantOp>(op)) {
    return literal.getProperties().value;
  }
  Attribute attr;
  return matchPattern(op, m_Constant(&attr)) ? attr : Attribute{};
}

Attribute getLiteral(Value value) { return getLiteral(value.getDefiningOp()); }

std::optional<double> valueToDouble(Value value) {
  return attributeToDouble(getLiteral(value));
}

static Value constantOperand(OpBuilder& builder, Operation* op, Value operand,
                             Attribute attr) {
  auto* def = operand.getDefiningOp();
  if (def != nullptr && def->hasTrait<OpTrait::ConstantLike>()) {
    return builder.clone(*def)->getResult(0);
  }
  auto materialize = [&](Dialect* dialect) {
    return dialect->materializeConstant(builder, attr, operand.getType(),
                                        op->getLoc());
  };
  auto* producer = def != nullptr ? def->getDialect() : nullptr;
  if (producer != nullptr && producer != op->getDialect()) {
    if (auto* literal = materialize(producer)) {
      return literal->getResult(0);
    }
  }
  if (auto* literal = materialize(op->getDialect())) {
    return literal->getResult(0);
  }
  // A folder can use the attribute even if neither dialect has a literal.
  return builder.getInsertionBlock()->addArgument(operand.getType(),
                                                  op->getLoc());
}

static Attribute foldWithAttributes(Operation* op,
                                    ArrayRef<Attribute> attributes) {
  SmallVector<OpFoldResult, 1> results;
  if (!isSpeculatable(op) || failed(op->fold(attributes, results)) ||
      results.size() != 1) {
    return {};
  }
  if (auto attr = dyn_cast<Attribute>(results.front())) {
    return attr;
  }
  Value replacement = cast<Value>(results.front());
  for (auto [operand, attr] : llvm::zip_equal(op->getOperands(), attributes)) {
    if (operand == replacement) {
      return attr;
    }
  }
  return {};
}

/// Fold a private copy of @p op whose operands are cached constants.
///
/// A dialect may fold in place or inspect the operations that define its
/// operands, so the copy receives literal operands and the source IR stays
/// unchanged.
static Attribute
foldConstantOperation(Operation* op, const DenseMap<Value, Attribute>& cache) {
  // Query effects only once every operand is known to be constant.
  if (!isMemoryEffectFree(op)) {
    return {};
  }
  Block scratch;
  OpBuilder builder(op->getContext());
  builder.setInsertionPointToEnd(&scratch);
  IRMapping mapping;
  SmallVector<Attribute> attributes;
  for (Value operand : op->getOperands()) {
    auto attr = cache.lookup(operand);
    assert(attr && "operands are evaluated before their user");
    attributes.push_back(attr);
    if (!mapping.contains(operand)) {
      mapping.map(operand, constantOperand(builder, op, operand, attr));
    }
  }
  return foldWithAttributes(builder.clone(*op, mapping), attributes);
}

Attribute valueToConstantAttr(Value value, DenseMap<Value, Attribute>& cache) {
  // Reserve each value when scheduling it. If a dependency fails, all pending
  // ancestors already have a null attribute in the cache.
  if (auto [entry, inserted] = cache.try_emplace(value); !inserted) {
    return entry->second;
  }
  SmallVector<std::pair<Value, unsigned>> stack{{value, 0}};
  while (!stack.empty()) {
    auto [current, nextOperand] = stack.back();
    Operation* operation = current.getDefiningOp();
    if (nextOperand == 0) {
      if (auto attr = getLiteral(operation)) {
        cache[current] = attr;
        stack.pop_back();
        continue;
      }
      if (operation == nullptr || operation->getNumRegions() != 0 ||
          operation->getNumResults() != 1 ||
          operation->getNumSuccessors() != 0) {
        return {};
      }
    }
    if (nextOperand < operation->getNumOperands()) {
      Value operand = operation->getOperand(stack.back().second++);
      auto [entry, inserted] = cache.try_emplace(operand);
      if (inserted) {
        stack.emplace_back(operand, 0);
      } else if (!entry->second) {
        return {};
      }
      continue;
    }

    Attribute folded = foldConstantOperation(operation, cache);
    if (!folded) {
      return {};
    }
    cache[current] = folded;
    stack.pop_back();
  }
  return cache.lookup(value);
}

Attribute valueToConstantAttr(Value value) {
  if (isa<BlockArgument>(value)) {
    return {};
  }
  if (auto literal = getLiteral(value)) {
    return literal;
  }
  // Start small for unary and binary expressions.
  DenseMap<Value, Attribute> cache(4);
  return valueToConstantAttr(value, cache);
}

std::optional<double> valueToConstantDouble(Value value) {
  return attributeToDouble(valueToConstantAttr(value));
}

} // namespace mlir::mqt
