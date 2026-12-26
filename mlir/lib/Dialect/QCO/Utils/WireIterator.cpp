/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Utils/WireIterator.h"

#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>
#include <iterator>

namespace mlir::qco {

Operation* WireIterator::operation() const {
  if (*this == std::default_sentinel) {
    llvm::reportFatalInternalError("Trying to access operation of sentinel!");
  }

  return op_;
}

Value WireIterator::value() const {
  if (*this == std::default_sentinel) {
    llvm::reportFatalInternalError("Trying to access value of sentinel!");
  }

  return value_;
}

void WireIterator::forward() {
  if (pos_ == Position::BeforeHead) {
    pos_ = Position::Live;
    return;
  }
  if (pos_ != Position::Live) {
    pos_ = Position::PastTail;
    return;
  }

  assert(value_.hasOneUse() && "expected linear semantics");
  auto& use = *value_.use_begin();
  op_ = use.getOwner();
  auto next =
      TypeSwitch<Operation*, Value>(op_)
          .Case([&](WireOpInterface op) {
            const auto index = use.getOperandNumber() -
                               op.getInputQubits().getBeginOperandIndex();
            return op.getOutputQubit(index);
          })
          .Case([](qtensor::ExtractOp op) { return op.getOutTensor(); })
          .Case([&](qtensor::InsertOp op) -> Value {
            return value_ == op.getDest() ? op.getResult() : Value{};
          })
          .Case([&](scf::ForOp op) { return op.getTiedLoopResult(&use); })
          .Case([&](scf::WhileOp op) {
            return getCorrespondingQuantumValue(op.getInits(), op.getResults(),
                                                use.getOperandNumber());
          })
          .Default(Value{});
  if (next) {
    value_ = next;
  } else {
    pos_ = Position::Tail;
  }
}

void WireIterator::backward() {
  if (pos_ == Position::PastTail) {
    if (value_) {
      pos_ = Position::Tail;
    }
    return;
  }
  if (pos_ == Position::Tail) {
    pos_ = Position::Live;
    op_ = value_.getDefiningOp();
    return;
  }
  if (op_ == nullptr || pos_ == Position::BeforeHead) {
    pos_ = Position::BeforeHead;
    return;
  }

  auto previous =
      TypeSwitch<Operation*, Value>(op_)
          .Case(
              [&](WireOpInterface op) { return op.getInputForOutput(value_); })
          .Case([&](qtensor::ExtractOp op) -> Value {
            return value_ == op.getOutTensor() ? op.getTensor() : Value{};
          })
          .Case([](qtensor::InsertOp op) { return op.getDest(); })
          .Case([&](scf::ForOp op) {
            return op.getTiedLoopInit(cast<OpResult>(value_))->get();
          })
          .Case([&](scf::WhileOp op) {
            return getCorrespondingQuantumValue(
                op.getResults(), op.getInits(),
                cast<OpResult>(value_).getResultNumber());
          })
          .Default(Value{});
  if (!previous) {
    pos_ = Position::BeforeHead;
    return;
  }
  value_ = previous;
  op_ = value_.getDefiningOp();
}
} // namespace mlir::qco
