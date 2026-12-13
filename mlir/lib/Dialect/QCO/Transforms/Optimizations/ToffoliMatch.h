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

#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <array>
#include <optional>

namespace mlir::qco::detail {

struct DecomposedToffoli {
  std::array<Value, 3> inputs;
  std::array<Value, 3> outputs;
  Operation* anchor = nullptr;
  SmallVector<Operation*, 15> ops;

  template <typename Gate> bool take(Value& wire) {
    auto gate = dyn_cast<Gate>(*wire.user_begin());
    if (!gate || gate->getBlock() != ops.front()->getBlock()) {
      return false;
    }
    ops.push_back(gate);
    wire = gate.getQubitOut();
    return true;
  }

  // The first CX on each control establishes its input wire.
  bool takeCX(Value& control, Value& target, Value* input = nullptr) {
    auto gate = dyn_cast<CtrlOp>(*target.user_begin());
    if (!isCX(gate) || gate->getBlock() != ops.front()->getBlock() ||
        gate.getInputTarget(0) != target) {
      return false;
    }
    if (input != nullptr) {
      *input = gate.getInputControl(0);
    } else if (gate.getInputControl(0) != control) {
      return false;
    }
    ops.push_back(gate);
    control = gate.getOutputControl(0);
    target = gate.getOutputTarget(0);
    return true;
  }
};

/// Match the six-CX Toffoli decomposition in wire order.
///
/// The first CX from a to the target is downstream of all three inputs
/// and upstream of all three outputs. Independent gates can interleave.
[[nodiscard]] inline std::optional<DecomposedToffoli>
matchDecomposedToffoli(HOp start) {
  DecomposedToffoli match;
  match.ops.push_back(start);
  match.inputs[2] = start.getQubitIn();
  auto& [a, b, t] = match.outputs;
  t = start.getQubitOut();
  if (!match.takeCX(b, t, &match.inputs[1]) || !match.take<TdgOp>(t) ||
      !match.takeCX(a, t, &match.inputs[0])) {
    return std::nullopt;
  }
  match.anchor = match.ops.back();
  if (!match.take<TOp>(t) || !match.takeCX(b, t) || !match.take<TdgOp>(t) ||
      !match.takeCX(a, t) || !match.take<TOp>(b) || !match.take<TOp>(t) ||
      !match.take<HOp>(t) || !match.takeCX(a, b) || !match.take<TOp>(a) ||
      !match.take<TdgOp>(b) || !match.takeCX(a, b)) {
    return std::nullopt;
  }
  return match;
}

} // namespace mlir::qco::detail
