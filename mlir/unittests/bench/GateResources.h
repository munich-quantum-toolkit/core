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

#include "dd/DDDefinitions.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/VerificationTypes.h"

#include "DDGateWalk.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <algorithm>
#include <cstddef>

namespace mqt::bench::test {

/// Executed unitary gates on at least one wire and the depth on shared wires
/// after ignoring single-qubit gates, barriers and terminal readout.
struct GateResources {
  size_t gates = 0;
  size_t multiQubitGates = 0;
  size_t multiQubitDepth = 0;
};

/// Visit a bound benchmark without unrolling it or building a DD state.
/// A controlled gate counts once, including all controls in its support.
[[nodiscard]] inline llvm::Expected<GateResources>
gateResources(const mlir::QCOProgram& program,
              const mlir::qco::VerificationLimits& limits) {
  GateResources result;
  llvm::SmallVector<size_t> depth;
  const auto initialize = [&](llvm::ArrayRef<mlir::qco::DDWireRoot> roots) {
    depth.resize(roots.size());
    return llvm::success();
  };
  const auto visit = [&](mlir::qco::DDGate gate) {
    const auto arity = gate.targets.size() + gate.controls.size();
    result.gates += arity != 0;
    if (arity < 2) {
      return llvm::success();
    }
    ++result.multiQubitGates;
    auto wires = llvm::concat<const dd::Qubit>(gate.targets, gate.controls);
    size_t layer = 0;
    for (auto wire : wires) {
      layer = std::max(layer, depth[wire]);
    }
    ++layer;
    for (auto wire : wires) {
      depth[wire] = layer;
    }
    result.multiQubitDepth = std::max(result.multiQubitDepth, layer);
    return llvm::success();
  };
  llvm::SmallVector<mlir::qco::DDReadoutBit> bits;
  mlir::qco::GateWalk walk{
      .visit = visit,
      .options = limits,
      .initialize = initialize,
      .observed = {},
      .readout = &bits,
  };
  if (llvm::failed(walk.run(mlir::mqt::getEntryPoint(program.module()),
                            mlir::qco::DDArgumentBindings{}))) {
    return llvm::createStringError(walk.interrupted ? "Gate walk interrupted"
                                                    : "Unsupported benchmark");
  }
  return result;
}

} // namespace mqt::bench::test
