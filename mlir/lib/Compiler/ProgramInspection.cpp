/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>

namespace mlir {
template <class Gate> static std::string gateName(Gate op) {
  auto symbol = op.getBaseSymbol().str();
  if (!isa<qc::CtrlOp, qco::CtrlOp, qc::InvOp, qco::InvOp, qc::PowOp,
           qco::PowOp>(op)) {
    return symbol;
  }
  auto inner = mqt::getSoleBodyUnitary<Gate>(op->getRegion(0).front());
  if (!inner || inner.getNumQubits() != op.getNumTargets()) {
    return symbol;
  }
  const auto name = gateName(inner);
  if (isa<qc::CtrlOp, qco::CtrlOp>(op)) {
    if (inner->getNumRegions() == 0 && !isa<qc::CallOp, qco::CallOp>(inner)) {
      return std::string(op.getNumControls(), 'c') + name;
    }
    const auto controls = op.getNumControls();
    return "ctrl(" + (controls == 1 ? "" : std::to_string(controls) + ",") +
           name + ")";
  }
  return symbol + "(" + name + ")";
}

static bool isControlFlow(Operation* op) {
  return isa<BranchOpInterface, RegionBranchOpInterface>(op);
}

static std::map<std::string, size_t>
countOperations(Operation* root, bool controlFlowOnly = false) {
  // Interfaces belong to operation names. Keep one instance per name to
  // include interfaces provided by a dialect fallback.
  DenseMap<OperationName, std::pair<Operation*, size_t>> counts;
  root->walk([&](Operation* op) {
    auto& [example, count] = counts[op->getName()];
    example = op;
    ++count;
  });
  std::map<std::string, size_t> result;
  for (const auto& [name, entry] : counts) {
    const auto& [example, count] = entry;
    if (!controlFlowOnly || isControlFlow(example)) {
      result.try_emplace(name.getStringRef().str(), count);
    }
  }
  return result;
}

std::map<std::string, size_t> Program::operationCounts() const {
  return countOperations(module());
}

static void countGates(func::FuncOp entryPoint, QuantumProgramInfo& info) {
  entryPoint.walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (isa<qc::BarrierOp, qco::BarrierOp>(op)) {
      return WalkResult::skip();
    }
    const auto record = [&](size_t arity) {
      ++info.numGates;
      info.numSingleQubitGates += arity == 1;
      info.numTwoQubitGates += arity == 2;
      // Count each modifier once, without traversing its body.
      return WalkResult::skip();
    };
    return TypeSwitch<Operation*, WalkResult>(op)
        .Case<qc::UnitaryOpInterface, qco::UnitaryOpInterface>([&](auto gate) {
          ++info.gateCounts[gateName(gate)];
          return record(gate.getNumQubits());
        })
        .Case<qc::MeasureOp, qco::MeasureOp, qc::ResetOp, qco::ResetOp>(
            [&](Operation*) {
              ++info.gateCounts[op->getName().stripDialect().str()];
              return record(1);
            })
        .Default(WalkResult::advance());
  });
}

QuantumProgramInfo::QuantumProgramInfo(ModuleOp moduleOp)
    : operationCounts(countOperations(moduleOp)) {
  if (auto entry = mqt::getEntryPoint(moduleOp)) {
    countGates(entry, *this);
    controlFlowCounts = countOperations(entry, /*controlFlowOnly=*/true);
    if (llvm::none_of(entry.getArgumentTypes(), [](Type type) {
          return isa<qc::QubitType, qco::QubitType>(getElementTypeOrSelf(type));
        })) {
      numQubits = 0;
    }
  }
  const auto addAllocation = [&](const uint64_t size) {
    if (!numQubits) {
      return;
    }
    if (size > std::numeric_limits<uint64_t>::max() - *numQubits) {
      numQubits.reset();
    } else {
      *numQubits += size;
    }
  };
  DenseSet<OperationName> visited;
  moduleOp.walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (isa<ModuleOp>(op) && op != moduleOp) {
      return WalkResult::skip();
    }
    if (!hasControlFlow && visited.insert(op->getName()).second) {
      hasControlFlow = isControlFlow(op);
    }
    if (auto qubit = dyn_cast<qc::StaticOp>(op)) {
      staticQubits.push_back(qubit.getIndex());
    } else if (auto qubit = dyn_cast<qco::StaticOp>(op)) {
      staticQubits.push_back(qubit.getIndex());
    } else if (isa<qc::AllocOp, qco::AllocOp>(op)) {
      addAllocation(1);
    } else {
      ShapedType type;
      if (auto alloc = dyn_cast<memref::AllocOp>(op);
          alloc && isa<qc::QubitType>(alloc.getType().getElementType())) {
        type = alloc.getType();
      } else if (auto alloc = dyn_cast<qtensor::AllocOp>(op)) {
        type = alloc.getType();
      }
      if (type) {
        if (const auto size = type.hasStaticShape() ? type.tryGetNumElements()
                                                    : std::nullopt) {
          addAllocation(static_cast<uint64_t>(*size));
        } else {
          numQubits.reset();
        }
      }
    }
    return WalkResult::advance();
  });
  llvm::sort(staticQubits);
  staticQubits.erase(llvm::unique(staticQubits), staticQubits.end());
  if (numQubits && !staticQubits.empty()) {
    numQubits = staticQubits.size();
  }
}

QuantumProgramInfo QuantumProgram::inspect() const {
  return QuantumProgramInfo(module());
}

} // namespace mlir
