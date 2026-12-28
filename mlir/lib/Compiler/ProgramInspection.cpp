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
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#include <algorithm>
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

static bool holdsQubits(Type type) {
  return isa<qc::QubitType, qco::QubitType>(getElementTypeOrSelf(type));
}

namespace {
using Slot = std::pair<Value, int64_t>;

/// Schedule the entry block in order. Only QC qubits and classical registers
/// can change in place. QCO results and classical SSA values keep their layer.
struct CircuitDepth {
  DenseMap<Value, size_t> ready;
  DenseMap<Slot, size_t> bits;
  DenseMap<Value, Value> roots;
  DenseMap<Slot, Value> elements;
  size_t depth = 0;

  // Group a measurement or a register read with its direct write. The
  // frontend can materialize a constant bit index between them.
  Value directResult;
  Value measuredQubit;
  Slot copySource;

  [[nodiscard]] Value root(Value value) const {
    return roots.lookup_or(value, value);
  }

  /// Resolve QC references to one representative per qubit.
  Value resolve(Value qubit) {
    if (auto site = qubit.getDefiningOp<qc::StaticOp>()) {
      Slot slot{Value{}, static_cast<int64_t>(site.getIndex())};
      return elements.try_emplace(slot, qubit).first->second;
    }
    auto load = qubit.getDefiningOp<memref::LoadOp>();
    if (!load) {
      return qubit;
    }
    auto slot = qubitSlot(load.getMemRef(), load.getIndices());
    if (!slot) {
      return {};
    }
    if (slot->first.getDefiningOp<memref::AllocOp>()) {
      return elements.try_emplace(*slot, qubit).first->second;
    }
    // A reference buffer borrows an existing qubit at its initializing store.
    return elements.lookup(*slot);
  }

  [[nodiscard]] std::optional<Slot> qubitSlot(Value buffer,
                                              ValueRange indices) const {
    if (indices.size() != 1) {
      return std::nullopt;
    }
    if (auto index = getConstantIntValue(indices.front())) {
      return Slot{root(buffer), *index};
    }
    return std::nullopt;
  }

  bool access(Value reg, Value index, TypedValue<IntegerType> value,
              bool write) {
    if (!reg.getDefiningOp<cbit::AllocOp>()) {
      return false;
    }
    const auto first = index ? getConstantIntValue(index) : 0;
    if (!first) {
      return false;
    }
    const auto width = value.getType().getWidth();
    size_t layer = 0;
    for (unsigned i = 0; i < width; ++i) {
      layer = std::max(layer, bits.lookup({reg, *first + i}));
    }
    if (!write) {
      ready[value] = layer;
      directResult = value;
      copySource = {reg, *first};
      measuredQubit = {};
      return true;
    }

    if (value == directResult && measuredQubit) {
      // The measurement occupies both its qubit and its destination bit.
      layer = std::max(layer + 1, ready.lookup(value));
      ready[measuredQubit] = layer;
      ready[value] = layer;
      depth = std::max(depth, layer);
      // Canonicalization can forward the result into a subsequent copy.
      copySource = {reg, *first};
    } else {
      layer = std::max(layer, ready.lookup(value));
      if (value == directResult) {
        // Only a direct copy synchronizes the source with the destination.
        for (unsigned i = 0; i < width; ++i) {
          bits[{copySource.first, copySource.second + i}] = layer;
        }
      }
      directResult = {};
    }
    for (unsigned i = 0; i < width; ++i) {
      bits[{reg, *first + i}] = layer;
    }
    measuredQubit = {};
    return true;
  }

  /// Each gate or modifier synchronizes all its qubits at one layer.
  bool gate(Operation* op) {
    directResult = {};
    measuredQubit = {};
    if (isa<CallOpInterface>(op)) {
      return false;
    }
    size_t layer = 0;
    SmallVector<Value> references;
    for (auto input : op->getOperands()) {
      if (isa<qc::QubitType>(input.getType())) {
        input = resolve(input);
        if (!input) {
          return false;
        }
        references.push_back(input);
      }
      layer = std::max(layer, ready.lookup(input));
      if (isa<qco::QubitType>(input.getType())) {
        ready.erase(input);
      }
    }
    if (op->getNumRegions() != 0) {
      // Modifier bodies can use classical values from the entry block.
      auto result = op->getRegion(0).walk([&](Operation* inner) {
        if (isa<CallOpInterface>(inner)) {
          return WalkResult::interrupt();
        }
        for (auto input : inner->getOperands()) {
          layer = std::max(layer, ready.lookup(input));
        }
        return WalkResult::advance();
      });
      if (result.wasInterrupted()) {
        return false;
      }
    }
    // A global phase has neither QC references nor QCO outputs.
    if (references.empty() && op->getNumResults() == 0) {
      return true;
    }
    if (!isa<qc::BarrierOp, qco::BarrierOp>(op)) {
      ++layer;
    }
    for (auto qubit : references) {
      ready[qubit] = layer;
    }
    for (auto result : op->getResults()) {
      ready[result] = layer;
    }
    if (auto measure = dyn_cast<qc::MeasureOp>(op)) {
      directResult = measure.getResult();
      measuredQubit = references.front();
    } else if (auto measure = dyn_cast<qco::MeasureOp>(op)) {
      directResult = measure.getResult();
      measuredQubit = measure.getQubitOut();
    }
    depth = std::max(depth, layer);
    return true;
  }

  bool visitNonGate(Operation* op) {
    if (op->hasTrait<OpTrait::ConstantLike>()) {
      return true;
    }
    if (auto load = dyn_cast<cbit::LoadOp>(op)) {
      return access(load.getReg(), load.getIndex(), load.getResult(),
                    /*write=*/false);
    }
    if (auto read = dyn_cast<cbit::ReadOp>(op)) {
      return access(read.getReg(), {}, read.getResult(), /*write=*/false);
    }
    if (auto store = dyn_cast<cbit::StoreOp>(op)) {
      return access(store.getReg(), store.getIndex(), store.getValue(),
                    /*write=*/true);
    }
    if (auto write = dyn_cast<cbit::WriteOp>(op)) {
      return access(write.getReg(), {}, write.getValue(), /*write=*/true);
    }
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      return isa<qc::QubitType>(load.getType());
    }
    if (auto cast = dyn_cast<memref::CastOp>(op)) {
      roots[cast.getResult()] = root(cast.getSource());
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      auto slot = qubitSlot(store.getMemRef(), store.getIndices());
      if (!slot || !isa<qc::QubitType>(store.getValue().getType())) {
        return false;
      }
      auto qubit = resolve(store.getValue());
      if (!qubit) {
        return false;
      }
      // Only a reference buffer needs initialization. Replacing a slot
      // would change the identity of qubits loaded before this store.
      if (slot->first.getDefiningOp<memref::AllocaOp>()) {
        elements.try_emplace(*slot, qubit);
      }
      return elements.lookup(*slot) == qubit;
    } else if (auto pack = dyn_cast<qtensor::FromElementsOp>(op)) {
      for (auto [i, qubit] : llvm::enumerate(pack.getElements())) {
        elements[{pack.getResult(), i}] = qubit;
      }
    } else if (auto extract = dyn_cast<qtensor::ExtractOp>(op)) {
      const auto index = getConstantIntValue(extract.getIndex());
      if (!index) {
        return false;
      }
      auto tensor = root(extract.getTensor());
      roots.erase(extract.getTensor());
      roots[extract.getOutTensor()] = tensor;
      if (auto qubit = elements.lookup({tensor, *index})) {
        ready[extract.getResult()] = ready.lookup(qubit);
        ready.erase(qubit);
      }
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
      const auto index = getConstantIntValue(insert.getIndex());
      if (!index) {
        return false;
      }
      auto tensor = root(insert.getDest());
      roots.erase(insert.getDest());
      roots[insert.getResult()] = tensor;
      elements[{tensor, *index}] = insert.getScalar();
    } else if (!isa<qc::AllocOp, qc::DeallocOp, qc::StaticOp, qco::AllocOp,
                    qco::StaticOp, qco::SinkOp, qtensor::AllocOp,
                    qtensor::DeallocOp, memref::AllocOp, memref::AllocaOp,
                    memref::DeallocOp, cbit::AllocOp, func::ReturnOp>(op)) {
      directResult = {};
      measuredQubit = {};
      if (op->getNumRegions() != 0 || isa<CallOpInterface>(op) ||
          !isMemoryEffectFree(op) ||
          llvm::any_of(op->getResultTypes(), holdsQubits)) {
        return false;
      }
      // Propagate each classical result once, even for shared expressions.
      size_t layer = 0;
      for (auto operand : op->getOperands()) {
        layer = std::max(layer, ready.lookup(operand));
      }
      if (layer != 0) {
        for (auto result : op->getResults()) {
          ready[result] = layer;
        }
      }
    }
    return true;
  }
};
} // namespace

static void inspectEntryPoint(func::FuncOp entry, QuantumProgramInfo& info,
                              bool localQubits) {
  if (info.hasControlFlow) {
    info.controlFlowCounts = countOperations(entry, /*controlFlowOnly=*/true);
  }
  CircuitDepth circuit;
  bool known = localQubits && info.controlFlowCounts.empty() &&
               entry.getBody().hasOneBlock();
  entry.getBody().walk<WalkOrder::PreOrder>([&](Operation* op) {
    const auto schedule = [&] {
      known = known && circuit.gate(op);
      return WalkResult::skip();
    };
    if (isa<qc::BarrierOp, qco::BarrierOp, qc::DelayOp, qco::DelayOp>(op)) {
      return schedule();
    }
    const auto record = [&](size_t arity) {
      ++info.numGates;
      info.numSingleQubitGates += arity == 1;
      info.numTwoQubitGates += arity == 2;
      // Count a modifier once even when its body contains several gates.
      return schedule();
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
        .Default([&](Operation*) {
          known = known && circuit.visitNonGate(op);
          return WalkResult::advance();
        });
  });
  if (known) {
    info.depth = circuit.depth;
  }
}

QuantumProgramInfo::QuantumProgramInfo(ModuleOp moduleOp)
    : operationCounts(countOperations(moduleOp)) {
  auto entry = mqt::getEntryPoint(moduleOp);
  const bool localQubits =
      entry && llvm::none_of(entry.getArgumentTypes(), holdsQubits);
  if (localQubits) {
    numQubits = 0;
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
  if (entry) {
    inspectEntryPoint(entry, *this, localQubits);
  }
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
