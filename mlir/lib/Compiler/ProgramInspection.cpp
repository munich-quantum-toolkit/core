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

#include "mlir/Dialect/Arith/IR/Arith.h"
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

static void countOperations(Operation* root,
                            std::map<std::string, size_t>& result) {
  DenseMap<OperationName, size_t> counts;
  root->walk([&](Operation* op) { ++counts[op->getName()]; });
  for (const auto& [name, count] : counts) {
    result[name.getStringRef().str()] += count;
  }
}

std::map<std::string, size_t> Program::operationCounts() const {
  std::map<std::string, size_t> result;
  countOperations(module(), result);
  return result;
}

static bool holdsQubits(Type type) {
  return isa<qc::QubitType, qco::QubitType>(getElementTypeOrSelf(type));
}

static std::optional<int64_t> constantIndex(Value index) {
  // Avoid folding the same constant on each register access.
  if (auto constant = index.getDefiningOp<arith::ConstantIndexOp>()) {
    return constant.value();
  }
  return getConstantIntValue(index);
}

namespace {
using Slot = std::pair<Value, int64_t>;

/// Schedule the entry block in order. Only QC qubits and classical registers
/// can change in place. QCO results and classical SSA values keep their layer.
struct CircuitDepth {
  struct Layers {
    size_t available = 0;
    size_t copied = 0;
  };
  DenseMap<Value, Layers> ready;
  DenseMap<Slot, size_t> bits;
  DenseMap<Value, Value> roots;
  DenseMap<Slot, Value> elements;
  size_t depth = 0;

  // Constants and tensor operations may separate a read or measurement
  // from its destination. Later uses of the same value are snapshots.
  struct PendingWrite {
    Value value;
    Value qubit;
    Slot source;
    bool forwarded = false;
  } pending{};

  std::optional<Slot> slot(Value input, ValueRange indices, Value output = {}) {
    if (indices.size() != 1) {
      return std::nullopt;
    }
    auto index = constantIndex(indices.front());
    if (!index) {
      return std::nullopt;
    }
    auto root = roots.lookup_or(input, input);
    if (output) {
      // Tensor updates transfer ownership of the same slots.
      roots.erase(input);
      roots[output] = root;
    }
    return Slot{root, *index};
  }

  /// Resolve QC references to one representative per qubit.
  Value resolve(Value qubit) {
    if (auto site = qubit.getDefiningOp<qc::StaticOp>()) {
      const Slot key{Value{}, static_cast<int64_t>(site.getIndex())};
      return elements.try_emplace(key, qubit).first->second;
    }
    auto load = qubit.getDefiningOp<memref::LoadOp>();
    if (!load) {
      return qubit;
    }
    auto key = slot(load.getMemRef(), load.getIndices());
    if (!key) {
      return {};
    }
    if (key->first.getDefiningOp<memref::AllocOp>()) {
      return elements.try_emplace(*key, qubit).first->second;
    }
    return elements.lookup(*key);
  }

  bool access(Value reg, Value index, TypedValue<IntegerType> value,
              bool write) {
    if (!reg.getDefiningOp<cbit::AllocOp>()) {
      return false;
    }
    const auto first = index ? constantIndex(index) : 0;
    if (!first) {
      return false;
    }
    const auto width = value.getType().getWidth();
    size_t layer = 0;
    for (unsigned i = 0; i < width; ++i) {
      layer = std::max(layer, bits.lookup({reg, *first + i}));
    }
    const Slot target{reg, *first};
    if (!write) {
      ready[value] = {layer};
      pending = {value, {}, target};
      return true;
    }

    const auto assign = [&](Slot dest) {
      for (unsigned i = 0; i < width; ++i) {
        bits[{dest.first, dest.second + i}] = layer;
      }
    };
    if (value == pending.value && pending.qubit) {
      // A measurement occupies its destination in the same layer.
      auto& measured = ready[value].available;
      layer = std::max(layer + 1, measured);
      measured = layer;
      ready[pending.qubit] = {layer};
      depth = std::max(depth, layer);
      // Canonicalization can forward the result to one later bit copy.
      pending = {value, {}, target, value.hasNUses(2)};
    } else {
      if (auto it = ready.find(value); it != ready.end()) {
        // Copies share a bit. Other uses see the original value.
        auto& [available, copied] = it->second;
        layer = std::max({layer, available, copied});
        copied = layer;
      }
      if (value == pending.value) {
        assign(pending.source);
      }
      pending = {};
    }
    assign(target);
    return true;
  }

  /// Classical expressions and barriers propagate layers without adding one.
  bool schedule(Operation* op, bool addLayer) {
    if (!pending.forwarded) {
      pending = {};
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
      if (auto it = ready.find(input); it != ready.end()) {
        layer = std::max(layer, it->second.available);
        // Each QCO qubit has exactly one use.
        if (isa<qco::QubitType>(input.getType())) {
          ready.erase(it);
        }
      }
    }
    // A modifier may capture classical values from outside its body.
    for (auto& region : op->getRegions()) {
      auto walk = region.walk([&](Operation* inner) {
        for (auto input : inner->getOperands()) {
          layer = std::max(layer, ready.lookup(input).available);
        }
        return isa<CallOpInterface>(inner) ? WalkResult::interrupt()
                                           : WalkResult::advance();
      });
      if (walk.wasInterrupted()) {
        return false;
      }
    }
    if (addLayer) {
      ++layer;
      depth = std::max(depth, layer);
    }
    if (layer == 0) {
      return true;
    }
    for (auto qubit : references) {
      ready[qubit] = {layer};
    }
    for (auto result : op->getResults()) {
      ready.try_emplace(result, Layers{layer});
    }
    if (auto measure = dyn_cast<qc::MeasureOp>(op)) {
      pending = {measure.getResult(), references.front(), {}};
    } else if (auto measure = dyn_cast<qco::MeasureOp>(op)) {
      pending = {measure.getResult(), measure.getQubitOut(), {}};
    }
    return true;
  }

  bool visitNonGate(Operation* op) {
    if (op->hasTrait<OpTrait::ConstantLike>() ||
        isa<qc::AllocOp, qc::DeallocOp, qc::StaticOp, qco::AllocOp,
            qco::StaticOp, qco::SinkOp, qtensor::AllocOp, qtensor::DeallocOp,
            memref::AllocOp, memref::AllocaOp, memref::DeallocOp, cbit::AllocOp,
            func::ReturnOp>(op)) {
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
    if (auto cast = dyn_cast<memref::CastOp>(op)) {
      auto source = cast.getSource();
      roots[cast.getResult()] = roots.lookup_or(source, source);
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      auto key = slot(store.getMemRef(), store.getIndices());
      if (!key || !isa<qc::QubitType>(store.getValue().getType())) {
        return false;
      }
      // Reference buffers can borrow a qubit, but cannot replace it.
      auto qubit = resolve(store.getValue());
      if (key->first.getDefiningOp<memref::AllocaOp>()) {
        elements.try_emplace(*key, qubit);
      }
      return qubit && elements.lookup(*key) == qubit;
    } else if (auto pack = dyn_cast<qtensor::FromElementsOp>(op)) {
      for (auto [i, qubit] : llvm::enumerate(pack.getElements())) {
        elements[{pack.getResult(), i}] = qubit;
      }
    } else if (auto extract = dyn_cast<qtensor::ExtractOp>(op)) {
      auto key =
          slot(extract.getTensor(), extract.getIndex(), extract.getOutTensor());
      if (!key) {
        return false;
      }
      if (auto qubit = elements.lookup(*key)) {
        auto result = extract.getResult();
        ready[result] = ready.lookup(qubit);
        ready.erase(qubit);
        if (pending.qubit == qubit) {
          pending.qubit = result;
        }
      }
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
      auto key = slot(insert.getDest(), insert.getIndex(), insert.getResult());
      if (!key) {
        return false;
      }
      elements[*key] = insert.getScalar();
    } else {
      return op->getNumRegions() == 0 && !isa<CallOpInterface>(op) &&
             isMemoryEffectFree(op) &&
             llvm::none_of(op->getResultTypes(), holdsQubits) &&
             schedule(op, /*addLayer=*/false);
    }
    return true;
  }
};

// Operation interfaces and primitive gate arities are fixed by the name.
// Calls, modifiers and explicit unitaries need per-instance inspection.
struct OpStats {
  size_t total = 0;
  size_t gates = 0;
  size_t arity = 0;
  bool controlFlow = false;
};

} // namespace

static void inspectEntryPoint(func::FuncOp entry, QuantumProgramInfo& info,
                              bool localQubits,
                              DenseMap<OperationName, OpStats>& stats) {
  CircuitDepth circuit;
  bool known = localQubits && entry.getBody().hasOneBlock();
  entry.getBody().walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      known = known && isa<qc::QubitType>(load.getType());
      return WalkResult::skip();
    }
    const auto record = [&](size_t arity) {
      ++info.numGates;
      info.numSingleQubitGates += arity == 1;
      info.numTwoQubitGates += arity == 2;
      known = known && circuit.schedule(op, arity != 0);
      return WalkResult::skip();
    };
    auto& kind = stats[op->getName()];
    if (kind.gates != 0) {
      ++kind.gates;
      return record(kind.arity);
    }
    const bool delay = isa<qc::DelayOp, qco::DelayOp>(op);
    if (delay || isa<qc::BarrierOp, qco::BarrierOp>(op)) {
      known = known && circuit.schedule(op, delay);
      return WalkResult::skip();
    }
    return TypeSwitch<Operation*, WalkResult>(op)
        .Case<qc::UnitaryOpInterface, qco::UnitaryOpInterface>([&](auto gate) {
          const auto arity = gate.getNumQubits();
          const bool call = isa<qc::CallOp, qco::CallOp>(op);
          if (!call && op->getNumRegions() == 0 &&
              !isa<qc::UnitaryOp, qco::UnitaryOp>(op)) {
            kind.arity = arity;
            ++kind.gates;
          } else {
            ++info.gateCounts[gateName(gate)];
            known = known && !call;
          }
          return record(arity);
        })
        .Case<qc::MeasureOp, qco::MeasureOp, qc::ResetOp, qco::ResetOp>(
            [&](Operation*) {
              kind.arity = 1;
              ++kind.gates;
              return record(1);
            })
        .Default([&](Operation*) {
          if (kind.controlFlow) {
            ++info.controlFlowCounts[op->getName().getStringRef().str()];
            known = false;
          }
          known = known && circuit.visitNonGate(op);
          return WalkResult::advance();
        });
  });
  if (known) {
    info.depth = circuit.depth;
  }
}

QuantumProgramInfo::QuantumProgramInfo(ModuleOp moduleOp) {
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
  DenseMap<OperationName, OpStats> stats;
  moduleOp.walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (isa<ModuleOp>(op) && op != moduleOp) {
      countOperations(op, operationCounts);
      return WalkResult::skip();
    }
    auto& kind = stats[op->getName()];
    if (++kind.total == 1) {
      kind.controlFlow = isa<BranchOpInterface, RegionBranchOpInterface>(op);
      hasControlFlow |= kind.controlFlow;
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
    inspectEntryPoint(entry, *this, localQubits, stats);
  }
  for (const auto& [name, kind] : stats) {
    operationCounts[name.getStringRef().str()] += kind.total;
    if (kind.gates != 0) {
      gateCounts[name.stripDialect().str()] += kind.gates;
    }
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
