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
  if (op->getNumRegions() == 0) {
    return op.getBaseSymbol().str();
  }
  auto& block = op->getRegion(0).front();
  auto inner = llvm::hasSingleElement(block.without_terminator())
                   ? dyn_cast<Gate>(&block.front())
                   : mqt::getSoleBodyUnitary<Gate>(block);
  if (!inner || inner.getNumQubits() != op.getNumTargets()) {
    return op.getBaseSymbol().str();
  }
  auto name = gateName(inner);
  if (isa<qc::CtrlOp, qco::CtrlOp>(op)) {
    if (inner->getNumRegions() == 0 && !isa<qc::CallOp, qco::CallOp>(inner)) {
      name.insert(0, op.getNumControls(), 'c');
      return name;
    }
    const auto controls = op.getNumControls();
    return "ctrl(" + (controls == 1 ? "" : std::to_string(controls) + ",") +
           name + ")";
  }
  return op.getBaseSymbol().str() + "(" + name + ")";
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
  auto constant = index.getDefiningOp<arith::ConstantIndexOp>();
  return constant ? constant.value() : getConstantIntValue(index);
}

namespace {
using Slot = std::pair<Value, int64_t>;

/// Schedule the entry block in order. Only QC qubits and classical registers
/// can change in place. QCO results and classical SSA values keep their layer.
struct CircuitDepth {
  struct Layers {
    size_t available = 0;
    size_t copied = 0;
    std::optional<unsigned> source = std::nullopt;
  };
  DenseMap<Value, Layers> ready;
  SmallVector<std::pair<Slot, bool>> sources; // Slot and saved-value flag.
  DenseMap<Slot, std::pair<size_t, size_t>> bits;
  struct Register {
    SmallVector<Operation*, 2> writes;
    size_t cursor = 0;
  };
  DenseMap<Value, Register> registers;
  DenseMap<Value, Value> roots;
  DenseMap<Slot, Value> elements;
  size_t depth = 0;
  std::pair<Value, Value> measurement; // Result bit and qubit.

  // Loads bind owned qubits and stores bind borrowed ones.
  template <class Storage, class Access>
  Value reference(Access op, Value value) {
    auto indices = op.getIndices();
    auto index =
        indices.size() == 1 ? constantIndex(indices.front()) : std::nullopt;
    if (!index) {
      return {};
    }
    auto reg = op.getMemRef();
    Value root = roots.lookup_or(reg, reg);
    const Slot cell{root, *index};
    return root.getDefiningOp<Storage>()
               ? elements.try_emplace(cell, value).first->second
               : elements.lookup(cell);
  }

  Value resolve(Value value) {
    if (auto site = value.getDefiningOp<qc::StaticOp>()) {
      return elements.try_emplace(Slot{Value{}, site.getIndex()}, value)
          .first->second;
    }
    if (auto load = value.getDefiningOp<memref::LoadOp>()) {
      return reference<memref::AllocOp>(load, value);
    }
    return value;
  }

  // A tensor update transfers ownership of its slots.
  bool transfer(Value input, Value index, Value output, Value qubit) {
    const auto at = constantIndex(index);
    if (!at) {
      return false;
    }
    auto root = roots.lookup_or(input, input);
    roots.erase(input);
    roots[output] = root;
    auto& cell = elements[{root, *at}];
    if (output.getDefiningOp<qtensor::InsertOp>()) {
      cell = qubit;
    } else if (cell) {
      ready[qubit] = ready.lookup(cell);
      ready.erase(cell);
      if (measurement.second == cell) {
        measurement.second = qubit;
      }
    }
    return true;
  }

  bool access(Value reg, Value index, TypedValue<IntegerType> value,
              bool write) {
    const auto first = index ? constantIndex(index) : 0;
    if (!first || !reg.getDefiningOp<cbit::AllocOp>()) {
      return false;
    }
    const auto width = value.getType().getWidth();
    const Slot target{reg, *first};
    size_t layer = 0;
    const auto wait = [&](Slot slot, bool read) {
      for (unsigned i = 0; i < width; ++i) {
        const auto [readable, writable] =
            bits.lookup({slot.first, slot.second + i});
        layer = std::max(layer, read ? readable : writable);
      }
    };
    wait(target, !write);
    const auto assign = [&](Slot slot, bool saved = false) {
      for (unsigned i = 0; i < width; ++i) {
        auto& bit = bits[{slot.first, slot.second + i}];
        bit = {layer, saved ? bit.second : layer};
      }
    };

    auto& [pending, pos] = registers[reg];
    auto [measured, qubit] = std::exchange(measurement, {});
    if (write) {
      ++pos;
      // A copy synchronizes both slots. Other users keep the original layer.
      if (value != measured) {
        if (auto it = ready.find(value); it != ready.end()) {
          auto& state = it->second;
          layer = std::max({layer, state.available, state.copied});
          if (state.source) {
            const auto& [source, saved] = sources[*state.source];
            wait(source, /*read=*/true);
            assign(source, saved);
          }
          state.copied = layer;
        }
        assign(target);
        return true;
      }
      // A measurement occupies its destination in the same layer.
      layer = std::max(layer + 1, ready.lookup(value).available);
      depth = std::max(depth, layer);
      ready[qubit] = {layer};
      assign(target);
    }
    auto& result = ready[value];
    result.available = layer;
    if (write && value.hasOneUse()) {
      return true;
    }
    // A copy after the next register write needs a snapshot.
    auto* next = pos == pending.size() ? nullptr : pending[pos];
    bool saved = false;
    for (auto* user : value.getUsers()) {
      if (!isa<cbit::StoreOp, cbit::WriteOp>(user)) {
        saved = true;
      } else if (next != nullptr && (user->getBlock() != next->getBlock() ||
                                     next->isBeforeInBlock(user))) {
        return true;
      }
    }
    result.source = static_cast<unsigned>(sources.size());
    sources.push_back({target, saved});
    return true;
  }

  /// Classical expressions and barriers propagate layers without adding one.
  bool schedule(Operation* op, bool addLayer) {
    measurement = {};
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
      measurement = {measure.getResult(), references.front()};
    } else if (auto measure = dyn_cast<qco::MeasureOp>(op)) {
      measurement = {measure.getResult(), measure.getQubitOut()};
    }
    return true;
  }

  bool visitNonGate(Operation* op) {
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      return isa<qc::QubitType>(load.getType());
    }
    if (auto store = dyn_cast<cbit::StoreOp>(op)) {
      return access(store.getReg(), store.getIndex(), store.getValue(), true);
    }
    if (auto load = dyn_cast<cbit::LoadOp>(op)) {
      return access(load.getReg(), load.getIndex(), load.getResult(), false);
    }
    if (auto read = dyn_cast<cbit::ReadOp>(op)) {
      return access(read.getReg(), {}, read.getResult(), false);
    }
    if (auto write = dyn_cast<cbit::WriteOp>(op)) {
      return access(write.getReg(), {}, write.getValue(), true);
    }
    if (auto cast = dyn_cast<memref::CastOp>(op)) {
      auto source = cast.getSource();
      roots[cast.getResult()] = roots.lookup_or(source, source);
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      auto qubit = resolve(store.getValue());
      return qubit && isa<qc::QubitType>(qubit.getType()) &&
             reference<memref::AllocaOp>(store, qubit) == qubit;
    } else if (auto pack = dyn_cast<qtensor::FromElementsOp>(op)) {
      for (auto [i, qubit] : llvm::enumerate(pack.getElements())) {
        elements[{pack.getResult(), i}] = qubit;
      }
    } else if (auto extract = dyn_cast<qtensor::ExtractOp>(op)) {
      return transfer(extract.getTensor(), extract.getIndex(),
                      extract.getOutTensor(), extract.getResult());
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
      return transfer(insert.getDest(), insert.getIndex(), insert.getResult(),
                      insert.getScalar());
    } else {
      return op->getNumRegions() == 0 && !isa<CallOpInterface>(op) &&
             isMemoryEffectFree(op) &&
             llvm::none_of(op->getResultTypes(), holdsQubits) &&
             schedule(op, /*addLayer=*/false);
    }
    return true;
  }
};

// Only primitive gates have a fixed name and arity across all instances.
struct OpStats {
  enum class Kind : uint8_t { Dynamic, Primitive, Other, Ignore };
  size_t total = 0;
  size_t gates = 0;
  size_t arity = 0;
  bool controlFlow = false;
  bool countOnly = false;
  Kind kind = Kind::Dynamic;
};
} // namespace

QuantumProgramInfo::QuantumProgramInfo(ModuleOp moduleOp) {
  auto entry = mqt::getEntryPoint(moduleOp);
  const bool localQubits =
      entry && llvm::none_of(entry.getArgumentTypes(), holdsQubits);
  if (localQubits) {
    numQubits.emplace(0);
  }
  const auto addAllocation = [&](std::optional<uint64_t> size) {
    if (!numQubits || !size ||
        *size > std::numeric_limits<uint64_t>::max() - *numQubits) {
      numQubits.reset();
    } else {
      *numQubits += *size;
    }
  };
  CircuitDepth circuit;
  auto* entryBlock =
      localQubits && entry.getBody().hasOneBlock() ? &entry.front() : nullptr;
  DenseMap<OperationName, OpStats> stats;
  using Kind = OpStats::Kind;
  moduleOp.walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (isa<ModuleOp>(op) && op != moduleOp) {
      countOperations(op, operationCounts);
      return WalkResult::skip();
    }
    auto& stat = stats[op->getName()];
    if (++stat.total == 1) {
      stat.controlFlow = isa<BranchOpInterface, RegionBranchOpInterface>(op);
      hasControlFlow |= stat.controlFlow;
    }
    if (stat.countOnly) {
      return WalkResult::advance();
    }
    stat.kind = Kind::Ignore;
    TypeSwitch<Operation*>(op)
        .Case<cbit::StoreOp, cbit::WriteOp>([&](auto write) {
          stat.kind = Kind::Other;
          if (op->getBlock() == entryBlock) {
            circuit.registers[write.getReg()].writes.push_back(op);
          }
        })
        .Case<qc::StaticOp, qco::StaticOp>(
            [&](auto qubit) { staticQubits.push_back(qubit.getIndex()); })
        .Case<qc::AllocOp, qco::AllocOp>([&](Operation*) { addAllocation(1); })
        .Case<memref::AllocOp, qtensor::AllocOp>([&](auto alloc) {
          ShapedType type = alloc.getType();
          if (isa<memref::AllocOp>(op) &&
              !isa<qc::QubitType>(type.getElementType())) {
            return;
          }
          addAllocation(type.hasStaticShape() ? type.tryGetNumElements()
                                              : std::nullopt);
        })
        .Default([&](Operation*) {
          stat.countOnly = true;
          if (!op->hasTrait<OpTrait::ConstantLike>() &&
              !isa<qc::DeallocOp, qco::SinkOp, memref::AllocaOp,
                   memref::DeallocOp, qtensor::DeallocOp, cbit::AllocOp,
                   func::ReturnOp>(op)) {
            stat.kind = Kind::Dynamic;
          }
        });
    return WalkResult::advance();
  });
  if (entry) {
    bool known = entryBlock != nullptr;
    entry.getBody().walk<WalkOrder::PreOrder>([&](Operation* op) {
      auto& stat = stats[op->getName()];
      if (stat.kind == Kind::Dynamic) {
        const bool delay = isa<qc::DelayOp, qco::DelayOp>(op);
        if (delay || isa<qc::BarrierOp, qco::BarrierOp>(op)) {
          known = known && circuit.schedule(op, delay);
          return WalkResult::skip();
        }
        stat.kind = Kind::Primitive;
        TypeSwitch<Operation*>(op)
            .Case<qc::MeasureOp, qco::MeasureOp, qc::ResetOp, qco::ResetOp>(
                [&](Operation*) { stat.arity = 1; })
            .Case<qc::UnitaryOpInterface, qco::UnitaryOpInterface>(
                [&](auto gate) {
                  stat.arity = gate.getNumQubits();
                  const bool call = isa<qc::CallOp, qco::CallOp>(op);
                  if (call || op->getNumRegions() != 0 ||
                      isa<qc::UnitaryOp, qco::UnitaryOp>(op)) {
                    ++gateCounts[gateName(gate)];
                    known = known && !call;
                    stat.kind = Kind::Dynamic;
                  }
                })
            .Default([&](Operation*) { stat.kind = Kind::Other; });
      }
      if (stat.kind == Kind::Other || stat.kind == Kind::Ignore) {
        if (stat.controlFlow) {
          ++controlFlowCounts[op->getName().getStringRef().str()];
          known = false;
        }
        known =
            known && (stat.kind == Kind::Ignore || circuit.visitNonGate(op));
        return WalkResult::advance();
      }
      stat.gates += stat.kind == Kind::Primitive;
      ++numGates;
      numSingleQubitGates += stat.arity == 1;
      numTwoQubitGates += stat.arity == 2;
      known = known && circuit.schedule(op, stat.arity != 0);
      return WalkResult::skip();
    });
    if (known) {
      depth = circuit.depth;
    }
  }
  for (const auto& [name, stat] : stats) {
    operationCounts[name.getStringRef().str()] += stat.total;
    if (stat.gates != 0) {
      gateCounts[name.stripDialect().str()] += stat.gates;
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
