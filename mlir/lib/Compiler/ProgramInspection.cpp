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

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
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

/// Identifies a qubit, a bit, or a classical value for depth tracking. A qubit
/// or bit is a register value and a constant index, and a static qubit uses a
/// null register and its device index. A classical value uses itself and 0.
using DepthKey = std::pair<Value, int64_t>;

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

static std::string gateName(Operation* op) {
  return TypeSwitch<Operation*, std::string>(op)
      .Case<qc::UnitaryOpInterface, qco::UnitaryOpInterface>(
          [](auto gate) { return gateName(gate); })
      .Default([](Operation* other) {
        return other->getName().stripDialect().str();
      });
}

static std::map<std::string, size_t>
countOperationsIf(Operation* root, function_ref<bool(Operation*)> predicate) {
  std::map<std::string, size_t> counts;
  if (root != nullptr) {
    root->walk([&](Operation* op) {
      if (predicate(op)) {
        ++counts[op->getName().getStringRef().str()];
      }
    });
  }
  return counts;
}

/// Whether `type` is a qubit or a register of qubits, such as a QC memref or a
/// QCO tensor.
static bool holdsQubits(Type type) {
  if (auto shaped = dyn_cast<ShapedType>(type)) {
    type = shaped.getElementType();
  }
  return isa<qc::QubitType, qco::QubitType>(type);
}

static bool isMeasurement(Operation* op) {
  return isa<qc::MeasureOp, qco::MeasureOp>(op);
}

static bool isBarrier(Operation* op) {
  return isa<qc::BarrierOp, qco::BarrierOp>(op);
}

static bool isGateModifier(Operation* op) {
  return isa<qc::CtrlOp, qc::InvOp, qc::PowOp, qco::CtrlOp, qco::InvOp,
             qco::PowOp>(op);
}

static bool isCallOp(Operation* op) { return isa<CallOpInterface>(op); }

static bool isLoop(Operation* op) { return isa<LoopLikeOpInterface>(op); }

static bool isControlFlow(Operation* op) {
  return isa<BranchOpInterface, RegionBranchOpInterface>(op);
}

std::map<std::string, size_t> Program::operationCounts() const {
  return countOperationsIf(mod(), [](Operation*) { return true; });
}

static void forEachGate(ModuleOp moduleOp,
                        function_ref<void(Operation*, size_t)> visit) {
  auto entryPoint = mqt::getEntryPoint(moduleOp);
  if (!entryPoint) {
    return;
  }
  entryPoint.walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (isa<qc::BarrierOp, qco::BarrierOp>(op)) {
      return WalkResult::skip();
    }
    size_t arity = 1;
    if (auto gate = dyn_cast<qc::UnitaryOpInterface>(op)) {
      arity = gate.getNumQubits();
    } else if (auto gate = dyn_cast<qco::UnitaryOpInterface>(op)) {
      arity = gate.getNumQubits();
    } else if (!isa<qc::MeasureOp, qco::MeasureOp, qc::ResetOp, qco::ResetOp>(
                   op)) {
      return WalkResult::advance();
    }
    visit(op, arity);
    // Count each gate atomically, including modifiers.
    return WalkResult::skip();
  });
}

/// The key of a register slot, if its index is a known constant.
static std::optional<DepthKey> slotKey(Value reg, Value index) {
  if (auto constant = getConstantIntValue(index)) {
    return DepthKey(reg, *constant);
  }
  return std::nullopt;
}

static bool isQubitStore(Operation* op) {
  auto store = dyn_cast<memref::StoreOp>(op);
  return store && isa<qc::QubitType>(store.getValue().getType());
}

/// The slot of a QC qubit register access, if it has one constant index.
static std::optional<DepthKey> qubitSlot(Value buffer, ValueRange indices) {
  while (auto cast = buffer.getDefiningOp<memref::CastOp>()) {
    buffer = cast.getSource();
  }
  if (indices.size() != 1 || buffer.getDefiningOp<ViewLikeOpInterface>()) {
    return std::nullopt;
  }
  return slotKey(buffer, indices.front());
}

/// Give the classical `value` its own key that is ready at `depth`. A later
/// write to the source bit that `value` was read from has no effect on the
/// users of `value`.
static void snapshotKey(Value value, size_t depth,
                        llvm::DenseMap<DepthKey, size_t>& depthOf,
                        llvm::DenseMap<Value, DepthKey>& keyOf) {
  const DepthKey key(value, 0);
  keyOf[value] = key;
  depthOf[key] = depth;
}

/// Whether depth does not support `op` inside a modifier body.
static bool depthIsUnsupportedInBody(Operation* op) {
  return isControlFlow(op) || isLoop(op) || isCallOp(op);
}

/// Whether the body of a operation holds an unsupported operation.
static bool containsUnsupportedDepthOp(Operation* op) {
  for (Region& region : op->getRegions()) {
    WalkResult result = region.walk([](Operation* inner) {
      return depthIsUnsupportedInBody(inner) ? WalkResult::interrupt()
                                             : WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return true;
    }
  }
  return false;
}

/// The highest current depth of `keys`.
static size_t maxDepth(ArrayRef<DepthKey> keys,
                       const llvm::DenseMap<DepthKey, size_t>& depthOf) {
  size_t depth = 0;
  for (const DepthKey& key : keys) {
    depth = std::max(depth, depthOf.lookup(key));
  }
  return depth;
}

/// Add the key of `in` to `keys` and assign the same key to `out`.
static void continueKey(Value in, Value out, SmallVectorImpl<DepthKey>& keys,
                        llvm::DenseMap<Value, DepthKey>& keyOf) {
  if (auto it = keyOf.find(in); it != keyOf.end()) {
    keys.push_back(it->second);
    keyOf[out] = keys.back();
  }
}

/// Add a layer over the qubits behind `inputs` after the `classical` values
/// that the operation reads are ready. Reading a value does not change it.
/// Inputs and outputs correspond by position: in QC they are the same values,
/// in QCO each output continues the register slot of its input.
static void increaseDepth(ValueRange inputs, ValueRange outputs, bool addLayer,
                          llvm::DenseMap<DepthKey, size_t>& depthOf,
                          llvm::DenseMap<Value, DepthKey>& keyOf,
                          ArrayRef<DepthKey> classical = {}) {
  SmallVector<DepthKey> keys;
  for (auto [in, out] : llvm::zip_equal(inputs, outputs)) {
    continueKey(in, out, keys, keyOf);
  }
  const size_t depth =
      std::max(maxDepth(keys, depthOf), maxDepth(classical, depthOf)) +
      (addLayer ? 1 : 0);
  for (const DepthKey& key : keys) {
    depthOf[key] = depth;
  }
}

/// A measurement is one layer over its qubit and the bits it is stored to. The
/// bits are found by following the result to its `cbit.store` operations. The
/// result gets its own key, so values derived from it wait for the
/// measurement but not for later writes to those bits. Fails if the result is
/// stored to a `memref`, for example after `CBitToMemRef`.
static LogicalResult
increaseDepthMeasurement(Value qubitIn, Value qubitOut, Value result,
                         llvm::DenseMap<DepthKey, size_t>& depthOf,
                         llvm::DenseMap<Value, DepthKey>& keyOf) {
  SmallVector<DepthKey> keys;
  continueKey(qubitIn, qubitOut, keys, keyOf);

  for (Operation* user : result.getUsers()) {
    if (isa<memref::StoreOp>(user)) {
      return failure();
    }
    if (auto store = dyn_cast<cbit::StoreOp>(user)) {
      if (auto bit = slotKey(store.getReg(), store.getIndex())) {
        keys.push_back(*bit);
      }
    }
  }
  const size_t depth = maxDepth(keys, depthOf) + 1;
  for (const DepthKey& key : keys) {
    depthOf[key] = depth;
  }
  snapshotKey(result, maxDepth(keys, depthOf), depthOf, keyOf);
  return success();
}

/// Add the keys of the classical values that `value` depends on. Frontends may
/// derive values from loaded bits, for example with `arith.cmpi`, or read whole
/// registers with `cbit.read`. Fails if a loaded bit has no known key.
static LogicalResult
addClassicalKeys(Value value, SmallVectorImpl<DepthKey>& keys,
                 const llvm::DenseMap<Value, DepthKey>& keyOf) {
  if (auto it = keyOf.find(value); it != keyOf.end()) {
    keys.push_back(it->second);
    return success();
  }
  if (isa<BlockArgument>(value)) {
    return success();
  }
  BackwardSliceOptions options;
  options.inclusive = true;
  options.omitBlockArguments = true;
  options.omitUsesFromAbove = false;
  // Follow only classical data flow. In QCO, qubit values and register tensors
  // would otherwise lead to unrelated earlier measurements.
  options.filter = [](Operation* op) {
    return !llvm::all_of(op->getResultTypes(), holdsQubits);
  };
  llvm::SetVector<Operation*> slice;
  if (failed(getBackwardSlice(value, &slice, options))) {
    return failure();
  }
  for (Operation* op : slice) {
    WalkResult result = op->walk([&](Operation* inner) {
      if (isa<cbit::LoadOp, cbit::ReadOp>(inner)) {
        auto it = keyOf.find(inner->getResult(0));
        if (it == keyOf.end()) {
          return WalkResult::interrupt();
        }
        keys.push_back(it->second);
      } else if (auto load = dyn_cast<memref::LoadOp>(inner)) {
        if (!holdsQubits(load.getType())) {
          return WalkResult::interrupt();
        }
      } else if (isMeasurement(inner)) {
        Value bit = isa<qc::MeasureOp>(inner)
                        ? cast<qc::MeasureOp>(inner).getResult()
                        : cast<qco::MeasureOp>(inner).getResult();
        auto it = keyOf.find(bit);
        if (it == keyOf.end()) {
          return WalkResult::interrupt();
        }
        keys.push_back(it->second);
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return failure();
    }
  }
  return success();
}

/// Add the bit keys behind the classical operands of `op`, including values
/// that its body uses from above.
static LogicalResult
addClassicalOperandKeys(Operation* op, SmallVectorImpl<DepthKey>& keys,
                        const llvm::DenseMap<Value, DepthKey>& keyOf) {
  llvm::SetVector<Value> values;
  values.insert(op->operand_begin(), op->operand_end());
  getUsedValuesDefinedAbove(op->getRegions(), values);
  for (Value value : values) {
    // Qubit keys are tracked separately; only classical values read bits.
    if (!holdsQubits(value.getType()) &&
        failed(addClassicalKeys(value, keys, keyOf))) {
      return failure();
    }
  }
  return success();
}

/// Record which key the value or register of `op` belongs to. This never
/// changes a depth. A value whose key is unknown gets no entry; its first use
/// then fails. Fails only where a key would otherwise be lost without such a
/// use.
static LogicalResult trackKey(Operation* op,
                              llvm::DenseMap<Value, DepthKey>& keyOf,
                              llvm::DenseMap<Value, Value>& registerOf,
                              llvm::DenseMap<DepthKey, DepthKey>& qubitInSlot) {
  if (auto load = dyn_cast<memref::LoadOp>(op)) {
    // QC qubits keep their value, so the load fixes the slot for all uses.
    if (!isa<qc::QubitType>(load.getType())) {
      return success();
    }
    if (auto slot = qubitSlot(load.getMemRef(), load.getIndices())) {
      auto held = qubitInSlot.find(*slot);
      keyOf[load.getResult()] =
          held != qubitInSlot.end() ? held->second : *slot;
    }
  } else if (isQubitStore(op)) {
    // An unknown slot would lose which qubit later loads refer to.
    auto store = cast<memref::StoreOp>(op);
    auto slot = qubitSlot(store.getMemRef(), store.getIndices());
    if (!slot) {
      return failure();
    }
    if (auto it = keyOf.find(store.getValue()); it != keyOf.end()) {
      qubitInSlot[*slot] = it->second;
    }
  } else if (auto extract = dyn_cast<qtensor::ExtractOp>(op)) {
    // QCO: The remaining tensor continues the register of the source tensor.
    Value tensor = extract.getTensor();
    Value reg = registerOf.lookup_or(tensor, tensor);
    registerOf[extract.getOutTensor()] = reg;
    if (auto slot = slotKey(reg, extract.getIndex())) {
      auto held = qubitInSlot.find(*slot);
      keyOf[extract.getResult()] =
          held != qubitInSlot.end() ? held->second : *slot;
    }
  } else if (auto pack = dyn_cast<qtensor::FromElementsOp>(op)) {
    // QCO: Each slot of a packed tensor holds the key of its element.
    for (auto [index, element] : llvm::enumerate(pack.getElements())) {
      if (auto it = keyOf.find(element); it != keyOf.end()) {
        qubitInSlot[DepthKey(pack.getResult(), index)] = it->second;
      }
    }
  } else if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
    // QCO: The result continues the register of the destination tensor. The
    // linearity verifier frees a slot only when its own qubit is inserted
    // back, so the slot keeps its key.
    Value dest = insert.getDest();
    registerOf[insert.getResult()] = registerOf.lookup_or(dest, dest);
  } else if (isa<qc::AllocOp, qco::AllocOp>(op)) {
    Value qubit = op->getResult(0);
    keyOf[qubit] = DepthKey(qubit, 0);
  } else if (isa<qc::StaticOp, qco::StaticOp>(op)) {
    // Equal indices are the same physical qubit, so the key has no register.
    const auto index = isa<qc::StaticOp>(op)
                           ? cast<qc::StaticOp>(op).getIndex()
                           : cast<qco::StaticOp>(op).getIndex();
    keyOf[op->getResult(0)] = DepthKey(Value(), static_cast<int64_t>(index));
  }
  return success();
}

/// Compute the depth by assigning every qubit, bit, and classical value to a
/// key, and every operation to the layer after the deepest key it uses.
static std::optional<size_t> computeDepth(ModuleOp moduleOp) {
  auto entryPoint = mqt::getEntryPoint(moduleOp);
  if (!entryPoint) {
    return std::nullopt;
  }

  // The depth that each key has reached.
  llvm::DenseMap<DepthKey, size_t> depthOf;

  // The key that each qubit or classical value belongs to.
  llvm::DenseMap<Value, DepthKey> keyOf;

  // QCO: The register that each tensor continues.
  llvm::DenseMap<Value, Value> registerOf;

  // The key of the qubit that a register slot holds after a QC store or a QCO
  // packing.
  llvm::DenseMap<DepthKey, DepthKey> qubitInSlot;

  WalkResult result = entryPoint.walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (failed(trackKey(op, keyOf, registerOf, qubitInSlot))) {
      return WalkResult::interrupt();
    }
    // A qubit without a key has no known depth, so the result would be wrong.
    for (Value operand : op->getOperands()) {
      if (isa<qc::QubitType, qco::QubitType>(operand.getType()) &&
          !keyOf.contains(operand)) {
        return WalkResult::interrupt();
      }
    }
    // Gate modifiers are unsupported if they contain a loop, call, or control
    // flow.
    if (isGateModifier(op) && containsUnsupportedDepthOp(op)) {
      return WalkResult::interrupt();
    }
    if (isa<qc::UnitaryOpInterface, qco::UnitaryOpInterface>(op) &&
        !isCallOp(op)) {
      // A gate on no qubit, such as a global phase, has no layer, so its
      // classical operands do not matter.
      if (llvm::none_of(op->getOperandTypes(), [](Type type) {
            return isa<qc::QubitType, qco::QubitType>(type);
          })) {
        return WalkResult::skip();
      }
      // Barriers only align their qubits.
      const bool addLayer = !isBarrier(op);
      // Classical operands, such as angles, must be ready first.
      SmallVector<DepthKey> classical;
      if (failed(addClassicalOperandKeys(op, classical, keyOf))) {
        return WalkResult::interrupt();
      }
      if (auto gate = dyn_cast<qc::UnitaryOpInterface>(op)) {
        increaseDepth(gate.getQubits(), gate.getQubits(), addLayer, depthOf,
                      keyOf, classical);
      } else if (auto gate = dyn_cast<qco::UnitaryOpInterface>(op)) {
        increaseDepth(gate.getInputQubits(), gate.getOutputQubits(), addLayer,
                      depthOf, keyOf, classical);
      }
    } else if (auto store = dyn_cast<cbit::StoreOp>(op)) {
      // A bit copy, such as `c1 = c0`, adds no layer. The bit becomes ready
      // once the stored value is.
      auto bit = slotKey(store.getReg(), store.getIndex());
      if (!bit) {
        return WalkResult::interrupt();
      }
      SmallVector<DepthKey> sources;
      if (failed(addClassicalKeys(store.getValue(), sources, keyOf))) {
        return WalkResult::interrupt();
      }
      const size_t ready = maxDepth(sources, depthOf);
      size_t& depth = depthOf[*bit];
      depth = std::max(depth, ready);
    } else if (auto load = dyn_cast<cbit::LoadOp>(op)) {
      // A loaded bit is ready once the bit is. An unknown index gets no key,
      // so its first use fails.
      if (auto bit = slotKey(load.getReg(), load.getIndex())) {
        snapshotKey(load.getResult(), depthOf.lookup(*bit), depthOf, keyOf);
      }
    } else if (auto read = dyn_cast<cbit::ReadOp>(op)) {
      // A register value is ready once all of its bits are.
      size_t ready = 0;
      for (unsigned index = 0; index < read.getType().getWidth(); ++index) {
        ready = std::max(ready, depthOf.lookup(DepthKey(read.getReg(), index)));
      }
      snapshotKey(read.getResult(), ready, depthOf, keyOf);
    } else if (auto write = dyn_cast<cbit::WriteOp>(op)) {
      // A register write, such as `d = c` or `d = ~c`, adds no layer. Like in
      // Qiskit, every written bit waits for all bits that the value reads.
      const unsigned width = write.getValue().getType().getWidth();
      SmallVector<DepthKey> sources;
      if (failed(addClassicalKeys(write.getValue(), sources, keyOf))) {
        return WalkResult::interrupt();
      }
      const size_t ready = maxDepth(sources, depthOf);
      for (unsigned index = 0; index < width; ++index) {
        size_t& depth = depthOf[DepthKey(write.getReg(), index)];
        depth = std::max(depth, ready);
      }
    } else if (isMeasurement(op)) {
      LogicalResult measured = success();
      if (auto measure = dyn_cast<qc::MeasureOp>(op)) {
        measured =
            increaseDepthMeasurement(measure.getQubit(), measure.getQubit(),
                                     measure.getResult(), depthOf, keyOf);
      } else if (auto measure = dyn_cast<qco::MeasureOp>(op)) {
        measured = increaseDepthMeasurement(
            measure.getQubitIn(), measure.getQubitOut(), measure.getResult(),
            depthOf, keyOf);
      }
      if (failed(measured)) {
        return WalkResult::interrupt();
      }
    } else if (auto reset = dyn_cast<qc::ResetOp>(op)) {
      increaseDepth(reset.getQubit(), reset.getQubit(), true, depthOf, keyOf);
    } else if (auto reset = dyn_cast<qco::ResetOp>(op)) {
      increaseDepth(reset.getQubitIn(), reset.getQubitOut(), true, depthOf,
                    keyOf);
    } else if (auto delay = dyn_cast<qc::DelayOp>(op)) {
      // Like in Qiskit, a delay occupies its qubit for one layer.
      increaseDepth(delay.getQubit(), delay.getQubit(), true, depthOf, keyOf);
    } else if (auto delay = dyn_cast<qco::DelayOp>(op)) {
      increaseDepth(delay.getQubitIn(), delay.getQubitOut(), true, depthOf,
                    keyOf);
    } else if (isLoop(op) || isCallOp(op) || isControlFlow(op)) {
      // Loops, calls, and control flow, including classical conditionals, are
      // unsupported.
      return WalkResult::interrupt();
    } else {
      // Visit the bodies of operations without a depth rule.
      return WalkResult::advance();
    }
    return WalkResult::skip();
  });

  if (result.wasInterrupted()) {
    return std::nullopt;
  }

  size_t depth = 0;
  for (const auto& [key, keyDepth] : depthOf) {
    depth = std::max(depth, keyDepth);
  }
  return depth;
}

static QuantumProgramInfo inspectProgram(ModuleOp moduleOp) {
  QuantumProgramInfo info;
  auto entry = mqt::getEntryPoint(moduleOp);
  info.operationCounts =
      countOperationsIf(moduleOp, [](Operation*) { return true; });
  info.controlFlowCounts = countOperationsIf(entry, isControlFlow);
  if (entry && llvm::none_of(entry.getArgumentTypes(), holdsQubits)) {
    info.numQubits = 0;
  }
  const auto addAllocation = [&](const uint64_t size) {
    if (!info.numQubits) {
      return;
    }
    if (size > std::numeric_limits<uint64_t>::max() - *info.numQubits) {
      info.numQubits.reset();
    } else {
      *info.numQubits += size;
    }
  };
  moduleOp.walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (isa<ModuleOp>(op) && op != moduleOp) {
      return WalkResult::skip();
    }
    info.hasControlFlow |= isControlFlow(op);
    if (auto qubit = dyn_cast<qc::StaticOp>(op)) {
      info.staticQubits.push_back(qubit.getIndex());
    } else if (auto qubit = dyn_cast<qco::StaticOp>(op)) {
      info.staticQubits.push_back(qubit.getIndex());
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
          info.numQubits.reset();
        }
      }
    }
    return WalkResult::advance();
  });
  llvm::sort(info.staticQubits);
  const auto duplicates = std::ranges::unique(info.staticQubits);
  info.staticQubits.erase(duplicates.begin(), duplicates.end());
  if (info.numQubits && !info.staticQubits.empty()) {
    info.numQubits = info.staticQubits.size();
  }
  forEachGate(moduleOp, [&](Operation* op, const size_t numQubits) {
    ++info.numGates;
    info.numSingleQubitGates += numQubits == 1;
    info.numTwoQubitGates += numQubits == 2;
    ++info.gateCounts[gateName(op)];
  });

  info.depth = computeDepth(moduleOp);

  return info;
}
QuantumProgramInfo QCProgram::inspect() const { return inspectProgram(mod()); }
QuantumProgramInfo QCOProgram::inspect() const { return inspectProgram(mod()); }

QuantumProgramAnalysis::QuantumProgramAnalysis(ModuleOp moduleOp)
    : info_(inspectProgram(moduleOp)) {}

static size_t countGatesIf(ModuleOp moduleOp,
                           function_ref<bool(size_t)> predicate) {
  size_t count = 0;
  forEachGate(moduleOp, [&](Operation*, const size_t arity) {
    count += predicate(arity);
  });
  return count;
}

static std::map<std::string, size_t> countGatesByName(ModuleOp moduleOp) {
  std::map<std::string, size_t> counts;
  forEachGate(moduleOp, [&](Operation* op, size_t) { ++counts[gateName(op)]; });
  return counts;
}

size_t QCProgram::numGates() const {
  return countGatesIf(mod(), [](size_t) { return true; });
}

size_t QCProgram::numSingleQubitGates() const {
  return countGatesIf(mod(), [](const size_t arity) { return arity == 1; });
}

size_t QCProgram::numTwoQubitGates() const {
  return countGatesIf(mod(), [](const size_t arity) { return arity == 2; });
}

std::map<std::string, size_t> QCProgram::gateCounts() const {
  return countGatesByName(mod());
}

std::map<std::string, size_t> QCProgram::controlFlowCounts() const {
  return countOperationsIf(mqt::getEntryPoint(mod()), isControlFlow);
}

std::optional<size_t> QCProgram::depth() const { return computeDepth(mod()); }

size_t QCOProgram::numGates() const {
  return countGatesIf(mod(), [](size_t) { return true; });
}

size_t QCOProgram::numSingleQubitGates() const {
  return countGatesIf(mod(), [](const size_t arity) { return arity == 1; });
}

size_t QCOProgram::numTwoQubitGates() const {
  return countGatesIf(mod(), [](const size_t arity) { return arity == 2; });
}

std::map<std::string, size_t> QCOProgram::gateCounts() const {
  return countGatesByName(mod());
}

std::map<std::string, size_t> QCOProgram::controlFlowCounts() const {
  return countOperationsIf(mqt::getEntryPoint(mod()), isControlFlow);
}

std::optional<size_t> QCOProgram::depth() const { return computeDepth(mod()); }

} // namespace mlir
