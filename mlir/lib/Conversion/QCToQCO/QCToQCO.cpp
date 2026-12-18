/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCToQCO/QCToQCO.h"

#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

namespace mlir {

#define GEN_PASS_DEF_QCTOQCO
#include "mqt/Conversion/QCToQCO/QCToQCO.h.inc"

namespace {

/// Provenance for a register-backed QC qubit reference.
struct RegisterAccess {
  /// Original memref, retained until all QC uses have been lowered.
  Value reg;
  /// Index of the qubit within its register.
  Value index;
  std::optional<int64_t> position =
      index ? getConstantIntValue(index) : std::nullopt;
};

/// Indices already used for one register by a quantum operation.
struct SeenRegisterIndices {
  llvm::SmallDenseSet<int64_t, 4> constants;
  SmallVector<Value, 4> dynamicValues;
};

/// A constant register position that a structured operation carries as a
/// single qubit. The index stays null until it is materialized outside the
/// operation.
struct SlotCapture {
  Value reg;
  int64_t position;
  Value index;
};

/// Quantum values a structured operation carries, in operand order: complete
/// register tensors, single register slots, then standalone qubits.
struct StructuredValues {
  SmallVector<Value> qubits;
  SmallVector<Value> registers;
  SmallVector<SlotCapture> slots;
};

/// Facts shared across regions. Source references remain valid until all
/// users have been converted.
struct LoweringState {
  IRRewriter rewriter;
  DenseMap<OperationName, OperationName> gates;
  DictionaryAttr emptyAttributes;
  qco::QubitType qubitType;
  SmallVector<Operation*> sources;
  SmallVector<std::pair<Block*, unsigned>> sourceArgumentBlocks;

  DenseMap<Operation*, StructuredValues> captures;

  explicit LoweringState(MLIRContext* ctx)
      : rewriter(ctx), emptyAttributes(DictionaryAttr::get(ctx)),
        qubitType(qco::QubitType::get(ctx)) {
    auto add = [&](StringRef source, StringRef target) {
      gates.try_emplace(OperationName(source, ctx), target, ctx);
    };
    add(qc::GPhaseOp::getOperationName(), qco::GPhaseOp::getOperationName());
    add(qc::ResetOp::getOperationName(), qco::ResetOp::getOperationName());
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  add(qc::KEY##Op::getOperationName(), qco::KEY##Op::getOperationName());
#include "mqt/Conversion/GateTable.def"
  }

  /// Cache references used more than once and aliases of buffer elements.
  /// A single-use load already contains all the information we need.
  DenseMap<Value, RegisterAccess> accesses;

  [[nodiscard]] RegisterAccess accessFor(Value ref) const {
    if (auto it = accesses.find(ref); it != accesses.end()) {
      return it->second;
    }
    if (auto load = ref.getDefiningOp<memref::LoadOp>();
        load && isa<qc::QubitType>(ref.getType())) {
      return {.reg = load.getMemref(), .index = load.getIndices().front()};
    }
    return {};
  }

  /// Immutable qubit reference buffers, in slot order.
  DenseMap<Value, SmallVector<Value>> referenceBuffers;
  // Keep contiguous runs together, in helper argument order.
  struct Slice {
    memref::LoadOp first;
    int64_t width;
  };
  DenseMap<Value, SmallVector<Slice, 1>> slices;
};

} // namespace

/// Returns whether a type is ranked or unranked QC qubit storage.
[[nodiscard]] static bool isQubitMemrefType(Type type) {
  const auto memref = dyn_cast<BaseMemRefType>(type);
  return memref && isa<qc::QubitType>(memref.getElementType());
}

/// Identify references to qubits and qubit registers.
[[nodiscard]] static bool isQCType(Type type) {
  return isa<qc::QubitType>(type) || isQubitMemrefType(type);
}

/// Hoist static qubit references into their function's entry block and keep
/// one reference per index, so each physical qubit has a single QC value.
static void normalizeStaticQubits(ArrayRef<qc::StaticOp> statics) {
  DenseMap<std::pair<Operation*, uint64_t>, qc::StaticOp> canonical;
  for (auto op : statics) {
    auto function = op->getParentOfType<func::FuncOp>();
    // Pre-order collection visits a dominating reference first.
    const auto [kept, inserted] =
        canonical.try_emplace({function, op.getIndex()}, op);
    if (!inserted) {
      op.getQubit().replaceAllUsesWith(kept->second.getQubit());
      op.erase();
      continue;
    }
    auto& entry = function.getBody().front();
    if (op->getBlock() != &entry) {
      op->moveBefore(&entry, entry.begin());
    }
  }
}

static bool supportedStructuredControlFlow(Operation* operation) {
  return isa<scf::ForOp, scf::WhileOp, scf::IfOp, scf::IndexSwitchOp>(
      operation);
}

/// Gate-set programs can own fresh qubits returned by helpers.
static bool isOwnedBufferElement(Value qubit) {
  if (auto call = qubit.getDefiningOp<func::CallOp>()) {
    return mqt::preservesProgramQubits(call);
  }
  return isa_and_nonnull<qc::AllocOp>(qubit.getDefiningOp());
}

/// Returns a register index as a constant, folding constant index arithmetic.
[[nodiscard]] static std::optional<int64_t> constantIndex(Value index) {
  if (const auto constant = getConstantIntValue(index)) {
    return constant;
  }
  if (auto attr =
          dyn_cast_if_present<IntegerAttr>(mqt::valueToConstantAttr(index))) {
    return attr.getInt();
  }
  return std::nullopt;
}

/// Returns whether two index values compute the same value, as CSE would find.
[[nodiscard]] static bool sameIndexComputation(Value lhs, Value rhs) {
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

/// Return the extent when it is known, including constant dynamic sizes.
static std::optional<int64_t> registerExtent(Value reg) {
  const auto size = cast<MemRefType>(reg.getType()).getDimSize(0);
  if (!ShapedType::isDynamic(size)) {
    return size;
  }
  if (auto alloc = reg.getDefiningOp<memref::AllocOp>()) {
    return getConstantIntValue(alloc.getDynamicSizes().front());
  }
  return std::nullopt;
}

/// Validates a static reference buffer and records its slots.
[[nodiscard]] static LogicalResult
collectReferenceBuffer(memref::AllocaOp allocation, LoweringState& state,
                       DominanceInfo& dominance) {
  auto type = allocation.getType();
  auto function = allocation->getParentOfType<func::FuncOp>();
  if (!function || allocation->getBlock() != &function.getBody().front() ||
      !type.hasStaticShape() || type.getDimSize(0) <= 0 ||
      !type.getLayout().isIdentity() || type.getMemorySpace()) {
    return allocation.emitOpError(
        "requires an entry-block, non-empty static "
        "qubit reference buffer with identity layout");
  }
  // A slot can have later identity stores. Find its first initializer among
  // this buffer's own uses, which MLIR does not keep in program order.
  SmallVector<memref::StoreOp> initializers(
      static_cast<size_t>(type.getDimSize(0)));
  for (auto* user : allocation->getUsers()) {
    auto store = dyn_cast<memref::StoreOp>(user);
    if (!store || store->getBlock() != allocation->getBlock() ||
        (!store.getValue().getDefiningOp<qc::StaticOp>() &&
         !store.getValue().getDefiningOp<memref::LoadOp>() &&
         !isOwnedBufferElement(store.getValue()))) {
      continue;
    }
    const auto index = getConstantIntValue(store.getIndices().front());
    if (index && *index >= 0 && *index < type.getDimSize(0)) {
      auto& first = initializers[*index];
      if (!first || store->isBeforeInBlock(first)) {
        first = store;
      }
    }
  }

  auto reg = allocation.getResult();
  Operation* finalInitialization = nullptr;
  for (auto store : initializers) {
    if (!store) {
      return allocation.emitOpError(
          "reference buffers must be fully initialized");
    }
    if (finalInitialization == nullptr ||
        finalInitialization->isBeforeInBlock(store)) {
      finalInitialization = store;
    }
  }
  const auto first = initializers.front().getValue();
  auto borrowed = first.getDefiningOp<memref::LoadOp>();
  for (auto* user : allocation->getUsers()) {
    if (isa<memref::StoreOp>(user)) {
      if (borrowed) {
        auto slot = getConstantIntValue(
            cast<memref::StoreOp>(user).getIndices().front());
        if (!slot || *slot < 0 || *slot >= type.getDimSize(0) ||
            initializers[*slot] != user) {
          return user->emitOpError("cannot overwrite a borrowed register");
        }
      }
      continue;
    }
    if (!(isa<func::CallOp>(user) ||
          (!borrowed && isa<memref::LoadOp>(user))) ||
        !dominance.properlyDominates(finalInitialization, user)) {
      return user->emitOpError("reference initialization must precede "
                               "all register loads and helper calls");
    }
  }
  if (borrowed) {
    auto& slices = state.slices[reg];
    RegisterAccess previous;
    for (auto store : initializers) {
      auto load = store.getValue().getDefiningOp<memref::LoadOp>();
      if (!load) {
        return store.emitOpError("cannot mix owned and borrowed qubits");
      }
      auto access = state.accessFor(load);
      auto extent = registerExtent(access.reg);
      if (access.position &&
          (*access.position < 0 || (extent && *access.position >= *extent))) {
        return store.emitOpError("borrowed register is out of bounds");
      }
      if (previous.reg == access.reg && previous.position && access.position &&
          *access.position - *previous.position == 1) {
        ++slices.back().width;
      } else {
        slices.push_back({load, 1});
      }
      previous = access;
    }
    return success();
  }
  auto& elements = state.referenceBuffers[allocation];
  elements.reserve(initializers.size());
  for (auto store : initializers) {
    auto qubit = store.getValue();
    if (qubit.getDefiningOp<memref::LoadOp>()) {
      return store.emitOpError("cannot mix owned and borrowed qubits");
    }
    if (!state.accesses
             .try_emplace(qubit,
                          RegisterAccess{
                              .reg = reg,
                              .index = store.getIndices().front(),
                          })
             .second) {
      return store.emitOpError("reference buffers require distinct qubits "
                               "initialized once per slot");
    }
    elements.push_back(qubit);
  }
  for (auto reference : elements) {
    const bool owned = !reference.getDefiningOp<qc::StaticOp>();
    if (owned && !dominance.properlyDominates(reference.getDefiningOp(),
                                              allocation.getOperation())) {
      return allocation.emitOpError(
          "owned reference buffers require their qubits before storage");
    }
    for (auto* user : reference.getUsers()) {
      if ((!owned || isa<qc::DeallocOp>(user)) &&
          !dominance.properlyDominates(allocation.getOperation(), user)) {
        return user->emitOpError(
            "reference buffers must precede physical qubit uses and owned "
            "qubit releases");
      }
    }
  }
  return success();
}

/// Rejects register-backed operands that alias within one operation.
[[nodiscard]] static LogicalResult
checkDistinctOperands(Operation* operation, const LoweringState& state) {
  if (operation->getNumOperands() < 2) {
    return success();
  }
  ValueRange operands;
  DenseSet<Value> borrowedRegisters;
  if (auto unitary = dyn_cast<qc::UnitaryOpInterface>(operation)) {
    operands = unitary.getQubits();
  } else if (auto call = dyn_cast<func::CallOp>(operation)) {
    operands = call.getOperands();
    for (auto operand : call.getOperands()) {
      if (isQubitMemrefType(operand.getType()) &&
          !borrowedRegisters.insert(operand).second) {
        return call.emitOpError("requires distinct borrowed register operands");
      }
    }
    for (auto view : operands) {
      auto slices = state.slices.find(view);
      if (slices == state.slices.end()) {
        continue;
      }
      for (auto slice : slices->second) {
        if (borrowedRegisters.contains(slice.first.getMemref())) {
          return call.emitOpError(
              "cannot borrow a register together with a slice of it");
        }
      }
    }
  }
  if (operands.size() < 2) {
    return success();
  }
  if (failed(qc::verifyDistinctQubitOperands(operation, operands))) {
    return failure();
  }
  if (state.accesses.empty() && llvm::none_of(operands, [](Value v) {
        return v.getDefiningOp<memref::LoadOp>() != nullptr;
      })) {
    return success();
  }

  llvm::SmallDenseMap<Value, SeenRegisterIndices, 4> registerIndices;
  for (auto qubit : operands) {
    if (!isa<qc::QubitType>(qubit.getType())) {
      continue;
    }
    auto access = state.accessFor(qubit);
    if (!access.reg) {
      continue;
    }
    if (borrowedRegisters.contains(access.reg)) {
      return operation->emitOpError(
          "cannot borrow a register together with one of its qubits");
    }
    auto& seen = registerIndices[access.reg];
    if (const auto constant =
            access.position ? access.position : constantIndex(access.index)) {
      if (!seen.constants.insert(*constant).second) {
        return operation->emitOpError(
            "requires distinct qubit operands; register-backed operands "
            "have the same constant index");
      }
      continue;
    }
    if (llvm::any_of(seen.dynamicValues, [&](Value index) {
          return sameIndexComputation(index, access.index);
        })) {
      return operation->emitOpError(
          "requires distinct qubit operands; register-backed operands use "
          "the same dynamic index");
    }
    seen.dynamicValues.push_back(access.index);
  }
  return success();
}

/// Rejects stores that move a qubit to another register slot.
[[nodiscard]] static LogicalResult checkRegisterStore(memref::StoreOp store,
                                                      LoweringState& state) {
  auto access = state.accessFor(store.getValue());
  if (access.reg != store.getMemref()) {
    return store.emitOpError(
        "cannot replace a qubit in a stable register slot");
  }
  const auto source = constantIndex(access.index);
  const auto dest = constantIndex(store.getIndices().front());
  if (source && dest && *source != *dest) {
    return store.emitOpError(
        "cannot replace a qubit in a stable register slot");
  }
  return success();
}

/// Check after hoisting static qubits, which can introduce new captures.
static bool hasUnsupportedQuantumCapture(Operation* op) {
  if (op->getNumRegions() == 0 ||
      op->hasTrait<OpTrait::IsIsolatedFromAbove>() ||
      supportedStructuredControlFlow(op) ||
      isa<qc::InvOp, qc::CtrlOp, qc::PowOp>(op)) {
    return false;
  }
  bool capturesQuantum = false;
  visitUsedValuesDefinedAbove(op->getRegions(), [&](OpOperand* use) {
    capturesQuantum |= isQCType(use->get().getType());
  });
  return capturesQuantum;
}

/// Check the function boundary before adding results for borrowed wires.
static LogicalResult checkFunction(func::FuncOp function) {
  if (llvm::any_of(function.getResultTypes(), isQubitMemrefType)) {
    return function.emitOpError("cannot return a qubit register");
  }
  for (auto type : function.getArgumentTypes()) {
    if (!isQubitMemrefType(type)) {
      continue;
    }
    auto memref = dyn_cast<MemRefType>(type);
    if (!function.isPrivate() || !memref || memref.getRank() != 1 ||
        memref.getDimSize(0) <= 0 || !memref.getLayout().isIdentity() ||
        memref.getMemorySpace()) {
      return function.emitOpError(
          "borrowed registers require private functions and fixed-size "
          "rank-one memrefs with identity layout and default memory space");
    }
  }

  // Unreachable blocks can produce fresh qubits but have no incoming wires.
  auto& body = function.getBody();
  if (body.empty() || body.hasOneBlock()) {
    return success();
  }
  if (llvm::any_of(function.getArgumentTypes(), isQCType)) {
    return function.emitOpError(
        "with quantum arguments must have one outer block");
  }
  for (auto& block : body) {
    auto result = block.walk([&](Operation* op) -> WalkResult {
      for (auto value : op->getOperands()) {
        if (isQCType(value.getType()) &&
            body.findAncestorBlockInRegion(*value.getParentBlock()) != &block) {
          return op->emitOpError(
              "cannot use a quantum reference from another function block");
        }
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      return failure();
    }
  }
  return success();
}

static LogicalResult checkRegisterUsers(Value ref, bool canRelease) {
  for (auto* user : ref.getUsers()) {
    if (!isa<qc::UnitaryOpInterface, qc::MeasureOp, qc::ResetOp, qc::DelayOp,
             func::CallOp, memref::StoreOp>(user) &&
        !(canRelease && isa<qc::DeallocOp>(user))) {
      return user->emitOpError(
          "cannot consume or return a register-backed qubit reference");
    }
  }
  return success();
}

/// Check source identities before coalescing static qubits. Only operations
/// that can observe aliasing or capture a qubit need to be revisited.
[[nodiscard]] static LogicalResult preflight(ModuleOp root,
                                             LoweringState& state) {
  SmallVector<qc::StaticOp> statics;
  SmallVector<Operation*> pending;
  SmallVector<memref::StoreOp> stores;
  bool dynamic = false;
  bool releases = false;
  auto result = root->walk<WalkOrder::PreOrder>([&](Operation* operation)
                                                    -> WalkResult {
    if (auto ref = dyn_cast<qc::StaticOp>(operation)) {
      if (!isa_and_nonnull<func::FuncOp>(
              ref->getParentWithTrait<OpTrait::IsIsolatedFromAbove>())) {
        return ref.emitOpError("requires an enclosing function");
      }
      statics.push_back(ref);
      return WalkResult::advance();
    }
    if (operation->getNumSuccessors() != 0) {
      return operation->emitOpError(
          "QC-to-QCO does not support unstructured control flow; use SCF "
          "operations");
    }
    if (auto address = dyn_cast<func::ConstantOp>(operation)) {
      auto type = cast<FunctionType>(address.getType());
      if (llvm::any_of(type.getInputs(), isQCType) ||
          llvm::any_of(type.getResults(), isQCType)) {
        return address.emitOpError(
            "cannot take the address of a function with a quantum signature");
      }
    }
    if (auto returnOp = dyn_cast<func::ReturnOp>(operation)) {
      for (Value value : returnOp.getOperands()) {
        if (!isa<qc::QubitType>(value.getType())) {
          continue;
        }
        if (auto argument = dyn_cast<BlockArgument>(value);
            argument && argument.getOwner()->isEntryBlock()) {
          return returnOp.emitOpError(
              "cannot return a borrowed qubit argument explicitly; QC-to-QCO "
              "returns borrowed qubits implicitly");
        }
      }
      return qc::verifyDistinctQubitOperands(returnOp, returnOp.getOperands());
    }

    if (isa<qc::AllocOp>(operation) ||
        (isa<memref::AllocOp, memref::AllocaOp>(operation) &&
         isQubitMemrefType(operation->getResult(0).getType()))) {
      auto function = operation->getParentOfType<func::FuncOp>();
      dynamic |= !isa<memref::AllocaOp>(operation);
      const bool atEntry =
          function && operation->getBlock() == &function.getBody().front();
      if (!atEntry &&
          (!function || isa<memref::AllocaOp>(operation) ||
           !supportedStructuredControlFlow(operation->getParentOp()) ||
           !qc::hasLocalRelease(operation))) {
        return operation->emitOpError(
            "only quantum allocations released in the same block of "
            "supported SCF control flow may appear outside a function's "
            "entry block");
      }
    }

    Value released;
    if (auto dealloc = dyn_cast<qc::DeallocOp>(operation)) {
      released = dealloc.getQubit();
      if (auto load = released.getDefiningOp<memref::LoadOp>()) {
        released = load.getMemref();
      }
    } else if (auto memrefDealloc = dyn_cast<memref::DeallocOp>(operation);
               memrefDealloc &&
               isQubitMemrefType(memrefDealloc.getMemref().getType())) {
      released = memrefDealloc.getMemref();
    }
    if (released) {
      releases = true;
      auto* region = released.getParentRegion();
      if (released.getDefiningOp<qc::StaticOp>()) {
        // Normalization hoists static references into their function.
        if (auto function = operation->getParentOfType<func::FuncOp>()) {
          region = &function.getBody();
        }
      }
      if (region != operation->getParentRegion()) {
        return operation->emitOpError(
            "cannot release a captured quantum reference");
      }
    }

    for (Region& region : operation->getRegions()) {
      for (Block& block : region) {
        for (auto argument : block.getArguments()) {
          if (!isQCType(argument.getType())) {
            continue;
          }
          const bool isFunctionArgument =
              isa<func::FuncOp>(operation) && block.isEntryBlock();
          if (isFunctionArgument && isQubitMemrefType(argument.getType())) {
            for (auto* user : argument.getUsers()) {
              if (!isa<memref::LoadOp, memref::StoreOp, func::CallOp>(user)) {
                return user->emitOpError(
                    "borrowed registers require loads, stores, "
                    "or helper calls");
              }
            }
            continue;
          }
          if (isa<qc::QubitType>(argument.getType()) &&
              (isFunctionArgument ||
               isa<qc::InvOp, qc::CtrlOp, qc::PowOp>(operation))) {
            continue;
          }

          return operation->emitOpError(
              "cannot convert arbitrary qubit or qubit-register block "
              "arguments; only QC modifier qubit arguments are supported");
        }
      }
    }

    for (auto value : operation->getResults()) {
      if (isQubitMemrefType(value.getType())) {
        if (!isa<memref::AllocOp, memref::AllocaOp>(operation)) {
          return operation->emitOpError(
              "requires a directly allocated qubit register");
        }
        if (cast<MemRefType>(value.getType()).getRank() != 1) {
          return operation->emitOpError(
              "requires one-dimensional qubit register storage");
        }
        if (const auto size = registerExtent(value); size && *size <= 0) {
          return operation->emitOpError("requires a positive register size");
        }
        continue;
      }
      if (!isa<qc::QubitType>(value.getType())) {
        continue;
      }
      if (isa<func::CallOp>(operation)) {
        auto* parent = operation->getParentOp();
        if (!isa<func::FuncOp>(parent) &&
            (!supportedStructuredControlFlow(parent) ||
             llvm::none_of(value.getUsers(), [](Operation* user) {
               return isa<qc::DeallocOp>(user);
             }))) {
          return operation->emitOpError(
              "qubit results outside a function block require a local release");
        }
      } else if (!isa<qc::AllocOp, memref::LoadOp>(operation)) {
        return operation->emitOpError(
            "produces an unsupported qubit reference");
      }
    }

    if (auto load = dyn_cast<memref::LoadOp>(operation);
        load && isa<qc::QubitType>(load.getType())) {
      if (load.getIndices().size() != 1) {
        return load.emitOpError(
            "requires one-dimensional qubit register storage");
      }
      if (!load.getResult().hasOneUse()) {
        state.accesses.try_emplace(load.getResult(),
                                   state.accessFor(load.getResult()));
      }
      if (failed(checkRegisterUsers(
              load.getResult(),
              load.getMemref().getDefiningOp<memref::AllocaOp>() != nullptr))) {
        return WalkResult::interrupt();
      }
    } else if (auto store = dyn_cast<memref::StoreOp>(operation);
               store && isa<qc::QubitType>(store.getValue().getType())) {
      stores.push_back(store);
    } else if (operation->getNumRegions() != 0 ||
               operation->getNumOperands() > 1 ||
               isa<memref::AllocaOp>(operation)) {
      pending.push_back(operation);
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) {
    return failure();
  }
  if (dynamic && !statics.empty()) {
    return statics.front().emitOpError(
        "cannot mix static and dynamic qubit allocation modes in QC program");
  }
  if (releases && failed(qc::verifyQuantumReleaseOrder(root))) {
    return failure();
  }
  normalizeStaticQubits(statics);
  DominanceInfo dominance(root);
  for (auto* op : pending) {
    if (hasUnsupportedQuantumCapture(op)) {
      return op->emitOpError(
          "cannot capture quantum values in an unsupported region-bearing "
          "operation; use scf.for, scf.while, scf.if, or scf.index_switch");
    }
    if (auto function = dyn_cast<func::FuncOp>(op)) {
      if (failed(checkFunction(function))) {
        return failure();
      }
    } else if (auto buffer = dyn_cast<memref::AllocaOp>(op);
               buffer && isQubitMemrefType(buffer.getType())) {
      if (failed(collectReferenceBuffer(buffer, state, dominance))) {
        return failure();
      }
    } else if (failed(checkDistinctOperands(op, state))) {
      return failure();
    }
  }
  for (auto store : stores) {
    if (!state.slices.contains(store.getMemref()) &&
        failed(checkRegisterStore(store, state))) {
      return failure();
    }
  }
  // An owned qubit remains scalar until its reference buffer is assembled.
  for (auto& elements : llvm::make_second_range(state.referenceBuffers)) {
    for (auto ref : elements) {
      if (failed(checkRegisterUsers(ref, isOwnedBufferElement(ref)))) {
        return failure();
      }
      if (!ref.getDefiningOp<qc::StaticOp>()) {
        state.accesses.erase(ref);
      }
    }
  }
  // Validated stores do not capture whole registers.
  for (auto store : stores) {
    store.erase();
  }
  return success();
}

[[nodiscard]] static Type convertQCType(Type type) {
  if (isa<qc::QubitType>(type)) {
    return qco::QubitType::get(type.getContext());
  }
  if (auto memref = dyn_cast<MemRefType>(type);
      memref && isa<qc::QubitType>(memref.getElementType())) {
    return RankedTensorType::get(memref.getShape(),
                                 qco::QubitType::get(type.getContext()));
  }
  return type;
}

namespace {

/// Each block has its own current wires. Nested regions receive only the
/// values carried by their parent operation.
struct Scope {
  LoweringState& state;
  IRRewriter& rewriter;
  llvm::SmallMapVector<Value, Value, 4> qubits;
  struct Slot {
    Value index;
    Value qubit;
  };
  struct Register {
    Value tensor;
    llvm::SmallMapVector<int64_t, Slot, 2> slots;
  };
  DenseMap<Value, Register> registers;
  SmallVector<Value> toRelease;
  SmallVector<Value> borrowed;

  explicit Scope(LoweringState& lowering)
      : state(lowering), rewriter(lowering.rewriter) {}

  Value flush(Location loc, Value storage) {
    auto& reg = registers[storage];
    assert(reg.tensor && "missing register tensor");
    for (auto slot : llvm::make_second_range(reg.slots)) {
      reg.tensor = qtensor::InsertOp::create(rewriter, loc, slot.qubit,
                                             reg.tensor, slot.index);
    }
    reg.slots.clear();
    return reg.tensor;
  }

  Value extract(Location loc, Register& reg, Value index) {
    auto op = qtensor::ExtractOp::create(rewriter, loc, reg.tensor, index);
    reg.tensor = op.getOutTensor();
    return op.getResult();
  }

  Slot& open(Location loc, Value storage, int64_t pos, Value index) {
    auto& reg = registers[storage];
    auto& slot = reg.slots[pos];
    if (!slot.qubit) {
      if (!index) {
        index = arith::ConstantIndexOp::create(rewriter, loc, pos);
      }
      slot = {index, extract(loc, reg, index)};
    }
    return slot;
  }

  /// Keep the destination of each wire until we have the operation's results.
  /// Scalar and tensor bindings are stable during an operation. Slot storage
  /// can move when another operand opens a slot in the same register.
  struct Operands {
    SmallVector<Value> values;
    struct Wire {
      unsigned operand;
      Value* current = nullptr;
      RegisterAccess access = {};
    };
    SmallVector<Wire, 4> wires;
  };

  Operands prepare(Operation* op) {
    Operands args;
    auto loc = op->getLoc();
    args.values.reserve(op->getNumOperands());
    for (auto operand : op->getOperands()) {
      auto i = static_cast<unsigned>(args.values.size());
      args.values.push_back(operand);
      if (auto* ref = qubits.find(operand);
          ref != qubits.end() && ref->second) {
        args.values.back() = ref->second;
        args.wires.push_back({.operand = i, .current = &ref->second});
      } else if (auto access = state.accessFor(operand); access.reg) {
        args.wires.push_back({.operand = i, .access = access});
        // Dynamic indices can alias any open slot. Flush before extracting
        // any operand of this operation.
        if (!access.position) {
          std::ignore = flush(loc, access.reg);
        }
      } else if (isQubitMemrefType(operand.getType())) {
        args.values.back() = flush(loc, operand);
        args.wires.push_back(
            {.operand = i, .current = &registers[operand].tensor});
      }
    }
    for (const auto& wire : args.wires) {
      auto [reg, index, position] = wire.access;
      if (reg) {
        args.values[wire.operand] = position
                                        ? open(loc, reg, *position, index).qubit
                                        : extract(loc, registers[reg], index);
      }
    }
    return args;
  }

  /// Restore dynamically extracted slots in reverse order.
  void commit(Location loc, const Operands& args, ResultRange results) {
    for (auto [wire, result] :
         llvm::reverse(llvm::zip_equal(args.wires, results))) {
      if (wire.current != nullptr) {
        *wire.current = result;
        continue;
      }
      auto access = wire.access;
      auto& reg = registers[access.reg];
      if (access.position) {
        reg.slots[*access.position].qubit = result;
      } else {
        reg.tensor = qtensor::InsertOp::create(rewriter, loc, result,
                                               reg.tensor, access.index);
      }
    }
  }

  void bind(const StructuredValues& captures, ValueRange values) {
    size_t i = 0;
    for (auto reg : captures.registers) {
      registers[reg].tensor = values[i++];
    }
    for (auto slot : captures.slots) {
      registers[slot.reg].slots[slot.position] = {slot.index, values[i++]};
    }
    for (auto ref : captures.qubits) {
      qubits[ref] = values[i++];
    }
    assert(i == values.size());
  }

  SmallVector<Value> resolve(Location loc, StructuredValues& captures) {
    SmallVector<Value> values;
    for (auto reg : captures.registers) {
      values.push_back(flush(loc, reg));
    }
    for (auto& slot : captures.slots) {
      auto& entry = open(loc, slot.reg, slot.position, slot.index);
      slot.index = entry.index;
      values.push_back(entry.qubit);
    }
    for (auto ref : captures.qubits) {
      values.push_back(qubits.lookup(ref));
    }
    return values;
  }

  /// Compute captures bottom up. A parent sees one use per wire carried by
  /// its child, even if the body loads the same slot thousands of times.
  StructuredValues collectCaptures(Operation* op) {
    struct RegisterUses {
      llvm::SmallMapVector<int64_t, Value, 2> slots;
      size_t armUses = 0;
      bool whole = false;
    };
    llvm::SmallMapVector<Value, RegisterUses, 1> uses;
    llvm::SmallSetVector<Value, 4> refs;
    llvm::SmallDenseSet<std::pair<Value, int64_t>, 4> slotsInArm;
    const auto arms = op->getNumRegions();
    for (auto& region : op->getRegions()) {
      slotsInArm.clear();
      auto addSlot = [&](Value reg, std::optional<int64_t> position,
                         Value index) {
        if (reg.getParentRegion() == &region) {
          return;
        }
        auto& entry = uses[reg];
        if (!position) {
          entry.whole = true;
          return;
        }
        if (arms > 2 && slotsInArm.insert({reg, *position}).second) {
          ++entry.armUses;
        }
        if (index && index.getParentRegion() == &region) {
          index = {};
        }
        entry.slots.try_emplace(*position, index);
      };
      auto add = [&](Value value) {
        if (auto access = state.accessFor(value); access.reg) {
          addSlot(access.reg, access.position, access.index);
        } else if (isQubitMemrefType(value.getType())) {
          if (auto it = state.slices.find(value); it != state.slices.end()) {
            for (auto slice : it->second) {
              addSlot(slice.first.getMemref(), std::nullopt, {});
            }
          } else {
            addSlot(value, std::nullopt, {});
          }
        } else if (isa<qc::QubitType>(value.getType()) &&
                   value.getParentRegion() != &region) {
          refs.insert(value);
        }
      };
      for (auto& block : region) {
        for (auto& nested : block) {
          if (supportedStructuredControlFlow(&nested)) {
            auto child = collectCaptures(&nested);
            for (auto reg : child.registers) {
              addSlot(reg, std::nullopt, {});
            }
            for (auto slot : child.slots) {
              addSlot(slot.reg, slot.position, slot.index);
            }
            for (auto ref : child.qubits) {
              add(ref);
            }
            state.captures.try_emplace(&nested, std::move(child));
          } else if (auto load = dyn_cast<memref::LoadOp>(nested);
                     load && isa<qc::QubitType>(load.getType())) {
            if (!load.getResult().use_empty()) {
              add(load.getResult());
            }
          } else {
            for (auto value : nested.getOperands()) {
              add(value);
            }
          }
        }
      }
    }
    StructuredValues captures;
    llvm::append_range(captures.qubits, refs);
    for (auto& [reg, entry] : uses) {
      // A load may leave its guard only if its slot is known to be in bounds.
      const auto extent = registerExtent(reg).value_or(0);
      // Every arm carries every slot. Limit the cost for sparse switches
      // to two extra arguments per avoided extract/insert pair.
      if (entry.whole ||
          (arms > 2 && entry.slots.size() - 1 > 2 * entry.armUses / arms) ||
          llvm::any_of(entry.slots, [extent](const auto& item) {
            return item.first < 0 || item.first >= extent;
          })) {
        captures.registers.push_back(reg);
        continue;
      }
      for (auto [position, index] : entry.slots) {
        captures.slots.push_back(
            {.reg = reg, .position = position, .index = index});
      }
    }
    return captures;
  }

  LogicalResult lowerBlock(Block& block, StructuredValues* captures = nullptr) {
    for (auto& op : llvm::make_early_inc_range(block)) {
      rewriter.setInsertionPoint(&op);
      if (failed(lower(&op, captures))) {
        return failure();
      }
    }
    return success();
  }

  LogicalResult lowerRegions(Operation* op) {
    for (auto& region : op->getRegions()) {
      for (auto& block : region) {
        if (failed(Scope(state).lowerBlock(block))) {
          return failure();
        }
      }
    }
    return success();
  }

  /// Append quantum values after the original results and block arguments.
  LogicalResult lowerStructured(Operation* op) {
    auto it = state.captures.find(op);
    auto captures = it == state.captures.end() ? collectCaptures(op)
                                               : std::move(it->second);
    state.captures.erase(op);
    if (captures.registers.empty() && captures.slots.empty() &&
        captures.qubits.empty()) {
      return lowerRegions(op);
    }
    auto loc = op->getLoc();
    auto inputs = resolve(loc, captures);
    auto types = ValueRange(inputs).getTypes();
    auto n = op->getNumResults();
    Operation* out;
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      out = qco::IfOp::create(rewriter, loc, op->getResultTypes(), types,
                              branch.getCondition(), inputs);
    } else if (auto sw = dyn_cast<scf::IndexSwitchOp>(op)) {
      out = qco::IndexSwitchOp::create(rewriter, loc, op->getResultTypes(),
                                       types, sw.getArg(), sw.getCases(),
                                       inputs, sw.getNumCases());
    } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
      SmallVector<Value> init(loop.getInitArgs());
      llvm::append_range(init, inputs);
      out = scf::ForOp::create(rewriter, loc, loop.getLowerBound(),
                               loop.getUpperBound(), loop.getStep(), init,
                               nullptr, loop.getUnsignedCmp());
      out->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    } else {
      auto wh = cast<scf::WhileOp>(op);
      SmallVector<Value> init(wh.getInits());
      llvm::append_range(init, inputs);
      SmallVector<Type> results(wh.getResultTypes());
      llvm::append_range(results, types);
      out = scf::WhileOp::create(rewriter, loc, results, init);
    }
    bind(captures, out->getResults().drop_front(n));
    SmallVector locs(inputs.size(), loc);
    for (auto [source, dest] :
         llvm::zip_equal(op->getRegions(), out->getRegions())) {
      if (source.empty()) {
        auto* block = rewriter.createBlock(&dest, {}, types, locs);
        qco::YieldOp::create(rewriter, loc, block->getArguments());
        continue;
      }
      dest.takeBody(source);
      auto& block = dest.front();
      block.addArguments(types, locs);
      Scope child(state);
      child.bind(captures, block.getArguments().take_back(inputs.size()));
      if (failed(child.lowerBlock(block, &captures))) {
        return failure();
      }
    }
    rewriter.replaceOp(op, out->getResults().take_front(n));
    return success();
  }

  LogicalResult lowerFunction(func::FuncOp op) {
    const bool borrows = llvm::any_of(op.getArgumentTypes(), isQCType);
    if (!borrows && llvm::none_of(op.getResultTypes(), isQCType)) {
      return lowerRegions(op);
    }
    auto inputs = llvm::map_to_vector(op.getArgumentTypes(), convertQCType);
    auto results = llvm::map_to_vector(op.getResultTypes(), convertQCType);
    for (auto [i, type] : llvm::enumerate(op.getArgumentTypes())) {
      if (isQCType(type)) {
        results.push_back(inputs[i]);
      }
    }
    op.setType(rewriter.getFunctionType(inputs, results));
    if (op.isExternal() || !borrows) {
      return lowerRegions(op);
    }
    auto& block = op.getBody().front();
    Scope body(state);
    state.sourceArgumentBlocks.emplace_back(&block, block.getNumArguments());
    // Leave QC identities available to their users until the body is lowered.
    for (auto [i, type] : llvm::enumerate(inputs)) {
      auto arg = block.getArgument(i);
      auto value = block.addArgument(type, arg.getLoc());
      if (arg.getType() == type) {
        arg.replaceAllUsesWith(value);
        continue;
      }
      body.borrowed.push_back(arg);
      if (isa<qc::QubitType>(arg.getType())) {
        body.qubits[arg] = value;
      } else {
        body.registers[arg].tensor = value;
      }
    }
    return body.lowerBlock(block);
  }

  LogicalResult lowerReturn(func::ReturnOp op) {
    SmallVector<Value> results(op.getOperands());
    for (auto& value : results) {
      if (isa<qc::QubitType>(value.getType())) {
        value = std::exchange(qubits[value], Value{});
      }
    }
    for (auto arg : borrowed) {
      if (isQubitMemrefType(arg.getType())) {
        results.push_back(flush(op.getLoc(), arg));
      } else {
        auto value = std::exchange(qubits[arg], Value{});
        if (!value) {
          return op.emitOpError(
              "cannot convert a function that consumes a qubit argument");
        }
        results.push_back(value);
      }
    }
    for (auto value : llvm::make_second_range(qubits)) {
      if (value) {
        qco::SinkOp::create(rewriter, op.getLoc(), value);
      }
    }
    for (auto reg : toRelease) {
      qtensor::DeallocOp::create(rewriter, op.getLoc(),
                                 flush(op.getLoc(), reg));
    }
    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, results);
    return success();
  }

  LogicalResult lowerCall(func::CallOp op) {
    struct Borrow {
      Value view;
      RegisterAccess slice;
      int64_t width;
      Value part{};
      Value suffix{};
      Type sourceType{};
    };
    SmallVector<Borrow, 2> borrows;
    llvm::SmallDenseSet<Value, 2> sources;
    auto loc = op.getLoc();
    for (auto operand : op.getOperands()) {
      if (auto it = state.slices.find(operand); it != state.slices.end()) {
        for (auto [load, width] : it->second) {
          auto source = load.getMemref();
          sources.insert(source);
          borrows.push_back({
              .view = operand,
              .slice = {source, load.getIndices().front()},
              .width = width,
          });
        }
      }
    }
    if (!sources.empty()) {
      for (auto operand : op.getOperands()) {
        auto access = state.accessFor(operand);
        if (sources.contains(access.reg)) {
          borrows.push_back({.view = operand, .slice = access, .width = 1});
        }
      }
    }
    // Peel disjoint intervals from the right so earlier offsets stay valid.
    auto order = llvm::map_to_vector(borrows, [](Borrow& b) { return &b; });
    llvm::sort(order, [](const Borrow* a, const Borrow* b) {
      return a->slice.position > b->slice.position;
    });
    DenseMap<Value, std::optional<int64_t>> limits;
    for (auto* borrow : order) {
      auto& [view, slice, width, part, suffix, sourceType] = *borrow;
      if (slice.position && *slice.position < 0) {
        return op.emitOpError("borrowed operand is out of bounds");
      }
      auto [it, first] = limits.try_emplace(slice.reg, slice.position);
      if (!first && (!it->second || !slice.position ||
                     *it->second - *slice.position < width)) {
        return op.emitOpError("requires disjoint borrowed slices");
      }
      it->second = slice.position;
      auto& reg = registers[slice.reg];
      if (!reg.tensor) {
        return op.emitOpError(
            "borrowed register requires live storage in the same scope");
      }
      auto source = flush(loc, slice.reg);
      sourceType = source.getType();
      auto start = qtensor::SplitOp::create(rewriter, loc, source, slice.index);
      auto size = arith::ConstantIndexOp::create(rewriter, loc, width);
      auto end =
          qtensor::SplitOp::create(rewriter, loc, start.getRight(), size);
      reg.tensor = start.getLeft();
      suffix = end.getRight();
      part = end.getLeft();
    }
    // Assemble in argument order, undoing both steps after the call.
    Value zero;
    for (auto& borrow : borrows) {
      if (isa<qc::QubitType>(borrow.view.getType())) {
        if (!zero) {
          zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
        }
        auto slot =
            qtensor::ExtractOp::create(rewriter, loc, borrow.part, zero);
        qubits[borrow.view] = slot.getResult();
        borrow.part = slot.getOutTensor();
        continue;
      }
      auto& tensor = registers[borrow.view].tensor;
      tensor = tensor
                   ? qtensor::JoinOp::create(rewriter, loc, tensor, borrow.part)
                         .getResult()
                   : borrow.part;
    }
    auto args = prepare(op);
    auto types = llvm::map_to_vector(op.getResultTypes(), convertQCType);
    for (const auto& wire : args.wires) {
      types.push_back(args.values[wire.operand].getType());
    }
    auto call = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(),
                                     types, args.values);
    call->setAttrs(op->getAttrs());
    if (auto attrs = op.getResAttrsAttr()) {
      SmallVector<Attribute> results(attrs.getValue());
      results.append(args.wires.size(), state.emptyAttributes);
      call.setResAttrsAttr(rewriter.getArrayAttr(results));
    }
    commit(op.getLoc(), args, call.getResults().drop_front(op.getNumResults()));
    for (auto& borrow : borrows) {
      if (isa<qc::QubitType>(borrow.view.getType())) {
        borrow.part = qtensor::InsertOp::create(
            rewriter, loc, qubits.lookup(borrow.view), borrow.part, zero);
        qubits.erase(borrow.view);
        continue;
      }
      auto& tensor = registers[borrow.view].tensor;
      if (tensor.getType() == borrow.part.getType()) {
        borrow.part = tensor;
        registers.erase(borrow.view);
      } else {
        auto width =
            arith::ConstantIndexOp::create(rewriter, loc, borrow.width);
        auto split = qtensor::SplitOp::create(rewriter, loc, tensor, width);
        borrow.part = split.getLeft();
        tensor = split.getRight();
      }
    }
    for (auto* borrow : llvm::reverse(order)) {
      auto end =
          qtensor::JoinOp::create(rewriter, loc, borrow->part, borrow->suffix);
      auto& prefix = registers[borrow->slice.reg].tensor;
      prefix = qtensor::JoinOp::create(rewriter, loc, borrow->sourceType,
                                       prefix, end);
    }
    for (auto [i, source] : llvm::enumerate(op.getResults())) {
      if (isa<qc::QubitType>(source.getType())) {
        qubits[source] = call.getResult(i);
      } else {
        source.replaceAllUsesWith(call.getResult(i));
      }
    }
    if (llvm::any_of(op.getResultTypes(), isQCType)) {
      state.sources.push_back(op);
    } else {
      op.erase();
    }
    return success();
  }

  LogicalResult lowerStorage(Operation* op) {
    auto loc = op->getLoc();
    if (auto dealloc = dyn_cast<memref::DeallocOp>(op)) {
      auto reg = dealloc.getMemref();
      rewriter.replaceOpWithNewOp<qtensor::DeallocOp>(op, flush(loc, reg));
      registers.erase(reg);
      return success();
    }
    state.sources.push_back(op);
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      if (auto it = state.accesses.find(load.getResult());
          it != state.accesses.end()) {
        it->second.index = load.getIndices().front();
      }
      return success();
    }
    if (!isa<memref::AllocOp, memref::AllocaOp>(op)) {
      return op->emitError("cannot lower operation to QCO");
    }
    auto storage = op->getResult(0);
    if (auto alloc = dyn_cast<memref::AllocOp>(op)) {
      auto extent = alloc.getType().getDimSize(0);
      Value size = ShapedType::isDynamic(extent)
                       ? alloc.getDynamicSizes()[0]
                       : arith::ConstantIndexOp::create(rewriter, loc, extent)
                             .getResult();
      auto tensor = qtensor::AllocOp::create(rewriter, loc, size);
      tensor->setDiscardableAttrs(op->getDiscardableAttrDictionary());
      registers[storage].tensor = tensor;
      if (isa<func::FuncOp>(op->getParentOp()) && !qc::hasLocalRelease(op)) {
        toRelease.push_back(storage);
      }
      return success();
    }
    if (state.slices.contains(storage)) {
      return success();
    }
    SmallVector<Value> elements;
    for (auto [i, ref] : llvm::enumerate(state.referenceBuffers[storage])) {
      if (auto site = ref.getDefiningOp<qc::StaticOp>()) {
        elements.push_back(
            qco::StaticOp::create(rewriter, loc, site.getIndex()));
      } else {
        elements.push_back(std::exchange(qubits[ref], Value{}));
      }
      auto offset = arith::ConstantIndexOp::create(rewriter, loc,
                                                   static_cast<int64_t>(i));
      state.accesses.insert_or_assign(
          ref, RegisterAccess{.reg = storage, .index = offset});
    }
    auto tensor = qtensor::FromElementsOp::create(rewriter, loc, elements);
    tensor->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    registers[storage].tensor = tensor;
    toRelease.push_back(storage);
    return success();
  }

  LogicalResult lowerQC(Operation* op) {
    auto loc = op->getLoc();
    if (auto alloc = dyn_cast<qc::AllocOp>(op)) {
      qubits[alloc.getResult()] = qco::AllocOp::create(rewriter, loc);
      state.sources.push_back(op);
      return success();
    }
    if (auto ref = dyn_cast<qc::StaticOp>(op)) {
      if (!state.accesses.contains(ref.getQubit())) {
        qubits[ref.getQubit()] =
            qco::StaticOp::create(rewriter, loc, ref.getIndex());
      }
      state.sources.push_back(op);
      return success();
    }
    if (auto release = dyn_cast<qc::DeallocOp>(op)) {
      if (!state.accessFor(release.getQubit()).reg) {
        auto current = std::exchange(qubits[release.getQubit()], Value{});
        if (!current) {
          return release.emitOpError(
              "requires a live qubit in the current block");
        }
        qco::SinkOp::create(rewriter, loc, current);
      }
      op->erase();
      return success();
    }
    if (isa<qc::YieldOp>(op)) {
      if (!isa<qco::CtrlOp, qco::InvOp, qco::PowOp>(op->getParentOp())) {
        return op->emitOpError("expected a converted QC modifier");
      }
      auto targets =
          llvm::map_to_vector(op->getBlock()->getArguments(),
                              [&](Value ref) { return qubits.lookup(ref); });
      rewriter.replaceOpWithNewOp<qco::YieldOp>(op, targets);
      return success();
    }
    // The first results continue the operand wires. A measurement also
    // produces a classical result.
    auto args = prepare(op);
    ValueRange values(args.values);
    Operation* out;
    if (auto it = state.gates.find(op->getName()); it != state.gates.end()) {
      // Standard gates put qubits before any classical parameters.
      out = rewriter.insert(Operation::create(
          loc, it->second, values.take_front(args.wires.size()).getTypes(),
          values, state.emptyAttributes, {}, {}, 0));
    } else if (isa<qc::MeasureOp>(op)) {
      auto measure = qco::MeasureOp::create(rewriter, loc, values.front());
      op->getResult(0).replaceAllUsesWith(measure.getResult());
      out = measure;
    } else if (auto delay = dyn_cast<qc::DelayOp>(op)) {
      out = qco::DelayOp::create(rewriter, loc, values.front(),
                                 delay.getDuration(), delay.getUnitAttr());
    } else if (auto unitary = dyn_cast<qc::UnitaryOp>(op)) {
      out = qco::UnitaryOp::create(rewriter, loc, values, unitary.getMatrix());
    } else if (auto barrier = dyn_cast<qc::BarrierOp>(op)) {
      out =
          qco::BarrierOp::create(rewriter, loc, values, barrier.getLabelAttr());
    } else if (auto call = dyn_cast<qc::CallOp>(op)) {
      auto result =
          qco::CallOp::create(rewriter, loc, call.getCalleeAttr(), values);
      result->setAttrs(op->getAttrs());
      result.removeResAttrsAttr();
      out = result;
    } else if (auto ctrl = dyn_cast<qc::CtrlOp>(op)) {
      auto count = ctrl.getControls().size();
      out = qco::CtrlOp::create(rewriter, loc, values.take_front(count),
                                values.drop_front(count));
    } else if (isa<qc::InvOp>(op)) {
      out = qco::InvOp::create(rewriter, loc, values);
    } else if (auto pow = dyn_cast<qc::PowOp>(op)) {
      out = qco::PowOp::create(rewriter, loc, values.drop_front(),
                               pow.getExponent());
    } else {
      return op->emitError("cannot lower operation to QCO");
    }
    commit(loc, args, out->getResults().take_front(args.wires.size()));
    if (op->getNumRegions() != 0) {
      auto& body = out->getRegion(0);
      body.takeBody(op->getRegion(0));
      Scope child(state);
      for (auto arg : body.front().getArguments()) {
        arg.setType(state.qubitType);
        child.qubits[arg] = arg;
      }
      if (failed(child.lowerBlock(body.front()))) {
        return failure();
      }
    }
    op->erase();
    return success();
  }

  LogicalResult lower(Operation* op, StructuredValues* captures) {
    if (isa_and_nonnull<qc::QCDialect>(op->getDialect())) {
      return lowerQC(op);
    }
    if (auto function = dyn_cast<func::FuncOp>(op)) {
      return lowerFunction(function);
    }
    if (auto ret = dyn_cast<func::ReturnOp>(op)) {
      if (!borrowed.empty() || !qubits.empty() || !toRelease.empty() ||
          llvm::any_of(op->getOperandTypes(), isQCType)) {
        return lowerReturn(ret);
      }
      return success();
    }
    if (auto call = dyn_cast<func::CallOp>(op);
        call && (llvm::any_of(op->getOperandTypes(), isQCType) ||
                 llvm::any_of(op->getResultTypes(), isQCType))) {
      return lowerCall(call);
    }
    if (isa_and_nonnull<memref::MemRefDialect>(op->getDialect()) &&
        (llvm::any_of(op->getOperandTypes(), isQubitMemrefType) ||
         llvm::any_of(op->getResultTypes(), isQubitMemrefType))) {
      return lowerStorage(op);
    }
    if (supportedStructuredControlFlow(op)) {
      return lowerStructured(op);
    }
    if (captures != nullptr && isa<scf::YieldOp, scf::ConditionOp>(op)) {
      auto loc = op->getLoc();
      SmallVector<Value> targets(op->getOperands());
      llvm::append_range(targets, resolve(loc, *captures));
      if (isa<qco::IfOp, qco::IndexSwitchOp>(op->getParentOp())) {
        rewriter.replaceOpWithNewOp<qco::YieldOp>(op, targets);
      } else {
        op->setOperands(targets);
      }
      return success();
    }
    return lowerRegions(op);
  }
};
} // namespace

/// Validate reference semantics, then construct linear values in source order.
static LogicalResult lowerToQCO(ModuleOp moduleOp) {
  LoweringState state(moduleOp.getContext());
  if (failed(preflight(moduleOp, state)) ||
      failed(Scope(state).lowerRegions(moduleOp))) {
    return failure();
  }
  for (auto* op : llvm::reverse(state.sources)) {
    if (!op->use_empty()) {
      return op->emitError("unconverted QC reference uses");
    }
    op->erase();
  }
  for (auto [block, count] : state.sourceArgumentBlocks) {
    if (llvm::any_of(
            block->getArguments().take_front(count),
            [](BlockArgument argument) { return !argument.use_empty(); })) {
      return moduleOp.emitError("unconverted QC argument uses");
    }
    block->eraseArguments(0, count);
  }
  return success();
}

namespace {

struct QCToQCO final : impl::QCToQCOBase<QCToQCO> {
  using QCToQCOBase::QCToQCOBase;

protected:
  void runOnOperation() override {
    if (failed(lowerToQCO(getOperation()))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir
