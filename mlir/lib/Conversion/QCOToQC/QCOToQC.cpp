/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCOToQC/QCOToQC.h"

#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/FunctionUtils.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <queue>
#include <tuple>
#include <utility>

namespace mlir {

#define GEN_PASS_DEF_QCOTOQC
#include "mqt/Conversion/QCOToQC/QCOToQC.h.inc"

namespace {

/// Lifetime of qubits owned by the module.
enum class AllocationMode : uint8_t {
  Unset,   ///< No allocation mode has been established yet.
  Static,  ///< The module uses static qubit allocation.
  Dynamic, ///< The module uses dynamic qubit allocation.
  Program, ///< Gate-set synthesis keeps individually owned program qubits.
};

} // namespace

/// Prove slot identity before lowering tensors to references.
[[nodiscard]] static LogicalResult
verifyTensorSlot(qtensor::InsertOp insert,
                 const DenseMap<Value, Value>& origins) {
  const auto origin = [&](Value value) {
    return origins.lookup_or(value, value);
  };
  auto extract = origin(insert.getScalar()).getDefiningOp<qtensor::ExtractOp>();
  if (!extract || origin(extract.getTensor()) != origin(insert.getDest())) {
    return insert.emitOpError(
        "must restore the extracted qubit to its original register slot");
  }
  auto source = extract.getIndex();
  auto dest = insert.getIndex();
  if (!mqt::sameIndexComputation(source, dest) &&
      !ValueBoundsConstraintSet::compare(source, ValueBoundsConstraintSet::EQ,
                                         dest)) {
    return insert.emitOpError(
        "cannot prove restoration to the original register slot; reuse the "
        "extraction index or an equivalent affine expression");
  }
  return success();
}

static LogicalResult checkBorrowedAttributes(Operation* op, ArrayAttr attrs,
                                             size_t count) {
  if (attrs &&
      llvm::any_of(attrs.getValue().take_back(count), [](Attribute attr) {
        return !cast<DictionaryAttr>(attr).empty();
      })) {
    return op->emitOpError(
        "cannot preserve attributes on pass-through qubit results in QC");
  }
  return success();
}

[[nodiscard]] static LogicalResult
checkFunction(func::FuncOp function, qco::TensorLifetimeAnalysis& lifetimes) {
  for (auto& block : function.getBody()) {
    if (!block.isEntryBlock() &&
        llvm::any_of(block.getArgumentTypes(), qco::isQubitOrTensor)) {
      return function.emitOpError(
          "unsupported quantum block arguments outside the entry block");
    }
  }
  const auto qubitArguments =
      qco::getQuantumArgumentIndices(function.getArgumentTypes());
  for (auto argument : qubitArguments) {
    const auto type = function.getArgumentTypes()[argument];
    if (auto tensor = dyn_cast<RankedTensorType>(type)) {
      if (!function.isPrivate() || tensor.getRank() != 1 ||
          tensor.getEncoding()) {
        return function.emitOpError(
            "borrowed registers require private functions and "
            "rank-one tensors without encoding");
      }
      if (!function.isDeclaration() &&
          !lifetimes.isComplete(function.getArgument(argument))) {
        return function.emitOpError(
            "borrowed registers must restore all extracted slots");
      }
    }
  }
  if (llvm::any_of(function.getResultTypes().drop_back(qubitArguments.size()),
                   [](Type type) { return qco::isQubitTensor(type); })) {
    return function.emitOpError(
        "cannot transfer ownership of quantum registers");
  }

  return checkBorrowedAttributes(function, function.getResAttrsAttr(),
                                 qubitArguments.size());
}

/// Operations outside the conversion must remain well typed after forwarding.
static LogicalResult checkUnconvertedOp(Operation* op) {
  if (auto address = dyn_cast<func::ConstantOp>(op)) {
    auto type = cast<FunctionType>(address.getType());
    if (llvm::any_of(type.getInputs(), qco::isQubitOrTensor) ||
        llvm::any_of(type.getResults(), qco::isQubitOrTensor)) {
      return op->emitOpError(
          "cannot take the address of a function with a quantum signature");
    }
  }
  if (llvm::any_of(op->getOperandTypes(), qco::isQubitOrTensor) ||
      llvm::any_of(op->getResultTypes(), qco::isQubitOrTensor)) {
    return op->emitOpError("unsupported operation on linear quantum values");
  }
  for (auto& region : op->getRegions()) {
    for (auto& block : region) {
      if (llvm::any_of(block.getArgumentTypes(), qco::isQubitOrTensor)) {
        return op->emitOpError("unsupported quantum block arguments");
      }
    }
  }
  return success();
}

/// Check ownership and positional wire correspondence before changing any
/// types.
static LogicalResult
verifyConversionInput(ModuleOp moduleOp, AllocationMode& mode, bool& hasJoin) {
  DenseMap<Value, Value> origins;
  if (failed(qco::verifyLinearity(moduleOp, origins))) {
    return failure();
  }

  qco::TensorLifetimeAnalysis lifetimes;
  SmallVector<Value> registers;
  DenseMap<Value, SmallVector<std::pair<qco::SinkOp, Value>>> discarded;
  const auto origin = [&](Value v) { return origins.lookup_or(v, v); };
  auto result = moduleOp.walk([&](Operation* op) -> WalkResult {
    if (isa<qco::StaticOp, qco::AllocOp, qtensor::AllocOp>(op)) {
      const auto requested = isa<qco::StaticOp>(op) ? AllocationMode::Static
                                                    : AllocationMode::Dynamic;
      if (mode != AllocationMode::Unset && mode != requested) {
        return op->emitOpError(
            "cannot mix static and dynamic qubit allocation modes "
            "in QCO program");
      }
      mode = requested;
    }
    if (auto sink = dyn_cast<qco::SinkOp>(op)) {
      if (auto extract =
              origin(op->getOperand(0)).getDefiningOp<qtensor::ExtractOp>()) {
        discarded[origin(extract.getTensor())].emplace_back(sink,
                                                            extract.getIndex());
      }
      return WalkResult::advance();
    }
    if (isa_and_nonnull<qco::QCODialect>(op->getDialect())) {
      if (auto call = dyn_cast<qco::CallOp>(op)) {
        if (auto attrs = call.getResAttrsAttr();
            attrs && llvm::any_of(attrs, [](Attribute attr) {
              return !cast<DictionaryAttr>(attr).empty();
            })) {
          return call.emitOpError(
              "cannot preserve unitary call result attributes in QC");
        }
      }
      return WalkResult::advance();
    }
    if (auto function = dyn_cast<func::FuncOp>(op)) {
      return checkFunction(function, lifetimes);
    }
    if (isa<qtensor::SplitOp, qtensor::JoinOp>(op)) {
      hasJoin |= isa<qtensor::JoinOp>(op);
      return WalkResult::advance();
    }
    if (auto call = dyn_cast<func::CallOp>(op)) {
      return checkBorrowedAttributes(
          call, call.getResAttrsAttr(),
          llvm::count_if(call.getOperandTypes(), qco::isQubitOrTensor));
    }
    if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
      return verifyTensorSlot(insert, origins);
    }
    if (isa<qtensor::FromElementsOp, qtensor::AllocOp>(op)) {
      registers.push_back(op->getResult(0));
    } else if (auto release = dyn_cast<qtensor::DeallocOp>(op)) {
      // QC releases an owned register as a unit. Restore discarded wires
      // only if they ended in this block before their register.
      auto tensor = release.getTensor();
      auto it = discarded.find(origin(tensor));
      if (it != discarded.end() && mode != AllocationMode::Static) {
        OpBuilder builder(op);
        for (auto [sink, index] : it->second) {
          if (sink->getBlock() == op->getBlock()) {
            tensor = qtensor::InsertOp::create(
                builder, sink.getLoc(), sink->getOperand(0), tensor, index);
            sink.erase();
          }
        }
        release.getTensorMutable().set(tensor);
        discarded.erase(it);
      }
    } else if (!isa<qtensor::ExtractOp, func::ReturnOp, scf::ForOp,
                    scf::WhileOp, scf::ConditionOp, scf::YieldOp>(op)) {
      return checkUnconvertedOp(op);
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) {
    return failure();
  }
  if (mode == AllocationMode::Static) {
    return success();
  }
  if (mqt::preservesProgramQubits(moduleOp)) {
    mode = AllocationMode::Program;
  }
  for (auto reg : registers) {
    if (!lifetimes.isComplete(reg)) {
      return reg.getDefiningOp()->emitOpError(
          "QCO-to-QC requires all dynamic tensor slots to be restored before "
          "region exit or deallocation");
    }
  }
  return success();
}

static Type referenceType(Type type) {
  if (!qco::isQubitOrTensor(type)) {
    return type;
  }
  auto qubit = qc::QubitType::get(type.getContext());
  if (auto tensor = dyn_cast<RankedTensorType>(type)) {
    return MemRefType::get(tensor.getShape(), qubit);
  }
  return qubit;
}

static void lowerFunction(func::FuncOp op) {
  const auto numWires = static_cast<size_t>(
      llvm::count_if(op.getArgumentTypes(), qco::isQubitOrTensor));
  auto args = llvm::map_to_vector(op.getArgumentTypes(), referenceType);
  auto results = llvm::map_to_vector(op.getResultTypes().drop_back(numWires),
                                     referenceType);
  op.setType(FunctionType::get(op.getContext(), args, results));
  if (!op.isDeclaration()) {
    if (numWires != 0) {
      auto* terminator = op.getBody().front().getTerminator();
      terminator->eraseOperands(terminator->getNumOperands() - numWires,
                                numWires);
    }
    for (auto [arg, type] : llvm::zip_equal(op.getArguments(), args)) {
      arg.setType(type);
    }
  }
}

static LogicalResult lowerCall(func::CallOp op, SymbolTableCollection& symbols,
                               IRRewriter& rewriter) {
  if (!llvm::any_of(op.getResultTypes(), qco::isQubitOrTensor)) {
    return success();
  }
  auto callee =
      symbols.lookupNearestSymbolFrom<func::FuncOp>(op, op.getCalleeAttr());
  if (!callee) {
    return op.emitOpError("callee is not defined");
  }
  const auto indices =
      qco::getQuantumArgumentIndices(callee.getArgumentTypes());
  const auto count = op.getNumResults() - indices.size();
  auto types = llvm::map_to_vector(
      TypeRange(op.getResultTypes()).take_front(count), referenceType);
  auto call = func::CallOp::create(rewriter, op.getLoc(), op.getCallee(), types,
                                   op.getOperands());
  call->setAttrs(op->getAttrs());
  if (auto attrs = op.getResAttrsAttr()) {
    call.setResAttrsAttr(
        rewriter.getArrayAttr(attrs.getValue().take_front(count)));
  }
  SmallVector<Value> results(call.getResults());
  for (auto i : indices) {
    results.emplace_back(op.getOperand(i));
  }
  rewriter.replaceOp(op, results);
  return success();
}

/// Keep register names and discard placement-only source indices.
static void copyStorageAttrs(Operation* source, Operation* storage) {
  storage->setDiscardableAttrs(source->getDiscardableAttrDictionary());
  storage->removeAttr(mqt::kSourceQubitIndicesAttr);
}

/// Store individually owned program qubits or placed sites in a fixed buffer.
static LogicalResult
lowerBuffer(Operation* op, ValueRange qubits, AllocationMode mode,
            IRRewriter& rewriter,
            DenseMap<Value, SmallVector<Value>>* sites = nullptr) {
  auto function = op->getParentOfType<func::FuncOp>();
  if (!function) {
    return op->emitOpError(
        "requires an enclosing function for a qubit reference buffer");
  }
  auto type = MemRefType::get({static_cast<int64_t>(qubits.size())},
                              qc::QubitType::get(op->getContext()));
  memref::AllocaOp storage;
  {
    OpBuilder::InsertionGuard guard(rewriter);
    if (mode == AllocationMode::Static) {
      rewriter.setInsertionPointToStart(&function.getBody().front());
    }
    storage = memref::AllocaOp::create(rewriter, op->getLoc(), type);
  }
  copyStorageAttrs(op, storage);
  if (sites != nullptr && llvm::all_of(qubits, [](Value q) {
        return q.getDefiningOp<qc::StaticOp>();
      })) {
    sites->try_emplace(storage, qubits);
  }
  for (auto [index, qubit] : llvm::enumerate(qubits)) {
    auto offset = arith::ConstantIndexOp::create(rewriter, op->getLoc(),
                                                 static_cast<int64_t>(index));
    memref::StoreOp::create(rewriter, op->getLoc(), qubit, storage,
                            ValueRange{offset});
  }
  rewriter.replaceOp(op, storage.getResult());
  return success();
}

static LogicalResult lowerTensorAlloc(qtensor::AllocOp op, AllocationMode mode,
                                      IRRewriter& rewriter) {
  // Gate-set synthesis keeps program qubits individually owned. Scratch
  // registers retain their original allocation and release scope.
  if (mode == AllocationMode::Program && mqt::isEntryPoint(op->getParentOp()) &&
      op->getBlock()->isEntryBlock()) {
    const auto width = getConstantIntValue(op.getSize());
    if (!width || *width <= 0) {
      return op.emitError("program qubit storage requires a fixed extent");
    }
    SmallVector<Value> qubits;
    for (int64_t index = 0; index < *width; ++index) {
      qubits.push_back(qc::AllocOp::create(rewriter, op.getLoc()));
    }
    return lowerBuffer(op, qubits, mode, rewriter);
  }
  auto type = cast<MemRefType>(referenceType(op.getResult().getType()));
  auto alloc = memref::AllocOp::create(
      rewriter, op.getLoc(), type,
      type.hasStaticShape() ? ValueRange{} : ValueRange{op.getSize()});
  copyStorageAttrs(op, alloc);
  rewriter.replaceOp(op, alloc.getResult());
  return success();
}

/// Resolve ownership after all producers have been rewritten.
///
/// A dominating allocation may follow its release in the textual block order.
static LogicalResult lowerTensorRelease(qtensor::DeallocOp op, Value storage,
                                        AllocationMode mode,
                                        IRRewriter& rewriter) {
  rewriter.setInsertionPoint(op);

  if (storage.getDefiningOp<memref::AllocOp>()) {
    memref::DeallocOp::create(rewriter, op.getLoc(), storage);
    return success();
  }
  // Stack buffers group individually owned qubits. Placed sites have no
  // release.
  if (mode != AllocationMode::Static) {
    auto type = cast<MemRefType>(storage.getType());
    if (!type.hasStaticShape()) {
      return op.emitError("program qubit storage requires a fixed extent");
    }
    for (int64_t index = 0; index < type.getDimSize(0); ++index) {
      auto offset =
          arith::ConstantIndexOp::create(rewriter, op.getLoc(), index);
      auto qubit = memref::LoadOp::create(rewriter, op.getLoc(), storage,
                                          ValueRange{offset});
      qc::DeallocOp::create(rewriter, op.getLoc(), qubit);
    }
  }
  return success();
}

/// Replace linear region arguments with references captured from outside.
static void captureReferences(Block& block, ValueRange refs) {
  size_t i = 0;
  for (auto arg : block.getArguments()) {
    if (qco::isQubitOrTensor(arg.getType())) {
      arg.replaceAllUsesWith(refs[i++]);
    }
  }
  block.eraseArguments(
      [](BlockArgument arg) { return qco::isQubitOrTensor(arg.getType()); });
}

/// Remove the linear state identified by the original loop signature.
///
/// Existing QC references can change across iterations. The block arguments
/// and results still distinguish them from converted QCO values.
static void lowerLoop(Operation* op, IRRewriter& rewriter) {
  const bool isFor = isa<scf::ForOp>(op);
  auto& before = op->getRegion(0).front();
  auto inputs = TypeRange(before.getArgumentTypes()).drop_front(isFor ? 1 : 0);
  auto outputs = op->getResultTypes();
  const auto inputWires = qco::getQuantumArgumentIndices(inputs);
  if (inputWires.empty()) {
    return;
  }
  const auto outputWires = qco::getQuantumArgumentIndices(outputs);
  const auto positions = [](unsigned count, ArrayRef<unsigned> wires,
                            unsigned offset = 0) {
    BitVector mask(count);
    for (auto i : wires) {
      mask.set(offset + i);
    }
    return mask;
  };
  auto inits = op->getOperands().take_back(inputs.size());
  SmallVector<Value> refs;
  for (auto [input, output] : llvm::zip_equal(inputWires, outputWires)) {
    refs.push_back(inits[input]);
    op->getResult(output).replaceAllUsesWith(inits[input]);
  }
  // Skip the bounds and step of scf.for and the predicate of scf.condition.
  op->eraseOperands(positions(op->getNumOperands(), inputWires, isFor ? 3 : 0));
  auto* yield = op->getRegions().back().front().getTerminator();
  yield->eraseOperands(positions(yield->getNumOperands(), inputWires));
  if (!isFor) {
    auto* condition = before.getTerminator();
    condition->eraseOperands(
        positions(condition->getNumOperands(), outputWires, 1));
  }
  for (auto& region : op->getRegions()) {
    captureReferences(region.front(), refs);
  }
  std::ignore =
      rewriter.eraseOpResults(op, positions(op->getNumResults(), outputWires));
}

static void lowerBranch(Operation* op, IRRewriter& rewriter) {
  auto refs = op->getOperands().drop_front();
  auto types = TypeRange(op->getResultTypes()).drop_back(refs.size());
  Operation* out;
  if (auto branch = dyn_cast<qco::IfOp>(op)) {
    out =
        scf::IfOp::create(rewriter, op->getLoc(), types, branch.getCondition());
  } else {
    auto sw = cast<qco::IndexSwitchOp>(op);
    out = scf::IndexSwitchOp::create(rewriter, op->getLoc(), types, sw.getArg(),
                                     sw.getCases(), sw.getNumCases());
  }
  for (auto [source, dest] :
       llvm::zip_equal(op->getRegions(), out->getRegions())) {
    if (isa<qco::IfOp>(op) && source.getRegionNumber() == 1 && types.empty() &&
        llvm::hasSingleElement(source.front())) {
      continue;
    }
    dest.takeBody(source);
    captureReferences(dest.front(), refs);
  }
  SmallVector<Value> results(out->getResults());
  llvm::append_range(results, refs);
  rewriter.replaceOp(op, results);
}

static Value binaryIndex(Value index, int64_t& low, int64_t& high);

namespace {

/// Keep the view graph symbolic. Visit only ancestors of an access, merging
/// paths at each split before following the shared prefix.
struct ViewIndices : qco::RegisterLengths {
  DenseMap<Operation*, size_t> order;
  struct Slot {
    Value index;
    Value selected;
  };

  auto resolve(OpBuilder& rewriter, Location loc, Value view, Value index) {
    llvm::SmallMapVector<Value, Slot, 4> slots;
    std::priority_queue<std::pair<size_t, Operation*>> pending;
    const auto put = [&](Value key, Slot slot) {
      if (auto* op = key.getDefiningOp();
          order.contains(op) && llvm::none_of(op->getResults(), [&](Value v) {
            return slots.count(v);
          })) {
        pending.emplace(order.lookup(op), op);
      }
      slots[key] = slot;
    };
    const auto take = [&](Value key) {
      auto slot = slots.lookup(key);
      if (slot.index) {
        slots.erase(key);
      }
      return slot;
    };
    put(view, {index, arith::ConstantIntOp::create(rewriter, loc, 1, 1)});
    while (!pending.empty()) {
      auto* op = pending.top().second;
      pending.pop();
      auto left = take(op->getResult(0));
      if (auto split = dyn_cast<qtensor::SplitOp>(op)) {
        auto right = take(split.getRight());
        if (right.index) {
          right.index = rewriter.createOrFold<arith::AddIOp>(
              loc, split.getIndex(), right.index);
          if (left.index) {
            left.index = rewriter.createOrFold<arith::SelectOp>(
                loc, left.selected, left.index, right.index);
            left.selected = rewriter.createOrFold<arith::OrIOp>(
                loc, left.selected, right.selected);
          } else {
            left = right;
          }
        }
        if (left.index) {
          put(op->getOperand(0), left);
        }
      } else if (left.index) {
        auto size = length(rewriter, op->getOperand(0), loc);
        auto before = rewriter.createOrFold<arith::CmpIOp>(
            loc, arith::CmpIPredicate::slt, left.index, size);
        auto known = getConstantIntValue(before);
        if (!known || *known != 0) {
          put(op->getOperand(0), {
                                     left.index,
                                     rewriter.createOrFold<arith::AndIOp>(
                                         loc, before, left.selected),
                                 });
        }
        if (!known || *known == 0) {
          auto after = rewriter.createOrFold<arith::CmpIOp>(
              loc, arith::CmpIPredicate::sle, size, left.index);
          put(op->getOperand(1),
              {
                  rewriter.createOrFold<arith::SubIOp>(loc, left.index, size),
                  rewriter.createOrFold<arith::AndIOp>(loc, after,
                                                       left.selected),
              });
        }
      }
    }
    return slots;
  }
};

/// Lower the contents of each region before replacing its owner.
///
/// Use operand ranges for wires, since a producer may already yield QC
/// references while enclosing block arguments retain their QCO type.
struct Lowering {
  AllocationMode mode;
  SymbolTableCollection symbols;
  SmallVector<func::FuncOp> functions;
  IRRewriter rewriter;
  DenseMap<OperationName, OperationName> gates;
  DenseMap<Value, SmallVector<Value>> sites;
  qc::QubitType qubitType;
  DictionaryAttr emptyAttributes;
  SmallVector<qtensor::DeallocOp> releases;
  SmallVector<Operation*> views;
  ViewIndices indices;
  bool specialized = false;

  void lowerAccess(memref::LoadOp access) {
    auto loc = access.getLoc();
    auto slots = indices.resolve(rewriter, loc, access->getOperand(0),
                                 access.getIndices().front());
    if (slots.size() == 1) {
      auto [storage, slot] = slots.front();
      // One bit can determine a whole chain of composed views.
      int64_t low = 0;
      int64_t high = 0;
      if (auto bit = binaryIndex(slot.index, low, high)) {
        auto yes = arith::ConstantIndexOp::create(rewriter, loc, high);
        auto no = arith::ConstantIndexOp::create(rewriter, loc, low);
        slot.index = rewriter.createOrFold<arith::SelectOp>(loc, bit, yes, no);
      }
      access->setOperands({storage, slot.index});
      return;
    }
    // Only the selected register's local index is in bounds.
    scf::IfOp first;
    OpBuilder::InsertionGuard guard(rewriter);
    for (auto& [storage, slot] : slots) {
      auto load = [&] {
        return memref::LoadOp::create(rewriter, loc, storage,
                                      ValueRange{slot.index})
            .getResult();
      };
      if (storage == slots.back().first) {
        scf::YieldOp::create(rewriter, loc, load());
        break;
      }
      auto branch = scf::IfOp::create(rewriter, loc, TypeRange{qubitType},
                                      slot.selected, true, true);
      if (first) {
        scf::YieldOp::create(rewriter, loc, branch.getResults());
      } else {
        first = branch;
      }
      rewriter.setInsertionPointToEnd(&branch.getThenRegion().front());
      scf::YieldOp::create(rewriter, loc, load());
      rewriter.setInsertionPointToEnd(&branch.getElseRegion().front());
    }
    rewriter.replaceOp(access, first.getResults());
  }

  // Borrow the underlying storage, passing cuts as ordinary index arguments.
  // Cache by the view graph, never by SSA identity or runtime position.
  LogicalResult borrowViews(ModuleOp moduleOp) {
    auto isView = [](Operation* op) {
      return isa_and_present<qtensor::SplitOp, qtensor::JoinOp>(op);
    };
    SmallVector<func::CallOp> pending;
    auto enqueue = [&](func::CallOp call) {
      if (llvm::any_of(call.getOperands(),
                       [&](Value v) { return isView(v.getDefiningOp()); })) {
        pending.push_back(call);
      }
    };
    moduleOp.walk(enqueue);
    if (pending.empty()) {
      return success();
    }
    DenseSet<Operation*> recursive;
    const CallGraph graph(moduleOp);
    for (auto scc = llvm::scc_begin(&graph); !scc.isAtEnd(); ++scc) {
      if (scc.hasCycle()) {
        for (auto* node : *scc) {
          if (!node->isExternal()) {
            recursive.insert(node->getCallableRegion()->getParentOp());
          }
        }
      }
    }
    using Layout =
        std::tuple<Operation*, SmallVector<unsigned>, SmallVector<Type>>;
    DenseMap<Layout, func::FuncOp> specializations;
    BackwardSliceOptions options;
    options.omitBlockArguments = options.inclusive = true;
    options.filter = isView;
    while (!pending.empty()) {
      auto call = pending.pop_back_val();
      llvm::SetVector<Operation*> plan;
      for (Value input : call.getOperands()) {
        if (auto* op = input.getDefiningOp();
            isView(op) && failed(getBackwardSlice(op, &plan, options))) {
          return call.emitOpError("cannot trace borrowed view");
        }
      }
      if (llvm::all_of(plan, [](Operation* op) {
            auto split = dyn_cast<qtensor::SplitOp>(op);
            return (!split || getConstantIntValue(split.getIndex())) &&
                   llvm::all_of(op->getResultTypes(), [](Type type) {
                     return cast<ShapedType>(type).hasStaticShape();
                   });
          })) {
        continue;
      }
      auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (!callee || callee.isDeclaration() || recursive.contains(callee)) {
        return call.emitOpError(
            "dynamic views require a defined, nonrecursive helper");
      }
      // Number the values of this straight-line plan in definition order.
      DenseMap<Value, unsigned> values;
      SmallVector<Value> captures;
      SmallVector<unsigned> layout;
      SmallVector<Type> types;
      for (auto* view : plan) {
        layout.push_back(view->getNumResults());
        for (Value v : view->getOperands()) {
          if (values.try_emplace(v, values.size()).second) {
            captures.push_back(v);
            types.push_back(v.getType());
          }
          layout.push_back(values.lookup(v));
        }
        // Intermediate static extents determine which slot a join selects.
        for (Value v : view->getResults()) {
          values.try_emplace(v, values.size());
          types.push_back(v.getType());
        }
      }
      llvm::BitVector replace(call.getNumOperands());
      SmallVector<Value> args;
      for (auto [i, v] : llvm::enumerate(call.getOperands())) {
        if (isView(v.getDefiningOp())) {
          if (auto attrs = callee.getArgAttrDict(i);
              call.getArgAttrsAttr() || (attrs && !attrs.empty())) {
            return call.emitOpError(
                "cannot distribute argument attributes across a view");
          }
          replace.set(i);
          layout.push_back(values.lookup(v) + 1);
        } else {
          args.push_back(v);
          layout.push_back(0);
        }
      }
      llvm::append_range(args, captures);
      auto& target =
          specializations[{callee, std::move(layout), std::move(types)}];
      if (!target) {
        specialized = true;
        target = callee.clone();
        symbols.getSymbolTable(moduleOp).insert(target);
        IRMapping mapping;
        for (auto value : captures) {
          auto next = target.getNumArguments();
          if (failed(target.insertArgument(next, value.getType(), {},
                                           call.getLoc()))) {
            return failure();
          }
          mapping.map(value, target.getArgument(next));
        }
        rewriter.setInsertionPointToStart(&target.front());
        for (auto* view : plan) {
          rewriter.clone(*view, mapping);
        }
        for (auto i : replace.set_bits()) {
          target.getArgument(i).replaceAllUsesWith(
              mapping.lookup(call.getOperand(i)));
        }
        replace.resize(target.getNumArguments());
        if (failed(target.eraseArguments(replace))) {
          return failure();
        }
        target.walk([&](Operation* op) {
          if (isView(op)) {
            views.push_back(op);
          } else if (auto release = dyn_cast<qtensor::DeallocOp>(op)) {
            releases.push_back(release);
          } else if (auto nested = dyn_cast<func::CallOp>(op)) {
            enqueue(nested);
          }
        });
      }
      call.setCallee(target.getSymName());
      call->setOperands(args);
    }
    return success();
  }

  LogicalResult lowerViews(ModuleOp moduleOp) {
    llvm::MapVector<Value, qtensor::DeallocOp> ends;
    for (auto release : releases) {
      ends[release->getOperand(0)] = release;
    }
    // Only joins need the extent of their left operand. Borrow that length
    // alongside the register, up to the call site that owns it.
    std::optional<SymbolUserMap> users;
    auto length = [&](auto&& self, Value v) -> Value {
      return indices.length(
          rewriter, v, v.getLoc(), [&](BlockArgument arg) -> Value {
            auto function =
                dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
            if (!function || !function.isPrivate()) {
              return {};
            }
            auto pos = function.getNumArguments();
            if (failed(function.insertArgument(pos, rewriter.getIndexType(), {},
                                               arg.getLoc()))) {
              return {};
            }
            if (!users) {
              users.emplace(symbols, moduleOp);
            }
            auto size = function.getArgument(pos);
            indices.lengths[arg] = size;
            for (auto* user : users->getUsers(function)) {
              auto call = dyn_cast<func::CallOp>(user);
              if (!call || call.getArgAttrsAttr()) {
                return {};
              }
              OpBuilder::InsertionGuard guard(rewriter);
              rewriter.setInsertionPoint(call);
              auto n = self(self, call.getOperand(arg.getArgNumber()));
              if (!n) {
                return {};
              }
              call->insertOperands(pos, n);
            }
            return size;
          });
    };
    for (auto* view : views) {
      indices.order.try_emplace(view, indices.order.size());
      if (auto join = dyn_cast<qtensor::JoinOp>(view)) {
        rewriter.setInsertionPoint(view);
        if (!length(length, join->getOperand(0))) {
          return view->emitOpError(
              "cannot determine length of borrowed register");
        }
      }
    }
    // Propagate loads and lifetime ends backwards through the view graph.
    // Both halves borrow the same allocation until the last half is released.
    for (ArrayRef<Operation*> remaining = views; !remaining.empty();
         remaining = remaining.drop_back()) {
      auto* view = remaining.back();
      qtensor::DeallocOp end;
      for (Value result : view->getResults()) {
        if (auto release = ends.lookup(result)) {
          ends.erase(result);
          if (end && end->getBlock() != release->getBlock()) {
            return view->emitOpError(
                "split registers must end in the same block");
          }
          if (!end || (end != release && end->isBeforeInBlock(release))) {
            end = release;
          }
        }
        for (auto& use : llvm::make_early_inc_range(result.getUses())) {
          auto* user = use.getOwner();
          auto loc = user->getLoc();
          rewriter.setInsertionPoint(user);
          if (auto access = dyn_cast<memref::LoadOp>(user)) {
            lowerAccess(access);
          } else if (isa<func::CallOp>(user)) {
            auto type = cast<MemRefType>(referenceType(result.getType()));
            if (!type.hasStaticShape()) {
              return user->emitOpError(
                  "borrowing a split or joined view requires a fixed extent");
            }
            auto buffer = memref::AllocaOp::create(rewriter, loc, type);
            for (int64_t i = 0; i < type.getDimSize(0); ++i) {
              Value index = arith::ConstantIndexOp::create(rewriter, loc, i);
              auto access = memref::LoadOp::create(rewriter, loc, qubitType,
                                                   result, ValueRange{index});
              memref::StoreOp::create(rewriter, loc, access.getResult(), buffer,
                                      ValueRange{index});
              rewriter.setInsertionPoint(access);
              lowerAccess(access);
              rewriter.setInsertionPoint(user);
            }
            use.set(buffer);
          }
        }
      }
      if (end) {
        ends[view->getOperand(0)] = end;
        if (isa<qtensor::JoinOp>(view)) {
          ends[view->getOperand(1)] = end;
        }
      }
    }
    for (auto [storage, release] : ends) {
      if (failed(lowerTensorRelease(release, storage, mode, rewriter))) {
        return failure();
      }
    }
    for (auto release : releases) {
      rewriter.eraseOp(release);
    }
    for (auto* view : llvm::reverse(views)) {
      rewriter.eraseOp(view);
    }
    if (!views.empty()) {
      std::ignore = runRegionDCE(rewriter, moduleOp->getRegions());
    }
    return success();
  }

  Lowering(MLIRContext* context, AllocationMode allocationMode)
      : mode(allocationMode), rewriter(context),
        qubitType(qc::QubitType::get(context)),
        emptyAttributes(DictionaryAttr::get(context)) {
    auto add = [&](StringRef source, StringRef target) {
      gates.try_emplace(OperationName(source, context), target, context);
    };
    add(qco::GPhaseOp::getOperationName(), qc::GPhaseOp::getOperationName());
    add(qco::ResetOp::getOperationName(), qc::ResetOp::getOperationName());
#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  add(qco::KEY##Op::getOperationName(), qc::KEY##Op::getOperationName());
#include "mqt/Conversion/GateTable.def"
  }

  LogicalResult lower(Operation* op) {
    if (!isa_and_nonnull<qco::QCODialect, qtensor::QTensorDialect,
                         func::FuncDialect, scf::SCFDialect>(
            op->getDialect())) {
      return success();
    }
    rewriter.setInsertionPoint(op);
    auto operands = op->getOperands();
    auto loc = op->getLoc();
    // Graph regions can contain cycles. Forwarding a cycle eventually
    // makes an operation its own producer, which cannot be replaced.
    if (llvm::any_of(operands, [op](Value value) {
          return value.getDefiningOp() == op &&
                 qco::isQubitOrTensor(value.getType());
        })) {
      return op->emitOpError("cannot lower cyclic quantum values");
    }
    // Standard gate operands start with the target wires.
    if (auto it = gates.find(op->getName()); it != gates.end()) {
      rewriter.insert(Operation::create(loc, it->second, {}, operands,
                                        emptyAttributes, {}, {}, 0));
      op->replaceAllUsesWith(operands.take_front(op->getNumResults()));
      op->erase();
      return success();
    }
    if (auto site = dyn_cast<qco::StaticOp>(op)) {
      rewriter.replaceOpWithNewOp<qc::StaticOp>(op, site.getIndex());
    } else if (isa<qco::AllocOp>(op)) {
      rewriter.replaceOpWithNewOp<qc::AllocOp>(op);
    } else if (isa<qco::SinkOp>(op)) {
      if (mode == AllocationMode::Unset) {
        return op->emitOpError(
            "cannot exist without an established qubit allocation mode");
      }
      if (mode != AllocationMode::Static) {
        qc::DeallocOp::create(rewriter, loc, operands.front());
      }
      rewriter.eraseOp(op);
    } else if (isa<qco::MeasureOp>(op)) {
      auto bit = qc::MeasureOp::create(rewriter, loc, operands.front());
      rewriter.replaceOp(op, {operands.front(), bit.getResult()});
    } else if (auto delay = dyn_cast<qco::DelayOp>(op)) {
      qc::DelayOp::create(rewriter, loc, operands.front(), delay.getDuration(),
                          delay.getUnitAttr());
      rewriter.replaceOp(op, operands);
    } else if (auto barrier = dyn_cast<qco::BarrierOp>(op)) {
      qc::BarrierOp::create(rewriter, loc, operands, barrier.getLabelAttr());
      rewriter.replaceOp(op, operands);
    } else if (auto unitary = dyn_cast<qco::UnitaryOp>(op)) {
      qc::UnitaryOp::create(rewriter, loc, unitary.getMatrix(), operands);
      rewriter.replaceOp(op, operands);
    } else if (isa<qco::CtrlOp, qco::InvOp, qco::PowOp>(op)) {
      Operation* out;
      if (auto ctrl = dyn_cast<qco::CtrlOp>(op)) {
        out = qc::CtrlOp::create(rewriter, loc, ctrl.getControlsIn(),
                                 ctrl.getTargetsIn());
      } else if (isa<qco::InvOp>(op)) {
        out = qc::InvOp::create(rewriter, loc, operands);
      } else {
        out = qc::PowOp::create(rewriter, loc, operands.front(),
                                operands.drop_front());
      }
      auto& region = out->getRegion(0);
      region.takeBody(op->getRegion(0));
      for (auto arg : region.front().getArguments()) {
        arg.setType(qubitType);
      }
      rewriter.replaceOp(op, operands.take_back(op->getNumResults()));
    } else if (isa<qco::YieldOp>(op)) {
      if (isa<qco::IfOp, qco::IndexSwitchOp>(op->getParentOp())) {
        rewriter.replaceOpWithNewOp<scf::YieldOp>(
            op, operands.drop_back(op->getParentOp()->getNumOperands() - 1));
      } else {
        rewriter.replaceOpWithNewOp<qc::YieldOp>(op);
      }
    } else if (isa<qco::IfOp, qco::IndexSwitchOp>(op)) {
      lowerBranch(op, rewriter);
    } else if (auto call = dyn_cast<qco::CallOp>(op)) {
      auto out =
          qc::CallOp::create(rewriter, loc, call.getCalleeAttr(), operands);
      out->setAttrs(op->getAttrs());
      out.removeResAttrsAttr();
      rewriter.replaceOp(op, operands.take_back(op->getNumResults()));
    } else if (auto alloc = dyn_cast<qtensor::AllocOp>(op)) {
      return lowerTensorAlloc(alloc, mode, rewriter);
    } else if (auto buf = dyn_cast<qtensor::FromElementsOp>(op)) {
      return lowerBuffer(buf, operands, mode, rewriter, &sites);
    } else if (isa<qtensor::SplitOp, qtensor::JoinOp>(op)) {
      views.push_back(op);
    } else if (auto release = dyn_cast<qtensor::DeallocOp>(op)) {
      releases.push_back(release);
    } else if (isa<qtensor::ExtractOp>(op)) {
      // A static register holds immutable references, even across a loop.
      if (auto it = sites.find(operands.front()); it != sites.end()) {
        auto slot = getConstantIntValue(operands[1]);
        if (slot && *slot >= 0 && std::cmp_less(*slot, it->second.size())) {
          rewriter.replaceOp(op, {operands.front(), it->second[*slot]});
          return success();
        }
      }
      auto load = memref::LoadOp::create(
          rewriter, loc, qubitType, operands.front(), operands.drop_front());
      rewriter.replaceOp(op, {operands.front(), load.getResult()});
    } else if (isa<qtensor::InsertOp>(op)) {
      rewriter.replaceOp(op, operands[1]);
    } else if (auto function = dyn_cast<func::FuncOp>(op)) {
      if (llvm::any_of(function.getResultTypes(), qco::isQubitOrTensor)) {
        functions.push_back(function);
      }
    } else if (auto call = dyn_cast<func::CallOp>(op)) {
      return lowerCall(call, symbols, rewriter);
    } else if (isa<scf::ForOp, scf::WhileOp>(op)) {
      lowerLoop(op, rewriter);
    } else if (isa_and_nonnull<qco::QCODialect, qtensor::QTensorDialect>(
                   op->getDialect())) {
      return op->emitOpError("unsupported quantum operation");
    }
    return success();
  }
};

} // namespace

/// Register operations in source order, grouped by the storage they share.
/// Unrelated allocations (including loop-carried ones) need no legalization.
static auto registerGroups(Block& block) {
  llvm::EquivalenceClasses<Value> groups;
  SmallVector<std::pair<Value, Operation*>> ops;
  for (auto& op : block) {
    if (auto call = dyn_cast<func::CallOp>(op)) {
      const qco::BorrowedQubits borrowed(call.getOperandTypes(),
                                         call.getResultTypes());
      for (auto [i, resultIndex] : borrowed.pairs) {
        auto result = call.getResult(resultIndex);
        if (isa<RankedTensorType>(result.getType())) {
          groups.unionSets(call.getOperand(i), result);
        }
      }
    }
    if (!isa<qtensor::AllocOp, qtensor::ExtractOp, qtensor::InsertOp,
             qtensor::JoinOp, qtensor::SplitOp, qtensor::DeallocOp>(op)) {
      continue;
    }
    auto key = isa<qtensor::DeallocOp>(op) ? op.getOperand(0) : op.getResult(0);
    for (auto operand : op.getOperands()) {
      if (isa<RankedTensorType>(operand.getType())) {
        groups.unionSets(key, operand);
      }
    }
    if (auto split = dyn_cast<qtensor::SplitOp>(op)) {
      groups.unionSets(key, split.getRight());
    }
    ops.emplace_back(key, &op);
  }
  llvm::MapVector<Value, SmallVector<Operation*>> sets;
  for (auto [key, op] : ops) {
    if (groups.contains(key)) {
      sets[groups.getLeaderValue(key)].push_back(op);
    }
  }
  return sets;
}

static bool hasRuntimeIndex(Operation* op) {
  if (auto split = dyn_cast<qtensor::SplitOp>(op)) {
    return !getConstantIntValue(split.getIndex());
  }
  auto extract = dyn_cast<qtensor::ExtractOp>(op);
  return extract && !getConstantIntValue(extract.getIndex());
}

/// Give locally owned registers one index space when an access can select
/// between allocations. Represent their original intervals as ordinary splits.
static LogicalResult packJoinedRegisters(ArrayRef<Operation*> ops) {
  SmallVector<qtensor::AllocOp> set;
  for (auto* op : ops) {
    if (auto alloc = dyn_cast<qtensor::AllocOp>(op)) {
      set.push_back(alloc);
    }
  }
  if (set.size() < 2 || !llvm::any_of(ops, [](Operation* op) {
        return hasRuntimeIndex(op) ||
               (isa<qtensor::JoinOp>(op) &&
                !cast<ShapedType>(op->getResult(0).getType()).hasStaticShape());
      })) {
    return success();
  }
  IRRewriter rewriter(set.front().getContext());
  auto first = set.front();
  int64_t total = 0;
  for (auto alloc : set) {
    auto size = getConstantIntValue(alloc.getSize());
    if (!size || !alloc->getDiscardableAttrDictionary().empty()) {
      return success();
    }
    if (llvm::AddOverflow(total, *size, total) != 0) {
      return alloc.emitError("combined register length overflows");
    }
  }
  rewriter.setInsertionPoint(first);
  auto loc = first.getLoc();
  Value storage = qtensor::AllocOp::create(
      rewriter, loc,
      arith::ConstantIndexOp::create(rewriter, loc, total).getResult());
  for (auto alloc : ArrayRef(set).drop_back()) {
    auto width = *getConstantIntValue(alloc.getSize());
    total -= width;
    auto rest = total == getConstantIntValue(set.back().getSize())
                    ? set.back().getType()
                    : cast<RankedTensorType>(storage.getType()).clone({total});
    auto split = qtensor::SplitOp::create(
        rewriter, loc, alloc.getType(), rest, storage,
        arith::ConstantIndexOp::create(rewriter, loc, width).getResult());
    rewriter.replaceOp(alloc, split.getLeft());
    storage = split.getRight();
  }
  rewriter.replaceOp(set.back(), storage);
  return success();
}

namespace {

/// Convert QCO's linear SSA chains to QC qubit references.
struct QCOToQC final : impl::QCOToQCBase<QCOToQC> {
  using QCOToQCBase::QCOToQCBase;

  void getDependentDialects(DialectRegistry& registry) const override {
    QCOToQCBase::getDependentDialects(registry);
    arith::registerValueBoundsOpInterfaceExternalModels(registry);
    scf::registerValueBoundsOpInterfaceExternalModels(registry);
  }

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    auto mode = AllocationMode::Unset;
    bool hasJoin = false;
    if (failed(verifyConversionInput(moduleOp, mode, hasJoin))) {
      return signalPassFailure();
    }

    if (scalarizeViews && failed(resolveQubitRegisters(
                              moduleOp, std::numeric_limits<size_t>::max()))) {
      return signalPassFailure();
    }
    if (!scalarizeViews && mode == AllocationMode::Dynamic && hasJoin) {
      for (auto func : moduleOp.getOps<func::FuncOp>()) {
        for (auto& block : func) {
          auto sets = registerGroups(block);
          for (auto& group : llvm::make_second_range(sets)) {
            if (failed(packJoinedRegisters(group))) {
              return signalPassFailure();
            }
          }
        }
      }
    }
    Lowering lowering(&getContext(), mode);
    auto result = moduleOp.walk(
        [&](Operation* op) -> WalkResult { return lowering.lower(op); });
    if (result.wasInterrupted()) {
      return signalPassFailure();
    }
    // Calls use the original callee signature regardless of definition order.
    for (auto function : lowering.functions) {
      lowerFunction(function);
    }
    const bool hasViews = !lowering.views.empty();
    if ((hasViews && failed(lowering.borrowViews(moduleOp))) ||
        failed(lowering.lowerViews(moduleOp))) {
      return signalPassFailure();
    }
    if (lowering.specialized) {
      OpPassManager pm(ModuleOp::getOperationName());
      pm.addPass(createSymbolDCEPass());
      if (failed(runPipeline(pm, moduleOp))) {
        return signalPassFailure();
      }
    }
  }
};

} // namespace

/// Specialize a whole index expression on one bit, including any earlier
/// swaps controlled by the same bit. Independent inputs use general routing.
static Value binaryIndex(Value index, int64_t& low, int64_t& high) {
  Value bit = index;
  while (auto* op = bit.getDefiningOp()) {
    if (!isa_and_nonnull<arith::ArithDialect>(op->getDialect())) {
      break;
    }
    auto inputs = op->getOperands();
    auto it = llvm::find_if(
        inputs, [](Value input) { return !mqt::getLiteral(input); });
    if (it == inputs.end()) {
      return {};
    }
    bit = *it;
  }
  // Classical branches can encode the same choice as arith.select.
  auto choice = bit;
  auto branch = choice.getDefiningOp<scf::IfOp>();
  if (branch) {
    bit = branch.getCondition();
  }
  if (!bit.getType().isInteger(1)) {
    return {};
  }
  for (bool outcome : {false, true}) {
    DenseMap<Value, Attribute> cache{
        {bit, BoolAttr::get(index.getContext(), outcome)},
    };
    if (branch) {
      auto yield = outcome ? branch.thenYield() : branch.elseYield();
      auto literal = mqt::getLiteral(
          yield.getOperand(cast<OpResult>(choice).getResultNumber()));
      if (!literal) {
        return {};
      }
      cache[choice] = literal;
    }
    auto result = dyn_cast_if_present<IntegerAttr>(
        mqt::valueToConstantAttr(index, cache));
    if (!result) {
      return {};
    }
    (outcome ? high : low) = result.getInt();
  }
  return bit;
}

/// Resolve fixed-width registers in a straight-line block before placement.
/// Move a selected state to a free wire, updating later selections through
/// each transposition. Undo the moves when the corresponding slots close.
static LogicalResult resolveGroup(ArrayRef<Operation*> ops, size_t capacity,
                                  const DenseMap<Value, Value>& origins) {
  auto& block = *ops.front()->getBlock();
  IRRewriter rewriter(block.getParentOp()->getContext());
  ViewIndices indices;
  // Keep the original allocations and their layout. Only extract slots
  // which can participate in the computation, once per physical wire.
  int64_t count = 0;
  using Register = std::pair<int64_t, Value>;
  // Positive register sizes give us strictly increasing bases.
  SmallVector<Register> registers;
  auto registerAt = [&](int64_t i) -> Register& {
    return *std::prev(
        std::ranges::upper_bound(registers, i, {}, &Register::first));
  };
  DenseMap<Value, int64_t> bases;
  llvm::MapVector<int64_t, Value> wires;
  auto wireAt = [&](int64_t i) {
    auto [it, fresh] = wires.try_emplace(i);
    if (fresh) {
      auto& [base, tensor] = registerAt(i);
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfter(tensor.getDefiningOp());
      auto loc = tensor.getLoc();
      auto pos = arith::ConstantIndexOp::create(rewriter, loc, i - base);
      auto extract = qtensor::ExtractOp::create(rewriter, loc, tensor, pos);
      tensor = extract.getOutTensor();
      it->second = extract.getResult();
    }
    return it->second;
  };
  struct Move {
    int64_t lane;
    Value index;
    SmallVector<std::pair<Value, int64_t>> swaps;
    bool closed = false;
  };
  SmallVector<Move> moves;
  DenseMap<Value, size_t> opened;
  for (auto* op : ops) {
    auto loc = op->getLoc();
    rewriter.setInsertionPoint(op);
    auto constant = [&](int64_t n) -> Value {
      return arith::ConstantIndexOp::create(rewriter, loc, n);
    };
    auto swap = [&](Value condition, int64_t a, int64_t b) {
      SmallVector<Value, 2> pair{wireAt(a), wireAt(b)};
      ValueRange inputs(pair);
      auto branch = qco::IfOp::create(rewriter, loc, TypeRange{},
                                      inputs.getTypes(), condition, inputs);
      OpBuilder::InsertionGuard guard(rewriter);
      for (auto [i, region] : llvm::enumerate(branch->getRegions())) {
        auto* body =
            rewriter.createBlock(&region, {}, inputs.getTypes(), {loc, loc});
        if (i == 0) {
          auto exchange = qco::SWAPOp::create(
              rewriter, loc, body->getArgument(0), body->getArgument(1));
          qco::YieldOp::create(rewriter, loc, exchange.getResults());
        } else {
          qco::YieldOp::create(rewriter, loc, body->getArguments());
        }
      }
      wires[a] = branch.getResult(0);
      wires[b] = branch.getResult(1);
    };
    if (auto alloc = dyn_cast<qtensor::AllocOp>(op)) {
      auto size = getConstantIntValue(alloc.getSize());
      if (!size || *size <= 0) {
        return alloc.emitError(
            "static placement requires a constant qubit count");
      }
      bases[alloc.getResult()] = count;
      registers.emplace_back(count, alloc.getResult());
      if (llvm::AddOverflow(count, *size, count) != 0 ||
          std::cmp_greater(count, capacity)) {
        return alloc.emitError(
            "requires more program qubits than the target site count");
      }
    } else if (isa<qtensor::SplitOp, qtensor::JoinOp>(op)) {
      for (auto operand : op->getOperands()) {
        if (isa<RankedTensorType>(operand.getType()) &&
            !bases.contains(operand) &&
            !indices.order.contains(operand.getDefiningOp())) {
          return op->emitError(
              "static placement requires local register storage");
        }
      }
      indices.order.try_emplace(op, indices.order.size());
    } else if (auto extract = dyn_cast<qtensor::ExtractOp>(op)) {
      auto slots = indices.resolve(rewriter, loc, extract.getTensor(),
                                   extract.getIndex());
      Value index;
      for (auto& [root, slot] : slots) {
        if (!bases.contains(root)) {
          return op->emitError("unsupported register source");
        }
        auto offset = rewriter.createOrFold<arith::AddIOp>(
            loc, slot.index, constant(bases.lookup(root)));
        index = index ? rewriter.createOrFold<arith::SelectOp>(
                            loc, slot.selected, offset, index)
                      : offset;
      }
      // A distinct later operand can only be displaced from the destination.
      for (auto& move : moves) {
        if (move.swaps.empty()) {
          continue;
        }
        auto dest = constant(move.lane);
        auto hit = rewriter.createOrFold<arith::CmpIOp>(
            loc, arith::CmpIPredicate::eq, index, dest);
        auto displaced = move.index;
        if (move.closed) {
          auto back = rewriter.createOrFold<arith::CmpIOp>(
              loc, arith::CmpIPredicate::eq, index, move.index);
          index =
              rewriter.createOrFold<arith::SelectOp>(loc, back, dest, index);
        }
        index =
            rewriter.createOrFold<arith::SelectOp>(loc, hit, displaced, index);
      }
      auto fixed = getConstantIntValue(index);
      int64_t lane = fixed.value_or(0);
      int64_t other = 0;
      Value bit;
      if (!fixed) {
        bit = binaryIndex(index, lane, other);
        if (!bit) {
          lane = 0;
          while (lane < count && wires.count(lane) != 0 &&
                 !wires.lookup(lane)) {
            ++lane;
          }
        }
      }
      if (lane < 0 || lane >= count || !wireAt(lane) ||
          (bit && (other < 0 || other >= count || !wireAt(other)))) {
        return op->emitError("no distinct wire for register slot");
      }
      auto original = extract.getResult();
      opened[original] = moves.size();
      auto& move = moves.emplace_back(Move{lane, index, {}});
      if (bit && lane != other) {
        swap(bit, lane, other);
        move.swaps.emplace_back(bit, other);
      } else if (!fixed && !bit) {
        for (int64_t i = 0; i < count; ++i) {
          if (i == lane || !wireAt(i)) {
            continue;
          }
          auto test = rewriter.createOrFold<arith::CmpIOp>(
              loc, arith::CmpIPredicate::eq, index, constant(i));
          swap(test, lane, i);
          move.swaps.emplace_back(test, i);
        }
      }
      auto wire = std::exchange(wires[lane], Value{});
      opened[wire] = opened.lookup(original);
      original.replaceAllUsesWith(wire);
      extract.getOutTensor().replaceAllUsesWith(extract.getTensor());
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
      auto it = opened.find(
          origins.lookup_or(insert.getScalar(), insert.getScalar()));
      if (it == opened.end()) {
        return op->emitError("no matching register extraction");
      }
      auto& move = moves[it->second];
      wires[move.lane] = insert.getScalar();
      move.closed = true;
      while (!moves.empty() && moves.back().closed) {
        for (auto [test, i] : llvm::reverse(moves.back().swaps)) {
          swap(test, moves.back().lane, i);
        }
        moves.pop_back();
      }
      insert.getResult().replaceAllUsesWith(insert.getDest());
    }
  }
  if (!moves.empty()) {
    return block.getParentOp()->emitError(
        "static placement requires restored register slots");
  }
  rewriter.setInsertionPoint(block.getTerminator());
  for (auto [i, wire] : wires) {
    auto& [base, tensor] = registerAt(i);
    auto pos =
        arith::ConstantIndexOp::create(rewriter, tensor.getLoc(), i - base);
    tensor =
        qtensor::InsertOp::create(rewriter, tensor.getLoc(), wire, tensor, pos);
  }
  for (auto tensor : llvm::make_second_range(registers)) {
    qtensor::DeallocOp::create(rewriter, tensor.getLoc(), tensor);
  }
  for (auto* op : llvm::reverse(ops)) {
    if (isa<qtensor::AllocOp>(op)) {
      continue;
    }
    if (!op->use_empty()) {
      return op->emitError(
          "unsupported use of a register during static placement");
    }
    rewriter.eraseOp(op);
  }
  return success();
}

LogicalResult resolveQubitRegisters(ModuleOp moduleOp, size_t capacity) {
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !entry.getBody().hasOneBlock()) {
    return success();
  }
  auto needsWires = [](Operation* op) {
    return isa<qtensor::SplitOp, qtensor::JoinOp>(op) || hasRuntimeIndex(op);
  };
  if (llvm::none_of(entry.front(),
                    [&](Operation& op) { return needsWires(&op); })) {
    return success();
  }
  DenseMap<Value, Value> origins;
  if (failed(qco::verifyLinearity(moduleOp, origins))) {
    return failure();
  }
  auto sets = registerGroups(entry.front());
  for (auto& group : llvm::make_second_range(sets)) {
    if (!llvm::any_of(group, needsWires)) {
      continue;
    }
    for (auto* op : group) {
      if (auto insert = dyn_cast<qtensor::InsertOp>(op);
          insert && failed(verifyTensorSlot(insert, origins))) {
        return failure();
      }
    }
    if (failed(resolveGroup(group, capacity, origins))) {
      return failure();
    }
  }
  return success();
}

} // namespace mlir
