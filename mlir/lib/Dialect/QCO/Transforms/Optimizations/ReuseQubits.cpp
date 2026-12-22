/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/WireIterator.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "QubitReuse.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <queue>
#include <tuple>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_REUSEQUBITS
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

// A unitary call may write a scoped phase. Trust only callees whose bodies
// have already been checked, including the operations inside modifiers.
static bool
isEffectFreeForReuse(Operation* root,
                     const DenseSet<Operation*>& effectFreeFunctions,
                     SymbolTableCollection& symbols) {
  auto check = [&](Operation* op) {
    if (auto call = dyn_cast<CallOp>(op)) {
      auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      return callee && effectFreeFunctions.contains(callee)
                 ? WalkResult::skip()
                 : WalkResult::interrupt();
    }
    const bool recursive = op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
    auto effects = dyn_cast<MemoryEffectOpInterface>(op);
    if (effects ? !effects.hasNoEffect() : !recursive) {
      return WalkResult::interrupt();
    }
    return recursive ? WalkResult::advance() : WalkResult::skip();
  };
  return !root->walk<WalkOrder::PreOrder>(check).wasInterrupted();
}

namespace {
class ReuseAnalysis {
public:
  [[nodiscard]] static std::optional<ReuseAnalysis>
  analyze(AllocOp alloc, const DenseSet<Operation*>& effectFreeFunctions,
          SymbolTableCollection& symbols) {
    ReuseAnalysis analysis(alloc->getBlock());
    getForwardSlice(alloc.getResult(), &analysis.forwardSlice);

    for (auto* operation : analysis.forwardSlice) {
      auto* ancestor = analysis.block->findAncestorOpInBlock(*operation);
      if (ancestor == nullptr) {
        return std::nullopt;
      }
      analysis.users.insert(ancestor);
    }

    for (auto& operation : *analysis.block) {
      if (!analysis.users.contains(&operation) || isa<SinkOp>(operation) ||
          isEffectFreeForReuse(&operation, effectFreeFunctions, symbols)) {
        continue;
      }
      analysis.firstEffectfulUser = &operation;
      break;
    }
    return analysis;
  }

  [[nodiscard]] bool canReuse(SinkOp sink) const {
    return !forwardSlice.contains(sink.getOperation()) &&
           (firstEffectfulUser == nullptr ||
            sink->isBeforeInBlock(firstEffectfulUser));
  }

  void moveUsersAfter(Operation* insertionPoint,
                      PatternRewriter& rewriter) const {
    assert(insertionPoint->getBlock() == block &&
           "reuse point must be in the analyzed block");

    SmallVector<Operation*> operationsToMove;
    for (auto& operation : *block) {
      if (&operation == insertionPoint) {
        break;
      }
      if (users.contains(&operation)) {
        operationsToMove.push_back(&operation);
      }
    }

    for (auto* operation : operationsToMove) {
      rewriter.moveOpAfter(operation, insertionPoint);
      insertionPoint = operation;
    }
  }

private:
  explicit ReuseAnalysis(Block* const block) : block(block) {}

  Block* block;
  SetVector<Operation*> forwardSlice;
  llvm::DenseSet<Operation*> users;
  Operation* firstEffectfulUser = nullptr;
};

/// This is the main qubit reuse pattern.
struct ReuseQubitsPattern final : OpRewritePattern<AllocOp> {
  ReuseQubitsPattern(MLIRContext* context,
                     const DenseSet<Operation*>& effectFreeFunctions,
                     SymbolTableCollection& symbols)
      : OpRewritePattern(context), effectFreeFunctions_(effectFreeFunctions),
        symbols_(symbols) {}

  /// Rewrites the given `AllocOp` and `SinkOp` to reuse the
  /// qubit instead.
  ///
  /// @param alloc The allocation that will be replaced by qubit reuse.
  /// @param sink The sink that will be replaced by a new reset
  /// operation.
  /// @param rewriter The pattern rewriter to use for the rewrite.
  static void rewriteForReuse(AllocOp alloc, SinkOp sink,
                              const ReuseAnalysis& analysis,
                              PatternRewriter& rewriter) {
    rewriter.setInsertionPointAfter(sink);
    auto reset = rewriter.replaceOpWithNewOp<ResetOp>(
        alloc, alloc.getResult().getType(), sink.getQubit());
    rewriter.eraseOp(sink);

    analysis.moveUsersAfter(reset, rewriter);
  }

  LogicalResult matchAndRewrite(AllocOp op,
                                PatternRewriter& rewriter) const override {
    // Find all `SinkOp` operations in the current block and check
    // if any of them are disjoint from the qubit being allocated, indicating
    // potential for reuse.

    const auto analysis =
        ReuseAnalysis::analyze(op, effectFreeFunctions_, symbols_);
    if (!analysis) {
      return failure();
    }

    auto sinks = op->getBlock()->getOps<SinkOp>();
    // We search `reverse(sinks)` rather than `sinks` because this tends
    // to give more readable results.
    auto reversedSinks = llvm::reverse(sinks);
    const auto reusableSink = llvm::find_if(
        reversedSinks, [&](SinkOp sink) { return analysis->canReuse(sink); });

    if (reusableSink == reversedSinks.end()) {
      return failure();
    }

    rewriteForReuse(op, *reusableSink, *analysis, rewriter);
    return success();
  }

private:
  const DenseSet<Operation*>& effectFreeFunctions_;
  SymbolTableCollection& symbols_;
};

} // namespace

LogicalResult
visitPrivateHelpers(const CallGraph& graph,
                    function_ref<LogicalResult(func::FuncOp)> visit) {
  for (auto scc = llvm::scc_begin(&graph); !scc.isAtEnd(); ++scc) {
    auto* node = scc->front();
    if (scc.hasCycle() || node->isExternal()) {
      continue;
    }
    auto function =
        dyn_cast<func::FuncOp>(node->getCallableRegion()->getParentOp());
    if (function && function.isPrivate() && function.getBody().hasOneBlock() &&
        isa<func::ReturnOp>(function.front().getTerminator()) &&
        failed(visit(function))) {
      return failure();
    }
  }
  return success();
}

// A helper returns its quantum arguments positionally. Exclude additional
// quantum results (escaping storage) and register arguments (unknown slots).
CircuitKind classifyCircuit(func::FuncOp function,
                            const DenseSet<StringAttr>& storageFree,
                            bool allowRegisters) {
  auto isRegister = [](Type type) {
    return isLinearQubitType(type) && !isa<QubitType>(type);
  };
  if (!function.getBody().hasOneBlock() ||
      !isa<func::ReturnOp>(function.front().getTerminator()) ||
      llvm::any_of(function.getArgumentTypes(), isRegister) ||
      llvm::any_of(function.getResultTypes(), isRegister) ||
      llvm::count_if(function.getArgumentTypes(), isLinearQubitType) !=
          llvm::count_if(function.getResultTypes(), isLinearQubitType)) {
    return CircuitKind::Unsupported;
  }
  auto isGate = [](Operation& gate) {
    return isa<UnitaryOpInterface>(gate) && !isa<BarrierOp, CallOp>(gate) &&
           isPure(&gate);
  };
  auto kind = CircuitKind::StorageFree;
  for (auto& op : function.front().without_terminator()) {
    // Fixed gates with a named inverse are pure by construction.
    if (getFixedGateInverseType(&op)) {
      continue;
    }
    if (isa<AllocOp>(op)) {
      kind = CircuitKind::LocalStorage;
    } else if (auto call = dyn_cast<func::CallOp>(op)) {
      if (!storageFree.contains(call.getCalleeAttr().getRootReference())) {
        return CircuitKind::Unsupported;
      }
    } else if (auto alloc = dyn_cast<qtensor::AllocOp>(op)) {
      if (!allowRegisters || !alloc.getResult().getType().hasStaticShape()) {
        return CircuitKind::Unsupported;
      }
      kind = CircuitKind::LocalStorage;
    } else if (auto extract = dyn_cast<qtensor::ExtractOp>(op)) {
      if (!getConstantIntValue(extract.getIndex())) {
        return CircuitKind::Unsupported;
      }
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
      if (!getConstantIntValue(insert.getIndex())) {
        return CircuitKind::Unsupported;
      }
    } else if (allowRegisters && (isa<cbit::AllocOp, cbit::StoreOp>(op) ||
                                  (isa<arith::XOrIOp, arith::AndIOp>(op) &&
                                   op.getResult(0).getType().isInteger(1)))) {
      // Stores can be delayed in source order because there are no reads.
      continue;
    } else if (auto branch = dyn_cast<IfOp>(op)) {
      // Schedule a conditional gate as one operation. All its qubits must
      // enter and leave through scalar operands and results.
      if (!allowRegisters || !branch.getClassicalResults().empty() ||
          llvm::any_of(branch.getQubits().getTypes(), isRegister) ||
          !llvm::all_of(branch.thenBlock()->without_terminator(), isGate) ||
          !llvm::all_of(branch.elseBlock()->without_terminator(), isGate)) {
        return CircuitKind::Unsupported;
      }
    } else if (!isa<SinkOp, qtensor::DeallocOp, MeasureOp, ResetOp,
                    arith::ConstantOp>(op) &&
               !isGate(op)) {
      return CircuitKind::Unsupported;
    }
  }
  return kind;
}

// Every register here is local and accessed at constant indices.
static void scalarizeRegister(qtensor::AllocOp alloc, bool preserveOrder) {
  llvm::SmallMapVector<int64_t, Value, 4> slots;
  auto tensor = alloc.getResult();
  // For exchange, allocation order defines the program wires. Only fully
  // accessed registers take this path. Reuse allocates sparse slots on demand.
  if (preserveOrder) {
    OpBuilder builder(alloc);
    const auto size = tensor.getType().getDimSize(0);
    for (int64_t index = 0; index < size; ++index) {
      slots[index] = AllocOp::create(builder, alloc.getLoc());
    }
  }
  while (true) {
    auto* user = *tensor.user_begin();
    OpBuilder builder(user);
    if (auto extract = dyn_cast<qtensor::ExtractOp>(user)) {
      auto& slot = slots[*getConstantIntValue(extract.getIndex())];
      if (!slot) {
        slot = AllocOp::create(builder, alloc.getLoc());
      }
      extract.getResult().replaceAllUsesWith(slot);
      slot = {};
      extract.getOutTensor().replaceAllUsesWith(tensor);
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(user)) {
      slots[*getConstantIntValue(insert.getIndex())] = insert.getScalar();
      insert.getResult().replaceAllUsesWith(tensor);
    } else {
      assert(isa<qtensor::DeallocOp>(user));
      for (auto [index, slot] : slots) {
        if (slot) {
          SinkOp::create(builder, user->getLoc(), slot);
        }
      }
      user->erase();
      break;
    }
    user->erase();
  }
  alloc.erase();
}

/// Keep sparse, dynamically indexed and loop-carried registers intact.
static bool canScalarize(qtensor::AllocOp alloc) {
  auto tensor = alloc.getResult();
  if (!tensor.getType().hasStaticShape()) {
    return false;
  }
  llvm::SmallDenseSet<int64_t> slots;
  while (tensor.hasOneUse()) {
    auto* user = *tensor.user_begin();
    if (user->getBlock() != alloc->getBlock()) {
      return false;
    }
    if (auto extract = dyn_cast<qtensor::ExtractOp>(user)) {
      auto index = getConstantIntValue(extract.getIndex());
      if (!index) {
        return false;
      }
      slots.insert(*index);
      tensor = extract.getOutTensor();
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(user)) {
      if (!getConstantIntValue(insert.getIndex())) {
        return false;
      }
      tensor = insert.getResult();
    } else {
      return isa<qtensor::DeallocOp>(user) &&
             std::cmp_equal(slots.size(), tensor.getType().getDimSize(0));
    }
  }
  return false;
}

void scalarizeLocalRegisters(ModuleOp moduleOp) {
  if (mqt::preservesProgramQubits(moduleOp) ||
      moduleOp->hasAttr(mqt::kLayoutAttr)) {
    return;
  }
  SmallVector<qtensor::AllocOp> registers;
  moduleOp.walk([&](qtensor::AllocOp alloc) {
    if (canScalarize(alloc)) {
      registers.push_back(alloc);
    }
  });
  for (auto alloc : registers) {
    scalarizeRegister(alloc, /*preserveOrder=*/true);
  }
}

static bool isFresh(Value value) {
  // Intermediate extractions have already been forwarded.
  return isa_and_nonnull<AllocOp, ResetOp, qtensor::ExtractOp>(
      value.getDefiningOp());
}

// Remove uses that would unnecessarily extend a fresh qubit's lifetime.
// A controlled phase must fix |0> exactly, including its phase.
static bool fixesFreshQubit(Operation& op) {
  auto fixesZero = [](Operation& gate) {
    return isa<ZOp, SOp, SdgOp, TOp, TdgOp, POp>(gate);
  };
  if (auto ctrl = dyn_cast<CtrlOp>(op)) {
    return llvm::any_of(ctrl.getControlsIn(), isFresh) ||
           (ctrl.getNumTargets() == 1 && isFresh(ctrl.getTargetsIn().front()) &&
            llvm::all_of(ctrl.getBody()->without_terminator(), fixesZero));
  }
  if (isa<XOp>(op)) {
    auto h = op.getOperand(0).getDefiningOp<HOp>();
    return h && isFresh(h.getOperand());
  }
  return (fixesZero(op) || isa<ResetOp>(op)) && isFresh(op.getOperand(0));
}

namespace {
struct ScheduledOp {
  explicit ScheduledOp(Operation* operation) : op(operation) {}
  Operation* op;
  size_t pending = 0;
  SmallVector<size_t, 1> users;
  int64_t starts = 0;
  int64_t ends = 0;
};

// Count live slots under each schedule. A qubit starts at its first gate
// and is available for reuse immediately after its last gate.
struct Width {
  int64_t live = 0;
  int64_t peak = 0;

  void visit(const ScheduledOp& item) {
    live += item.starts;
    peak = std::max(peak, live);
    live -= item.ends;
  }
};

} // namespace

static bool startsLifetime(Value input) {
  return isa_and_nonnull<AllocOp, qtensor::ExtractOp>(input.getDefiningOp());
}

static bool endsLifetime(Value output) {
  return isa<QubitType>(output.getType()) &&
         isa<SinkOp, qtensor::InsertOp>(*output.user_begin());
}

static SmallVector<Operation*> schedule(Block& block) {
  SmallVector<ScheduledOp> operations;
  operations.reserve(block.getOperations().size());
  Width original;
  const int64_t arguments =
      llvm::count_if(block.getArgumentTypes(), isLinearQubitType);
  int64_t minimum = 0;
  for (auto& op : block.without_terminator()) {
    if (isa<arith::ConstantOp, cbit::AllocOp, cbit::StoreOp, AllocOp, SinkOp,
            qtensor::AllocOp, qtensor::ExtractOp, qtensor::InsertOp,
            qtensor::DeallocOp>(op)) {
      continue;
    }
    auto& item = operations.emplace_back(&op);
    const int64_t inputs = llvm::count_if(
        op.getOperandTypes(), [](Type type) { return isa<QubitType>(type); });
    item.starts = llvm::count_if(op.getOperands(), startsLifetime);
    item.ends = llvm::count_if(op.getResults(), endsLifetime);
    original.visit(item);
    minimum = std::max({minimum, item.starts, inputs - arguments});
  }

  // All inputs to one operation must be live together.
  auto sourceOrder = [&] {
    return llvm::map_to_vector(operations,
                               [](const ScheduledOp& item) { return item.op; });
  };
  if (original.peak == minimum) {
    return sourceOrder();
  }
  DenseMap<Operation*, size_t> index;
  index.reserve(operations.size());
  for (auto [i, item] : llvm::enumerate(operations)) {
    index.try_emplace(item.op, i);
  }

  // The only classical writes are deferred to the end of the circuit.
  // Include SSA uses captured by conditional gates and modifiers.
  for (auto& item : operations) {
    for (auto* user : item.op->getUsers()) {
      if (user->getBlock() != &block) {
        user = block.findAncestorOpInBlock(*user);
      }
      auto it = index.find(user);
      if (it != index.end()) {
        item.users.push_back(it->second);
        ++operations[it->second].pending;
      }
    }
  }

  // Prefer ending lifetimes, then avoid opening new ones. Break ties in
  // source order so the result is independent of pointer allocation.
  auto priority = [&](size_t i) {
    const auto& item = operations[i];
    return std::tuple{item.starts - item.ends, item.starts, i};
  };
  auto later = [&](size_t a, size_t b) { return priority(a) > priority(b); };
  std::priority_queue<size_t, SmallVector<size_t>, decltype(later)> ready(
      later);
  for (auto [i, item] : llvm::enumerate(operations)) {
    if (item.pending == 0) {
      ready.push(i);
    }
  }
  Width scheduled;
  SmallVector<Operation*> order;
  order.reserve(operations.size());
  while (!ready.empty()) {
    auto& item = operations[ready.top()];
    ready.pop();
    order.push_back(item.op);
    scheduled.visit(item);
    if (scheduled.peak >= original.peak) {
      return sourceOrder();
    }
    for (auto user : item.users) {
      if (--operations[user].pending == 0) {
        ready.push(user);
      }
    }
  }
  assert(order.size() == operations.size());
  return order;
}

// Follow positional quantum results through gates and storage-free calls.
static Value wireSource(Value value) {
  while (auto result = dyn_cast<OpResult>(value)) {
    auto* op = result.getOwner();
    if (op->getNumOperands() == 1 &&
        isa<QubitType>(op->getOperand(0).getType())) {
      value = op->getOperand(0);
    } else if (auto wire = dyn_cast<WireOpInterface>(op)) {
      value = wire.getInputForOutput(value);
    } else if (auto call = dyn_cast<func::CallOp>(op)) {
      value = getCorrespondingQuantumValue(
          call.getResults(), call.getOperands(), result.getResultNumber());
    } else {
      break;
    }
  }
  return value;
}

namespace {
struct Slot {
  Value first;
  Value current;
  qtensor::InsertOp last;
};
struct Register {
  qtensor::AllocOp alloc;
  qtensor::DeallocOp release;
  llvm::SmallMapVector<int64_t, Slot, 4> slots;
};
} // namespace

// Prove every return before forwarding any intermediate insert/extract pair.
static bool prepareRegisters(Block& block,
                             SmallVectorImpl<Register>& registers) {
  SmallVector<std::pair<qtensor::ExtractOp, qtensor::InsertOp>> forwards;
  for (auto alloc : block.getOps<qtensor::AllocOp>()) {
    auto& reg = registers.emplace_back();
    reg.alloc = alloc;
    WireIterator cursor(alloc.getResult());
    while (!isa<qtensor::DeallocOp>(*++cursor)) {
      if (auto extract = dyn_cast<qtensor::ExtractOp>(*cursor)) {
        auto& slot = reg.slots[*getConstantIntValue(extract.getIndex())];
        if (slot.last) {
          forwards.push_back({extract, slot.last});
          slot.last = {};
        } else {
          slot.first = extract.getResult();
        }
        slot.current = extract.getResult();
      } else {
        auto insert = cast<qtensor::InsertOp>(*cursor);
        auto& slot = reg.slots[*getConstantIntValue(insert.getIndex())];
        if (!slot.current || slot.last ||
            wireSource(insert.getScalar()) != slot.current) {
          return false;
        }
        slot.last = insert;
      }
    }
    reg.release = cast<qtensor::DeallocOp>(*cursor);
    for (auto slot : llvm::make_second_range(reg.slots)) {
      if (!slot.last && slot.first == slot.current) {
        return false;
      }
    }
  }
  for (auto [extract, insert] : llvm::reverse(forwards)) {
    extract.getResult().replaceAllUsesWith(insert.getScalar());
    extract.getOutTensor().replaceAllUsesWith(extract.getTensor());
    insert.getResult().replaceAllUsesWith(insert.getDest());
    extract.erase();
    insert.erase();
  }
  // Keep complete registers. Sparse accesses and reborrows ending at
  // scalar sinks need only the individual wires.
  llvm::erase_if(registers, [](Register& reg) {
    if (!std::cmp_equal(reg.slots.size(), reg.alloc.getType().getDimSize(0)) ||
        llvm::any_of(llvm::make_second_range(reg.slots),
                     [](Slot slot) { return !slot.last; })) {
      scalarizeRegister(reg.alloc, /*preserveOrder=*/false);
      return true;
    }
    return false;
  });
  return true;
}

static void compactRegister(Register& reg) {
  auto alloc = reg.alloc;
  reg.slots.remove_if([](auto entry) {
    auto slot = entry.second;
    return slot.first.use_empty() || slot.first == slot.last.getScalar();
  });
  if (!reg.slots.empty()) {
    auto loc = alloc.getLoc();
    OpBuilder start(alloc);
    OpBuilder finish(alloc->getBlock()->getTerminator());
    auto size = arith::ConstantIndexOp::create(
        start, loc, static_cast<int64_t>(reg.slots.size()));
    auto storage = qtensor::AllocOp::create(start, loc, size);
    storage->setDiscardableAttrs(alloc->getDiscardableAttrDictionary());
    mqt::remapRegisterViews(storage, [&](int64_t slot) -> int64_t {
      auto* it = reg.slots.find(slot);
      return it == reg.slots.end() ? -1 : it - reg.slots.begin();
    });
    storage->removeAttr(mqt::kSourceQubitIndicesAttr);
    auto tensor = storage.getResult();
    SmallVector<std::pair<Value, Value>> returns;
    for (auto slot : llvm::make_second_range(reg.slots)) {
      auto index = arith::ConstantIndexOp::create(
          start, loc, static_cast<int64_t>(returns.size()));
      auto extract = qtensor::ExtractOp::create(start, loc, tensor, index);
      slot.first.replaceAllUsesWith(extract.getResult());
      tensor = extract.getOutTensor();
      returns.emplace_back(index, slot.last.getScalar());
    }
    for (auto [index, value] : returns) {
      tensor = qtensor::InsertOp::create(finish, loc, value, tensor, index)
                   .getResult();
    }
    qtensor::DeallocOp::create(finish, loc, tensor);
  }
  WireIterator cursor(reg.release.getTensor());
  reg.release.erase();
  while (*cursor != alloc) {
    auto* op = *cursor;
    --cursor;
    op->erase();
  }
  alloc.erase();
}

void scheduleReuse(Block& block) {
  SmallVector<Register, 2> registers;
  if (!prepareRegisters(block, registers)) {
    return;
  }
  DenseMap<Operation*, Value> sources;
  for (auto& op : llvm::make_early_inc_range(block.without_terminator())) {
    if (auto sink = dyn_cast<SinkOp>(op)) {
      if (auto alloc = sink.getQubit().getDefiningOp<AllocOp>()) {
        sink.erase();
        alloc.erase();
      } else if (!registers.empty()) {
        sources.try_emplace(sink, wireSource(sink.getQubit()));
      }
    } else if (fixesFreshQubit(op)) {
      op.replaceAllUsesWith(op.getOperands().take_front(op.getNumResults()));
      op.erase();
    } else if (op.getNumOperands() == 1) {
      // An inverse pair on a fresh wire can hide a disabled control.
      auto* first = op.getOperand(0).getDefiningOp();
      if (first != nullptr && first->getNumOperands() == 1 &&
          isFresh(first->getOperand(0)) &&
          getFixedGateInverseType(first) == op.getName().getTypeID()) {
        op.getResult(0).replaceAllUsesWith(first->getOperand(0));
        op.erase();
        first->erase();
      }
    }
  }
  if (registers.empty() && !llvm::hasNItemsOrMore(block.getOps<AllocOp>(), 2)) {
    return;
  }

  for (auto& reg : registers) {
    for (auto slot : llvm::make_second_range(reg.slots)) {
      sources.try_emplace(slot.last, slot.first);
    }
  }
  SmallVector<Value> free;
  size_t next = 0;
  auto* ret = block.getTerminator();
  OpBuilder builder(ret);
  for (auto* op : schedule(block)) {
    for (Value input : op->getOperands()) {
      if (!startsLifetime(input)) {
        continue;
      }
      auto* alloc = input.getDefiningOp();
      if (next == free.size()) {
        if (registers.empty()) {
          alloc->moveBefore(ret);
        }
        continue;
      }
      // Use the oldest available slot first to spread resets across a register.
      auto previous = registers.empty() ? free.pop_back_val() : free[next++];
      auto* release = *previous.user_begin();
      auto reset =
          ResetOp::create(builder, alloc->getLoc(), input.getType(), previous);
      input.replaceAllUsesWith(reset.getResult());
      if (registers.empty()) {
        release->erase();
        alloc->erase();
      } else {
        // The last lifetime owns the storage. Redirect the first use of
        // the entire chain to its slot, leaving the old slot unused.
        auto source = sources.at(release);
        source.replaceAllUsesWith(input);
        if (isa<SinkOp>(release)) {
          release->erase();
          source.getDefiningOp()->erase();
        }
      }
    }
    op->moveBefore(ret);
    for (auto output : op->getResults()) {
      if (endsLifetime(output)) {
        free.push_back(output);
      }
    }
  }
  // No operation in a classified circuit reads a classical register.
  for (auto store : llvm::to_vector(block.getOps<cbit::StoreOp>())) {
    store->moveBefore(ret);
  }
  for (auto value : llvm::drop_begin(free, next)) {
    if (auto sink = dyn_cast<SinkOp>(*value.user_begin())) {
      sink->moveBefore(ret);
    }
  }
  for (auto& reg : registers) {
    compactRegister(reg);
  }
  for (auto index :
       llvm::make_early_inc_range(block.getOps<arith::ConstantIndexOp>())) {
    if (index->use_empty()) {
      index.erase();
    }
  }
}

namespace {
struct ReuseQubits final : impl::ReuseQubitsBase<ReuseQubits> {
  using ReuseQubitsBase::ReuseQubitsBase;

protected:
  void runOnOperation() override {
    auto op = getOperation();
    // A recorded layout needs a distinct identity for every input qubit.
    if (mqt::preservesProgramQubits(op) || op->hasAttr(mqt::kLayoutAttr) ||
        op->hasAttr(mqt::kSourceQubitCountAttr)) {
      markAllAnalysesPreserved();
      return;
    }
    auto* ctx = &getContext();

    SymbolTableCollection symbols;
    DenseSet<Operation*> effectFreeFunctions;
    DenseSet<StringAttr> storageFree;
    auto summarize = [&](func::FuncOp function) {
      if (mqt::isUnitaryFunction(function)) {
        if (llvm::all_of(function.front(), [&](Operation& nested) {
              return isEffectFreeForReuse(&nested, effectFreeFunctions,
                                          symbols);
            })) {
          effectFreeFunctions.insert(function);
        }
      } else if (function->getParentOp() == op &&
                 classifyCircuit(function, storageFree,
                                 /*allowRegisters=*/false) ==
                     CircuitKind::StorageFree) {
        storageFree.insert(function.getSymNameAttr());
        dropForwardedQubits(function, getAnalysisManager());
      }
      return success();
    };
    if (failed(visitPrivateHelpers(getAnalysis<CallGraph>(), summarize))) {
      return signalPassFailure();
    }

    RewritePatternSet patterns(ctx);
    patterns.add<ReuseQubitsPattern>(ctx, effectFreeFunctions, symbols);
    const FrozenRewritePatternSet frozenPatterns(std::move(patterns));
    // Names in nested modules resolve against a different symbol table.
    const DenseSet<StringAttr> noCalls;
    auto result = op.walk<WalkOrder::PreOrder>([&](func::FuncOp function) {
      if (mqt::isUnitaryFunction(function) || function.isExternal()) {
        return WalkResult::skip();
      }
      const auto& callees =
          function->getParentOp() == op ? storageFree : noCalls;
      if (!callees.contains(function.getSymNameAttr()) &&
          classifyCircuit(function, callees, /*allowRegisters=*/true) ==
              CircuitKind::LocalStorage) {
        scheduleReuse(function.front());
        return WalkResult::skip();
      }
      // Rewrite nested functions separately, without folding their helpers
      // through an enclosing function's greedy driver.
      if (function
              .walk([&](func::FuncOp nested) {
                return nested == function ? WalkResult::advance()
                                          : WalkResult::interrupt();
              })
              .wasInterrupted()) {
        return WalkResult::advance();
      }
      if (failed(applyPatternsGreedily(function, frozenPatterns,
                                       mqt::localRewriteConfig()))) {
        return WalkResult::interrupt();
      }
      return WalkResult::skip();
    });
    if (result.wasInterrupted()) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::qco
