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
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QCO/Utils/Sorting.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Dialect/QTensor/Utils/TensorIterator.h"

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

#include "llvm/ADT/ArrayRef.h"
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
      // The local dependency graph orders register writes and tracks
      // inverted measurement results and combined controls through SSA.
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

// Every register here is local and accessed at constant indices. Keep only
// slots that are actually touched, including those borrowed more than once.
static void scalarizeRegister(qtensor::AllocOp alloc) {
  llvm::SmallMapVector<int64_t, Value, 4> slots;
  auto tensor = alloc.getResult();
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
    scalarizeRegister(alloc);
  }
}

static bool isFresh(Value value) {
  // A register reaches this check only after proving every slot is
  // extracted exactly once from a fresh allocation.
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

static void simplifyFreshQubits(Block& block) {
  for (auto& op : llvm::make_early_inc_range(block.without_terminator())) {
    if (fixesFreshQubit(op)) {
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
}

namespace {
struct ScheduledOp {
  explicit ScheduledOp(Operation* operation) : op(operation) {}
  Operation* op;
  size_t pending = 0;
  SmallVector<size_t, 2> users;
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

struct ReuseSchedule {
  SmallVector<Operation*> order;
  int64_t peak;
};
} // namespace

// For flat registers, each extracted slot acts as a scalar allocation
// and its matching insertion ends that wire's lifetime.
static ReuseSchedule schedule(Block& block) {
  SmallVector<ScheduledOp> operations;
  Width original;
  int64_t minimum = 0;
  for (auto& op : block.without_terminator()) {
    if (isa<AllocOp, SinkOp, qtensor::AllocOp, qtensor::ExtractOp,
            qtensor::InsertOp, qtensor::DeallocOp>(op)) {
      continue;
    }
    auto& item = operations.emplace_back(&op);
    item.starts = llvm::count_if(item.op->getOperands(), [](Value v) {
      return isa_and_nonnull<AllocOp, qtensor::ExtractOp>(v.getDefiningOp());
    });
    item.ends = llvm::count_if(item.op->getResults(), [](Value v) {
      return isa<QubitType>(v.getType()) &&
             isa<SinkOp, qtensor::InsertOp>(*v.user_begin());
    });
    original.visit(item);
    minimum = std::max(minimum, item.starts);
  }

  // All inputs to one operation must be live together.
  auto sourceOrder = [&] {
    return ReuseSchedule{
        .order = llvm::map_to_vector(
            operations, [](const ScheduledOp& item) { return item.op; }),
        .peak = original.peak,
    };
  };
  if (original.peak == minimum) {
    return sourceOrder();
  }
  DenseMap<Operation*, size_t> index;
  index.reserve(operations.size());
  for (auto [i, item] : llvm::enumerate(operations)) {
    index.try_emplace(item.op, i);
  }

  // Include classical SSA dependencies captured by modifier bodies.
  walkOperationDependencies(block, [&](Operation* from, Operation* to) {
    auto pred = index.find(from);
    auto succ = index.find(to);
    if (pred != index.end() && succ != index.end()) {
      operations[pred->second].users.push_back(succ->second);
      ++operations[succ->second].pending;
    }
  });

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
    for (auto user : item.users) {
      if (--operations[user].pending == 0) {
        ready.push(user);
      }
    }
  }
  assert(order.size() == operations.size());
  if (scheduled.peak >= original.peak) {
    return sourceOrder();
  }

  return {.order = std::move(order), .peak = scheduled.peak};
}

namespace {
struct RegisterSlot {
  Value owner;
  qtensor::ExtractOp source;
  qtensor::InsertOp insert;
};

struct RegisterLifetime {
  qtensor::AllocOp alloc;
  SmallVector<qtensor::ExtractOp> extracts;
  SmallVector<RegisterSlot> slots;
  qtensor::DeallocOp release;
};

using RegisterLifetimes = SmallVector<RegisterLifetime, 2>;
} // namespace

// The circuit classifier has already checked static sizes and constant
// indices. Require one extraction per slot and prove that every wire returns
// to the same slot before treating its last gate as the end of its lifetime.
// An empty list selects the scalar scheduler for mixed or repeated accesses.
// Leave a register with missing or mismatched returns intact.
static std::optional<RegisterLifetimes> findRegisterLifetimes(Block& block) {
  auto allocations = block.getOps<qtensor::AllocOp>();
  if (allocations.empty()) {
    return RegisterLifetimes{};
  }
  DenseMap<Value, Value> origins;
  if (failed(collectWireOrigins(block.getParentOp(), origins))) {
    return std::nullopt;
  }
  const auto origin = [&](Value value) {
    auto source = origins.lookup(value);
    return source ? source : value;
  };

  // Check every register before choosing scalar storage. An earlier sparse
  // register must not hide a missing or mismatched return in a later one.
  bool scalarize = !block.getOps<AllocOp>().empty();
  RegisterLifetimes registers;
  for (auto alloc : allocations) {
    auto& reg = registers.emplace_back();
    reg.alloc = alloc;
    qtensor::TensorIterator cursor(alloc.getResult());
    while (auto extract = dyn_cast<qtensor::ExtractOp>(*++cursor)) {
      reg.extracts.push_back(extract);
    }
    if (!std::cmp_equal(reg.extracts.size(), alloc.getType().getDimSize(0))) {
      scalarize = true;
    }
    if (!scalarize) {
      reg.slots.resize(reg.extracts.size());
    }

    size_t returned = 0;
    while (auto insert = dyn_cast<qtensor::InsertOp>(*cursor)) {
      auto extract =
          origin(insert.getScalar()).getDefiningOp<qtensor::ExtractOp>();
      auto index = getConstantIntValue(insert.getIndex());
      if (!extract || origin(extract.getTensor()) != alloc.getResult() ||
          getConstantIntValue(extract.getIndex()) != index) {
        return std::nullopt;
      }
      if (!scalarize) {
        reg.slots[static_cast<size_t>(*index)] = {
            .owner = alloc.getResult(),
            .source = extract,
            .insert = insert,
        };
      }
      ++returned;
      ++cursor;
    }
    reg.release = dyn_cast<qtensor::DeallocOp>(*cursor);
    if (!reg.release) {
      // Repeated accesses need the scalar scheduler's per-index state.
      scalarize = true;
    } else if (returned != reg.extracts.size()) {
      return std::nullopt;
    }
  }
  if (scalarize) {
    return RegisterLifetimes{};
  }
  return registers;
}

// A slot can serve a later register once its final scalar operation has run.
// The tensor insertions themselves may be delayed until the end of the block.
static bool reuseRegisterSlots(MutableArrayRef<RegisterLifetime> registers,
                               const ReuseSchedule& plan) {
  if (registers.size() == 1) {
    return std::cmp_equal(registers.front().slots.size(), plan.peak);
  }
  // Follow the same gate order as the scalar scheduler. A register may
  // already be in use when another register releases a slot it can borrow.
  DenseMap<Value, RegisterSlot*> endpoints;
  for (auto& reg : registers) {
    if (std::cmp_greater(reg.slots.size(), plan.peak)) {
      return false;
    }
    for (auto& slot : reg.slots) {
      if (slot.source.getResult() == slot.insert.getScalar()) {
        // The scalar path can drop untouched slots altogether.
        return false;
      }
      endpoints.try_emplace(slot.source.getResult(), &slot);
      endpoints.try_emplace(slot.insert.getScalar(), &slot);
    }
  }

  SmallVector<RegisterSlot*> available;
  SmallVector<std::pair<qtensor::InsertOp, qtensor::ExtractOp>> resets;
  // A physical wire may serve several registers, but only one slot in each.
  DenseSet<std::pair<Value, Value>> assigned;
  for (auto* op : plan.order) {
    for (Value input : op->getOperands()) {
      auto* slot = endpoints.lookup(input);
      if (slot == nullptr) {
        continue;
      }
      auto* previous = llvm::find_if(available, [&](RegisterSlot* candidate) {
        return !assigned.contains({slot->owner, candidate->source.getResult()});
      });
      if (previous != available.end()) {
        auto* from = *previous;
        *previous = available.back();
        available.pop_back();
        resets.emplace_back(from->insert, slot->source);
        slot->source = std::exchange(from->source, qtensor::ExtractOp{});
      }
      assigned.insert({slot->owner, slot->source.getResult()});
    }
    // Inputs and outputs of the same gate must remain distinct.
    for (Value result : op->getResults()) {
      if (auto* slot = endpoints.lookup(result)) {
        available.push_back(slot);
      }
    }
  }
  if (!std::cmp_equal(available.size(), plan.peak)) {
    return false;
  }
  if (resets.empty()) {
    return true;
  }

  auto* ret = registers.front().alloc->getBlock()->getTerminator();
  for (auto* op : plan.order) {
    op->moveBefore(ret);
  }
  for (auto [from, to] : resets) {
    OpBuilder builder(*to.getResult().user_begin());
    auto input = from.getScalar();
    auto reset = ResetOp::create(builder, to.getLoc(), input.getType(), input);
    to.getResult().replaceAllUsesWith(reset.getResult());
  }

  // Mapping needs a single extraction and insertion per physical slot.
  // Wire the first use to that extraction and return the final value once.
  OpBuilder start(registers.front().alloc);
  OpBuilder finish(ret);
  for (auto& reg : registers) {
    const auto width = llvm::count_if(reg.slots, [](const auto& slot) {
      return static_cast<bool>(slot.source);
    });
    if (width == 0) {
      continue;
    }
    auto loc = reg.alloc.getLoc();
    auto size = arith::ConstantIndexOp::create(start, loc, width);
    auto storage = qtensor::AllocOp::create(start, loc, size);
    storage->setDiscardableAttrs(reg.alloc->getDiscardableAttrDictionary());
    storage->removeAttr(mqt::kSourceQubitIndicesAttr);
    auto tensor = storage.getResult();
    SmallVector<std::pair<Value, Value>> returns;
    for (auto& slot : reg.slots) {
      if (!slot.source) {
        continue;
      }
      auto index = arith::ConstantIndexOp::create(
          start, loc, static_cast<int64_t>(returns.size()));
      auto extract = qtensor::ExtractOp::create(start, loc, tensor, index);
      slot.source.getResult().replaceAllUsesWith(extract.getResult());
      tensor = extract.getOutTensor();
      returns.emplace_back(index, slot.insert.getScalar());
    }
    for (auto [index, value] : returns) {
      tensor = qtensor::InsertOp::create(finish, loc, value, tensor, index)
                   .getResult();
    }
    qtensor::DeallocOp::create(finish, loc, tensor);
  }
  for (auto& reg : registers) {
    reg.release.erase();
    for (auto& slot : reg.slots) {
      slot.insert.getResult().replaceAllUsesWith(slot.insert.getDest());
      slot.insert.erase();
    }
    for (auto extract : llvm::reverse(reg.extracts)) {
      extract.erase();
    }
    reg.alloc.erase();
  }
  return true;
}

void scheduleReuse(Block& block) {
  auto lifetimes = findRegisterLifetimes(block);
  if (!lifetimes) {
    return;
  }
  auto& registers = *lifetimes;
  if (registers.empty()) {
    for (auto alloc :
         llvm::make_early_inc_range(block.getOps<qtensor::AllocOp>())) {
      scalarizeRegister(alloc);
    }
  }

  // A disabled control can hide a narrower scalar schedule.
  simplifyFreshQubits(block);
  // An untouched slot has no scheduled gate. Drop its allocation once the
  // decision to use scalar storage has been made.
  auto dropUnused = [&] {
    for (auto sink : llvm::make_early_inc_range(block.getOps<SinkOp>())) {
      if (auto alloc = sink.getQubit().getDefiningOp<AllocOp>()) {
        sink.erase();
        alloc.erase();
      }
    }
  };
  if (registers.empty()) {
    dropUnused();
    if (!llvm::hasNItemsOrMore(block.getOps<AllocOp>(), 2)) {
      return;
    }
  }
  auto plan = schedule(block);
  if (!registers.empty()) {
    if (reuseRegisterSlots(registers, plan)) {
      return;
    }
    // Scalarization replaces only the slot boundaries. The scheduled gates
    // and their dependencies are unchanged.
    for (auto& reg : registers) {
      scalarizeRegister(reg.alloc);
    }
    dropUnused();
  }

  SmallVector<SinkOp> free;
  auto* ret = block.getTerminator();
  OpBuilder builder(ret);
  for (auto* op : plan.order) {
    for (Value input : op->getOperands()) {
      auto alloc = input.getDefiningOp<AllocOp>();
      if (!alloc) {
        continue;
      }
      if (free.empty()) {
        alloc->moveBefore(ret);
      } else {
        auto sink = free.pop_back_val();
        auto reset = ResetOp::create(builder, alloc.getLoc(), input.getType(),
                                     sink.getQubit());
        input.replaceAllUsesWith(reset.getResult());
        sink.erase();
        alloc.erase();
      }
    }
    op->moveBefore(ret);
    for (auto output : op->getResults()) {
      if (isa<QubitType>(output.getType())) {
        if (auto sink = dyn_cast<SinkOp>(*output.user_begin())) {
          free.push_back(sink);
        }
      }
    }
  }
  for (auto sink : free) {
    sink->moveBefore(ret);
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
      // Structured regions keep one block; region DCE would only walk the IR.
      if (failed(applyPatternsGreedily(
              function, frozenPatterns,
              GreedyRewriteConfig{}.setRegionSimplificationLevel(
                  GreedySimplifyRegionLevel::Disabled)))) {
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
