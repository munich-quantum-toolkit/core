/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/Sorting.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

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
#include "llvm/ADT/STLExtras.h"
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

/// Check an operation's own effects; recursive containers also need their
/// bodies.
static bool hasNoLocalEffects(Operation* op) {
  if (auto effects = dyn_cast<MemoryEffectOpInterface>(op)) {
    return effects.hasNoEffect();
  }
  return op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
}

/// Summarize each helper once, completing callers only after all callees.
///
/// Unknown targets and cycles never become proven effect-free.
static DenseSet<Operation*>
collectEffectFreeFunctions(ModuleOp moduleOp, SymbolTableCollection& symbols) {
  DenseMap<Operation*, size_t> pending;
  DenseMap<Operation*, SmallVector<Operation*>> callers;
  DenseSet<Operation*> blocked;
  moduleOp.walk([&](func::FuncOp function) {
    if (mqt::isUnitaryFunction(function) && !function.isExternal()) {
      pending.try_emplace(function, 0);
    }
  });
  for (auto& [function, count] : pending) {
    function->walk([&](Operation* op) {
      if (op == function) {
        return;
      }
      if (auto call = dyn_cast<CallOp>(op)) {
        auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        if (!callee || !pending.contains(callee)) {
          blocked.insert(function);
          return;
        }
        ++count;
        callers[callee].push_back(function);
      } else if (!hasNoLocalEffects(op)) {
        blocked.insert(function);
      }
    });
  }
  SmallVector<Operation*> ready;
  for (auto [function, count] : pending) {
    if (count == 0 && !blocked.contains(function)) {
      ready.push_back(function);
    }
  }
  DenseSet<Operation*> effectFree;
  while (!ready.empty()) {
    auto* function = ready.pop_back_val();
    effectFree.insert(function);
    for (auto* caller : callers[function]) {
      if (--pending[caller] == 0 && !blocked.contains(caller)) {
        ready.push_back(caller);
      }
    }
  }
  return effectFree;
}

static bool
isEffectFreeForReuse(Operation* root,
                     const DenseSet<Operation*>& effectFreeFunctions,
                     SymbolTableCollection& symbols) {
  SmallVector<Operation*> worklist{root};
  while (!worklist.empty()) {
    auto* op = worklist.pop_back_val();
    if (auto call = dyn_cast<CallOp>(op)) {
      auto callee = symbols.lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (!callee || !effectFreeFunctions.contains(callee)) {
        return false;
      }
    } else if (!hasNoLocalEffects(op)) {
      return false;
    }
    if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()) {
      for (auto& region : op->getRegions()) {
        for (auto& block : region) {
          for (auto& nested : block) {
            worklist.push_back(&nested);
          }
        }
      }
    }
  }
  return true;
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

// Restrict scheduling to local wires. Keep calls, buffers with dynamic
// accesses, barriers, and operations with observable effects on the general
// path.
static bool canSchedule(func::FuncOp function) {
  if (!function.getBody().hasOneBlock() ||
      llvm::any_of(function.getArgumentTypes(), isLinearQubitType) ||
      llvm::any_of(function.getResultTypes(), isLinearQubitType) ||
      !isa<func::ReturnOp>(function.front().getTerminator())) {
    return false;
  }
  bool hasStorage = false;
  for (auto& op : function.front().without_terminator()) {
    if (isa<AllocOp, SinkOp, qtensor::DeallocOp>(op)) {
      hasStorage |= isa<AllocOp>(op);
    } else if (auto alloc = dyn_cast<qtensor::AllocOp>(op)) {
      if (!alloc.getResult().getType().hasStaticShape()) {
        return false;
      }
      hasStorage = true;
    } else if (auto extract = dyn_cast<qtensor::ExtractOp>(op)) {
      if (!getConstantIntValue(extract.getIndex())) {
        return false;
      }
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(op)) {
      if (!getConstantIntValue(insert.getIndex())) {
        return false;
      }
    } else if (!isa<MeasureOp, ResetOp, arith::ConstantOp>(op) &&
               (!isa<UnitaryOpInterface>(op) || isa<BarrierOp, CallOp>(op) ||
                !isPure(&op))) {
      return false;
    }
  }
  return hasStorage;
}

// Every register here is local and accessed at constant indices. Keep only
// slots that are actually touched, including those borrowed more than once.
static void scalarizeRegisters(Block& block) {
  for (auto alloc :
       llvm::make_early_inc_range(block.getOps<qtensor::AllocOp>())) {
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
}

static bool isFresh(Value value) {
  return isa_and_nonnull<AllocOp, ResetOp>(value.getDefiningOp());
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
  return fixesZero(op) && isFresh(op.getOperand(0));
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

} // namespace

static SmallVector<Operation*> schedule(Block& block) {
  SmallVector<ScheduledOp> operations;
  DenseMap<Operation*, size_t> index;
  Width original;
  for (auto& op : block.without_terminator()) {
    if (isa<AllocOp, SinkOp>(op)) {
      continue;
    }
    index.try_emplace(&op, operations.size());
    auto& item = operations.emplace_back(&op);
    item.starts = llvm::count_if(item.op->getOperands(), [](Value v) {
      return v.getDefiningOp<AllocOp>() != nullptr;
    });
    item.ends = llvm::count_if(item.op->getResults(), [](Value v) {
      return isa<QubitType>(v.getType()) && isa<SinkOp>(*v.user_begin());
    });
    original.visit(item);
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
    for (auto [i, item] : llvm::enumerate(operations)) {
      order[i] = item.op;
    }
  }

  return order;
}

static void scheduleReuse(Block& block) {
  scalarizeRegisters(block);
  for (auto& op : llvm::make_early_inc_range(block.without_terminator())) {
    if (auto sink = dyn_cast<SinkOp>(op)) {
      if (auto alloc = sink.getQubit().getDefiningOp<AllocOp>()) {
        sink.erase();
        alloc.erase();
      }
    } else if (fixesFreshQubit(op)) {
      op.replaceAllUsesWith(op.getOperands().take_front(op.getNumResults()));
      op.erase();
    }
  }

  SmallVector<SinkOp> free;
  auto* ret = block.getTerminator();
  OpBuilder builder(ret);
  for (auto* op : schedule(block)) {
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
    if (mqt::preservesProgramQubits(op)) {
      markAllAnalysesPreserved();
      return;
    }
    auto* ctx = &getContext();

    SymbolTableCollection symbols;
    const auto effectFreeFunctions = collectEffectFreeFunctions(op, symbols);

    // Keep summarized helper bodies unchanged for this pass invocation.
    RewritePatternSet patterns(ctx);
    patterns.add<ReuseQubitsPattern>(ctx, effectFreeFunctions, symbols);
    const FrozenRewritePatternSet frozenPatterns(std::move(patterns));
    auto result = op.walk<WalkOrder::PreOrder>([&](func::FuncOp function) {
      if ((onlyPrivate && !function.isPrivate()) ||
          mqt::isUnitaryFunction(function) || function.isExternal()) {
        return WalkResult::skip();
      }
      if (canSchedule(function)) {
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
      if (failed(applyPatternsGreedily(function, frozenPatterns))) {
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
