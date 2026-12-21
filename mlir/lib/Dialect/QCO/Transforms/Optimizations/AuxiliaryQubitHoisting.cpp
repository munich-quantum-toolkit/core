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
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/DirectCallUtils.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h" // IWYU pragma: keep
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "QubitReuse.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_AUXILIARYQUBITHOISTING
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {
using ScratchScope = std::pair<AllocOp, SinkOp>;
} // namespace

// A call or nested allocation may need additional qubits. Hoisting keeps
// every scratch slot live there, so all slots must already be in use.
static bool mayAllocate(Operation& op) {
  if (op.getNumRegions() == 0) {
    return isa<qtensor::AllocOp, CallOpInterface>(op) &&
           !isa<UnitaryOpInterface>(op);
  }
  return op
      .walk<WalkOrder::PreOrder>([](Operation* nested) {
        if (isa<UnitaryOpInterface>(nested)) {
          return WalkResult::skip();
        }
        return isa<AllocOp, qtensor::AllocOp, CallOpInterface>(nested)
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
}

// Assign successive lifetimes to the same slot. Plan the entire block before
// changing it so that peak and call-site bounds also hold on a failed match.
static bool planScratch(Block& entry, SmallVectorImpl<ScratchScope>& scopes,
                        size_t limit) {
  SmallVector<ScratchScope> slots;
  SmallVector<size_t> available;
  llvm::SmallDenseMap<SinkOp, size_t, 4> releases;
  SmallVector<std::pair<SinkOp, AllocOp>> reuse;
  releases.reserve(scopes.size());
  auto* next = scopes.begin();
  for (auto& op : entry) {
    if (auto alloc = dyn_cast<AllocOp>(op)) {
      auto sink = (next++)->second;
      auto index = slots.size();
      if (available.empty()) {
        if (index == limit) {
          return false;
        }
        slots.emplace_back(alloc, sink);
      } else {
        index = available.pop_back_val();
        reuse.emplace_back(slots[index].second, alloc);
        slots[index].second = sink;
      }
      releases.try_emplace(sink, index);
    } else if (auto sink = dyn_cast<SinkOp>(op)) {
      if (auto it = releases.find(sink); it != releases.end()) {
        available.push_back(it->second);
      }
    } else if (mayAllocate(op)) {
      if (!available.empty() || slots.empty()) {
        return false;
      }
      limit = slots.size();
    }
  }
  for (auto [sink, alloc] : reuse) {
    OpBuilder builder(alloc);
    auto reset = ResetOp::create(builder, alloc.getLoc(),
                                 alloc.getResult().getType(), sink.getQubit());
    alloc.getResult().replaceAllUsesWith(reset.getResult());
    alloc.erase();
    sink.erase();
  }
  scopes.assign(slots.begin(), slots.end());
  return true;
}

static LogicalResult hoist(func::FuncOp function,
                           ArrayRef<CallOpInterface> calls,
                           ArrayRef<ScratchScope> scopes) {
  SmallVector<Type> types(scopes.size(), QubitType::get(function.getContext()));
  auto locations = llvm::map_to_vector(
      scopes, [](ScratchScope scope) { return scope.first.getLoc(); });
  const auto originalArguments = function.getNumArguments();
  const auto originalResults = function.getNumResults();
  SmallVector<DictionaryAttr> attrs(scopes.size());
  if (failed(function.insertArguments(
          SmallVector<unsigned>(scopes.size(), originalArguments), types, attrs,
          locations)) ||
      failed(function.insertResults(
          SmallVector<unsigned>(scopes.size(), originalResults), types,
          attrs))) {
    return failure();
  }

  auto returnOp =
      cast<func::ReturnOp>(function.getBody().front().getTerminator());
  SmallVector<Value> returned(returnOp.getOperands());
  for (auto [index, scoped] : llvm::enumerate(scopes)) {
    auto [alloc, sink] = scoped;
    alloc.getResult().replaceAllUsesWith(
        function.getArgument(originalArguments + index));
    returned.push_back(sink.getQubit());
    sink.erase();
    alloc.erase();
  }
  returnOp->setOperands(returned);

  for (auto call : calls) {
    OpBuilder builder(call);
    auto loc = call.getLoc();
    SmallVector<Value> operands(call.getArgOperands());
    for (size_t i = 0; i < scopes.size(); ++i) {
      operands.push_back(AllocOp::create(builder, loc));
    }
    auto replacement = func::CallOp::create(builder, loc, function, operands);
    replacement->setAttrs(call->getAttrs());
    for (Value scratch : replacement.getResults().drop_front(originalResults)) {
      SinkOp::create(builder, loc, scratch);
    }
    call->replaceAllUsesWith(
        replacement.getResults().take_front(originalResults));
    call->erase();
  }
  return success();
}

namespace {
struct AuxiliaryQubitHoisting final
    : impl::AuxiliaryQubitHoistingBase<AuxiliaryQubitHoisting> {
  using impl::AuxiliaryQubitHoistingBase<
      AuxiliaryQubitHoisting>::AuxiliaryQubitHoistingBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    // Only an allocation in a private helper can start a hoisting chain.
    if (mqt::preservesProgramQubits(moduleOp) ||
        llvm::none_of(moduleOp.getOps<func::FuncOp>(), [](func::FuncOp func) {
          return func.isPrivate() && func.getBody().hasOneBlock() &&
                 !func.getBody().front().getOps<AllocOp>().empty();
        })) {
      markAllAnalysesPreserved();
      return;
    }
    const auto& graph = getAnalysis<CallGraph>();
    // Allow one extra operand per allocation and two per call site. Charge
    // again when hoisting through a caller to bound growth across the DAG.
    size_t remaining = 0;
    moduleOp.walk([&](Operation* op) {
      remaining +=
          isa<func::CallOp>(op) ? 2U : static_cast<size_t>(isa<AllocOp>(op));
    });
    DenseSet<StringAttr> storageFree;
    bool changed = false;
    auto process = [&](func::FuncOp function) -> LogicalResult {
      if (remaining == 0 || function->getParentOp() != moduleOp ||
          mqt::isUnitaryFunction(function)) {
        return success();
      }
      const auto kind =
          classifyCircuit(function, storageFree, /*allowRegisters=*/false);
      if (kind == CircuitKind::StorageFree) {
        storageFree.insert(function.getSymNameAttr());
        return success();
      }
      auto& entry = function.front();
      if (entry.getOps<AllocOp>().empty()) {
        return success();
      }
      auto calls = getAnalysis<DirectCallInventory>().getCalls(function);
      if (calls.empty() || calls.size() > remaining) {
        return success();
      }
      // Scratch from smaller helpers is now visible. Schedule it together
      // with the caller's own allocations before charging for each call.
      if (kind == CircuitKind::LocalStorage) {
        scheduleReuse(entry);
        changed = true;
      }
      const auto limit = remaining / calls.size();
      const auto count = llvm::range_size(entry.getOps<AllocOp>());
      if (kind == CircuitKind::LocalStorage && count > limit) {
        return success();
      }
      SmallVector<ScratchScope> scopes;
      scopes.reserve(count);
      if (failed(collectScopedQubitReleases(function, scopes))) {
        return failure();
      }
      if (scopes.size() != count || (kind == CircuitKind::Unsupported &&
                                     !planScratch(entry, scopes, limit))) {
        return success();
      }
      remaining -= scopes.size() * calls.size();
      if (!scopes.empty() && failed(hoist(function, calls, scopes))) {
        return failure();
      }
      if (kind == CircuitKind::LocalStorage) {
        storageFree.insert(function.getSymNameAttr());
      }
      changed = true;
      return success();
    };
    if (failed(visitPrivateHelpers(graph, process))) {
      return signalPassFailure();
    }
    if (changed) {
      // Rebuilt calls still connect the same regions.
      markAnalysesPreserved<CallGraph>();
    } else {
      markAllAnalysesPreserved();
    }
  }
};
} // namespace

} // namespace mlir::qco
