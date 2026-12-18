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
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/FunctionUtils.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "DirectCallUtils.h"
#include "QubitReuse.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::qco {

/// Move fresh destinations to the caller so the helper only borrows wires.
static LogicalResult borrowStorage(func::FuncOp function,
                                   ArrayRef<CallOpInterface> calls,
                                   bool preserve) {
  auto& block = function.front();
  auto ret = cast<func::ReturnOp>(block.back());
  auto inputs = getQubitValues(function.getArguments(), true);
  auto outputs = getQubitValues(ret.getOperands(), true);
  if (calls.empty() || (inputs.empty() && outputs.empty())) {
    return success();
  }
  const auto linear = [](Value v) {
    return !isLinearQubitType(v.getType()) || v.hasOneUse();
  };
  if (!llvm::all_of(inputs, linear)) {
    return function.emitOpError("expected one use of each borrowed wire");
  }
  DenseMap<Value, Value> origins;
  for (auto& op : block) {
    if (!llvm::all_of(op.getResults(), linear)) {
      return op.emitOpError("expected one use of each quantum result");
    }
    if (failed(collectWireOrigins(&op, origins))) {
      return failure();
    }
  }
  const auto root = [&](Value v) {
    auto origin = origins.lookup(v);
    return origin ? origin : v;
  };
  // Allocation sizes can be rematerialized only from pure classical values.
  const auto pure = [](Operation* op) {
    return op->getNumRegions() == 0 && isPure(op) &&
           llvm::none_of(op->getOperandTypes(), isLinearQubitType) &&
           llvm::none_of(op->getResultTypes(), isLinearQubitType);
  };
  if (llvm::equal(inputs, llvm::map_range(outputs, root))) {
    // Cancel identity calls before a parent duplicates them.
    if (ret.getNumOperands() == inputs.size() && !function.getResAttrsAttr() &&
        llvm::all_of(block.without_terminator(), [&](Operation& op) {
          return pure(&op) || isa<qtensor::SplitOp, qtensor::JoinOp>(op);
        })) {
      for (auto call : calls) {
        call->replaceAllUsesWith(getQubitValues(call.getArgOperands(), true));
        call->erase();
      }
      function.erase();
    }
    return success();
  }
  if (function.getResAttrsAttr()) {
    return function.emitOpError(
        "cannot redistribute attributes on returned wires");
  }
  llvm::MapVector<Value, Value> live;
  for (auto v : outputs) {
    if (!live.try_emplace(root(v), v).second) {
      return ret.emitOpError("cannot return the same wire twice");
    }
  }
  SmallVector<Operation*> releases;
  for (auto& op : block.without_terminator()) {
    if (isa<SinkOp, qtensor::DeallocOp>(op) &&
        isa<BlockArgument>(root(op.getOperand(0)))) {
      releases.push_back(&op);
      live.try_emplace(root(op.getOperand(0)), op.getOperand(0));
    }
  }
  llvm::SetVector<Operation*> setup;
  BackwardSliceOptions options;
  options.inclusive = true;
  options.omitBlockArguments = true;
  SmallVector<Value> args(function.getArguments());
  auto* pos = llvm::find_if(
      args, [](Value v) { return isLinearQubitType(v.getType()); });
  for (auto source : llvm::make_first_range(live)) {
    if (isa<BlockArgument>(source)) {
      continue;
    }
    auto* alloc = source.getDefiningOp();
    if (!isa_and_present<AllocOp, qtensor::AllocOp>(alloc) ||
        alloc->getBlock() != &block ||
        failed(getBackwardSlice(alloc, &setup, options))) {
      return ret.emitOpError("cannot trace a returned wire to its storage");
    }
    pos = args.insert(pos, source) + 1;
  }
  for (auto* op : setup) {
    if (!isa<AllocOp, qtensor::AllocOp>(op) && !pure(op)) {
      return op->emitOpError(
          "returned storage must be computable by the caller");
    }
  }
  SmallVector<Value> results(ret.getOperands().drop_back(outputs.size()));
  for (Value arg : getQubitValues(args, true)) {
    if (!live.contains(arg)) {
      return ret.emitOpError("cannot trace the end of a borrowed wire");
    }
    results.push_back(live.lookup(arg));
  }
  DenseSet<Operation*> moved(setup.begin(), setup.end());
  moved.insert(releases.begin(), releases.end());
  const bool forward =
      llvm::all_of(
          block.without_terminator(),
          [&](Operation& op) {
            return pure(&op) || moved.contains(&op) ||
                   (!preserve &&
                    isa<AllocOp, qtensor::AllocOp, qtensor::SplitOp,
                        qtensor::JoinOp, SinkOp, qtensor::DeallocOp>(op));
          }) &&
      llvm::all_of(results, [&](Value v) {
        return isa<BlockArgument>(v) || moved.contains(v.getDefiningOp());
      });
  for (auto call : calls) {
    OpBuilder caller(call);
    IRMapping map;
    map.map(function.getArguments(), call.getArgOperands());
    for (auto* op : setup) {
      caller.clone(*op, map);
    }
    if (!forward) {
      auto operands =
          llvm::map_to_vector(args, [&](Value v) { return map.lookup(v); });
      auto updated =
          func::CallOp::create(caller, call.getLoc(), function.getSymName(),
                               ValueRange(results).getTypes(), operands);
      updated->setAttrs(call->getAttrs());
      map.map(results, updated.getResults());
    }
    for (auto* release : releases) {
      caller.clone(*release, map);
    }
    for (auto [value, result] :
         llvm::zip_equal(ret.getOperands(), call->getResults())) {
      result.replaceAllUsesWith(map.lookup(value));
    }
    call->erase();
  }
  if (forward) {
    function.erase();
    return success();
  }
  ret->setOperands(results);
  function.setType(FunctionType::get(function.getContext(),
                                     function.getArgumentTypes(),
                                     ret.getOperandTypes()));
  for (auto* op : llvm::reverse(releases)) {
    op->erase();
  }
  for (auto [i, arg] : llvm::enumerate(args)) {
    if (!isa<BlockArgument>(arg)) {
      if (failed(function.insertArgument(i, arg.getType(), {}, arg.getLoc()))) {
        return failure();
      }
      arg.replaceAllUsesWith(function.getArgument(i));
      arg.getDefiningOp()->erase();
    }
  }
  return success();
}

LogicalResult normalizeQuantumReturns(ModuleOp moduleOp) {
  const DirectCallInventory callers(moduleOp);
  const bool preserve = mqt::preservesProgramQubits(moduleOp) ||
                        moduleOp->hasAttr(mqt::kLayoutAttr);
  if (failed(
          visitPrivateHelpers(CallGraph(moduleOp), [&](func::FuncOp function) {
            return borrowStorage(function, callers.getCalls(function),
                                 preserve);
          }))) {
    return failure();
  }
  for (auto function : moduleOp.getOps<func::FuncOp>()) {
    if (function.isPrivate() &&
        !llvm::equal(llvm::make_filter_range(function.getArgumentTypes(),
                                             isLinearQubitType),
                     llvm::make_filter_range(function.getResultTypes(),
                                             isLinearQubitType))) {
      return function.emitOpError(
          "ownership transfer requires direct calls to a nonrecursive helper");
    }
  }
  return success();
}

} // namespace mlir::qco
