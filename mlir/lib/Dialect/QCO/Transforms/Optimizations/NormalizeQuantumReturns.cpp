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
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstddef>
#include <iterator>

namespace mlir::qco {

/// Normalize the view graph before replaying it at multiple call sites.
static LogicalResult composeViews(func::FuncOp function,
                                  ArrayRef<CallOpInterface> calls) {
  auto& block = function.front();
  if (block.getOps<tensor::DimOp>().empty() &&
      llvm::none_of(block.getOps<qtensor::SplitOp>(), [](qtensor::SplitOp op) {
        return op.getTensor().getDefiningOp<qtensor::JoinOp>();
      })) {
    return success();
  }
  IRRewriter builder(function.getContext());
  DominanceInfo dominance;
  eliminateCommonSubExpressions(builder, dominance, function);
  RegisterLengths sizes;
  // Each caller resolves temporary dimensions before checking linearity.
  auto length = [&](Value v) {
    return sizes.length(
        builder, v, v.getLoc(), [&](BlockArgument arg) -> Value {
          auto pos = function.getNumArguments();
          if (arg.getOwner() != &block || calls.empty() ||
              failed(function.insertArgument(pos, builder.getIndexType(), {},
                                             arg.getLoc()))) {
            return {};
          }
          for (auto call : calls) {
            OpBuilder caller(call);
            auto actual = call->getOperand(arg.getArgNumber());
            call->insertOperands(
                pos, tensor::DimOp::create(caller, call.getLoc(), actual, 0)
                         .getResult());
          }
          return function.getArgument(pos);
        });
  };
  // A split rejoined in reverse order rotates the register by the cut.
  auto rotation = [](Value value) -> qtensor::SplitOp {
    if (auto join = value.getDefiningOp<qtensor::JoinOp>()) {
      auto split = join.getLeft().getDefiningOp<qtensor::SplitOp>();
      if (split && split.getRight() == join.getLeft() &&
          split.getLeft() == join.getRight() && split.getLeft().hasOneUse() &&
          split.getRight().hasOneUse()) {
        return split;
      }
    }
    return {};
  };
  for (auto& op : llvm::make_early_inc_range(block.without_terminator())) {
    builder.setInsertionPoint(&op);
    if (auto dim = dyn_cast<tensor::DimOp>(op);
        dim && isLinearQubitType(dim.getSource().getType())) {
      auto size = length(dim.getSource());
      if (!size) {
        return dim.emitOpError("cannot determine register length");
      }
      builder.replaceOp(dim, size);
      continue;
    }
    if (auto cut = dyn_cast<qtensor::SplitOp>(op)) {
      auto join = cut.getTensor().getDefiningOp<qtensor::JoinOp>();
      if (join && join->hasOneUse() &&
          join->getOperandTypes() == cut->getResultTypes() &&
          sizes.lengths.lookup(sizes.source(join.getLeft())) ==
              cut.getIndex()) {
        builder.replaceOp(cut, join->getOperands());
        builder.eraseOp(join);
        continue;
      }
      sizes.lengths[cut.getLeft()] = cut.getIndex();
    }
    if (failed(collectWireOrigins(&op, sizes.origins))) {
      return failure();
    }
    auto join = dyn_cast<qtensor::JoinOp>(op);
    auto second = join ? rotation(join) : qtensor::SplitOp{};
    if (!second) {
      continue;
    }
    auto input = second.getTensor();
    sizes.origins[join] = sizes.source(input);
    auto first = rotation(input);
    if (!first || !input.hasOneUse() ||
        !second.getLeft().getType().isDynamicDim(0) ||
        !second.getRight().getType().isDynamicDim(0)) {
      continue;
    }
    auto size = length(first.getTensor());
    if (!size) {
      continue;
    }
    // Modular addition without division, valid even for an empty register.
    auto x = first.getIndex();
    auto y = second.getIndex();
    auto loc = join.getLoc();
    auto rest = builder.createOrFold<arith::SubIOp>(loc, size, y);
    auto wrapped = builder.createOrFold<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sge, x, rest);
    auto sum = builder.createOrFold<arith::AddIOp>(loc, x, y);
    auto diff = builder.createOrFold<arith::SubIOp>(loc, x, rest);
    auto offset =
        builder.createOrFold<arith::SelectOp>(loc, wrapped, diff, sum);
    second->setOperands({first.getTensor(), offset});
    second->moveBefore(join);
    sizes.lengths[second.getLeft()] = offset;
    builder.eraseOp(input.getDefiningOp());
    builder.eraseOp(first);
  }
  return success();
}

/// Keep work on either side of a view shared. Only the caller assembles
/// the view between the two calls.
static func::FuncOp splitHelper(func::FuncOp function, Operation& op,
                                ArrayRef<CallOpInterface> calls,
                                SmallVectorImpl<CallOpInterface>& beforeCalls,
                                SmallVectorImpl<CallOpInterface>& afterCalls) {
  auto& block = function.front();
  auto moduleOp = function->getParentOfType<ModuleOp>();
  auto after = func::FuncOp::create(op.getLoc(), function.getSymName(),
                                    function.getFunctionType());
  after.setPrivate();
  SymbolTable(moduleOp).insert(after);
  auto* tail = block.splitBlock(std::next(op.getIterator()));
  tail->moveBefore(&after.getBody(), after.getBody().end());
  // Keep finished scratch lifetimes local to the first computation.
  for (auto& user : llvm::make_early_inc_range(*tail)) {
    if (isa<SinkOp, qtensor::DeallocOp>(user) &&
        user.getOperand(0).getParentBlock() == &block) {
      user.moveBefore(&block, block.end());
    }
  }
  llvm::SetVector<Value> captures;
  tail->walk([&](Operation* user) {
    for (auto v : user->getOperands()) {
      if (v.getParentBlock() == &block) {
        captures.insert(v);
      }
    }
  });
  SmallVector<Value> boundary(captures.begin(), captures.end());
  std::ranges::stable_partition(boundary, [](Value value) {
    return !isLinearQubitType(value.getType());
  });
  for (auto v : boundary) {
    auto arg = tail->addArgument(v.getType(), v.getLoc());
    replaceAllUsesInRegionWith(v, arg, after.getBody());
  }
  SmallVector<Type> types(ValueRange(boundary).getTypes());
  auto* context = op.getContext();
  after.setType(FunctionType::get(context, types, function.getResultTypes()));
  function.setType(
      FunctionType::get(context, function.getArgumentTypes(), types));
  auto end = OpBuilder::atBlockEnd(&block);
  func::ReturnOp::create(end, op.getLoc(), boundary);
  for (auto call : calls) {
    OpBuilder caller(call);
    auto before = func::CallOp::create(caller, call.getLoc(), function,
                                       call.getArgOperands());
    auto next =
        func::CallOp::create(caller, call.getLoc(), after, before.getResults());
    before->setAttrs(call->getAttrs());
    beforeCalls.push_back(before);
    afterCalls.push_back(next);
    call->replaceAllUsesWith(next.getResults());
    call->erase();
  }
  return after;
}

/// Return whole wires across a call. Replay the views and releases that
/// describe the original results in the caller, after the quantum work.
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
        "cannot redistribute attributes on returned views");
  }
  // Peel the connected views from the results, including the other half of
  // every split. A terminal wire is either borrowed or backed by fresh storage.
  llvm::MapVector<Value, Value> live;
  DenseSet<Operation*> moved;
  llvm::SetVector<Value> pending(outputs.begin(), outputs.end());
  for (auto& op : block.without_terminator()) {
    if (isa<SinkOp, qtensor::DeallocOp>(op) &&
        isa<BlockArgument>(root(op.getOperand(0)))) {
      moved.insert(&op);
      pending.insert(op.getOperand(0));
    }
  }
  for (size_t i = 0; i < pending.size(); ++i) {
    auto v = pending[i];
    auto source = root(v);
    auto* def = source.getDefiningOp();
    if (!isa_and_present<qtensor::SplitOp, qtensor::JoinOp>(def)) {
      if (!live.try_emplace(source, v).second) {
        return ret.emitOpError("cannot return the same wire twice");
      }
      continue;
    }
    if (!moved.insert(def).second) {
      continue;
    }
    for (auto result : def->getResults()) {
      auto* user = *result.user_begin();
      if (isa<SinkOp, qtensor::DeallocOp>(user)) {
        moved.insert(user);
      } else if (isa<qtensor::SplitOp, qtensor::JoinOp>(user)) {
        pending.insert(user->result_begin(), user->result_end());
      } else if (!isa<func::ReturnOp>(user)) {
        SmallVector<CallOpInterface> beforeCalls, afterCalls;
        auto after =
            splitHelper(function, *def, calls, beforeCalls, afterCalls);
        if (failed(borrowStorage(function, beforeCalls, preserve))) {
          return failure();
        }
        return borrowStorage(after, afterCalls, preserve);
      }
    }
    for (auto input : getQubitValues(def->getOperands(), true)) {
      pending.insert(input);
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
  SmallVector<Operation*> views;
  SmallVector<Value> results(ret.getOperands().drop_back(outputs.size()));
  for (auto& op : block.without_terminator()) {
    if (!moved.contains(&op)) {
      continue;
    }
    views.push_back(&op);
    auto split = dyn_cast<qtensor::SplitOp>(op);
    if (!split) {
      continue;
    }
    auto cut = split.getIndex();
    if (isa<BlockArgument>(cut) || setup.contains(cut.getDefiningOp())) {
      continue;
    }
    llvm::SetVector<Operation*> slice;
    if (succeeded(getBackwardSlice(cut.getDefiningOp(), &slice, options)) &&
        llvm::all_of(slice, pure)) {
      setup.insert(slice.begin(), slice.end());
    } else if (!llvm::is_contained(results, cut)) {
      results.push_back(cut);
    }
  }
  for (Value arg : getQubitValues(args, true)) {
    if (!live.contains(arg)) {
      return ret.emitOpError("cannot trace the end of a borrowed wire");
    }
    results.push_back(live.lookup(arg));
  }
  moved.insert(setup.begin(), setup.end());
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
    for (auto* view : views) {
      caller.clone(*view, map);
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
  for (auto* op : llvm::reverse(views)) {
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
            auto calls = callers.getCalls(function);
            if (failed(composeViews(function, calls))) {
              return failure();
            }
            return borrowStorage(function, calls, preserve);
          }))) {
    return failure();
  }
  for (auto function : moduleOp.getOps<func::FuncOp>()) {
    if (!function.isPrivate() && function.getBody().hasOneBlock() &&
        failed(composeViews(function, {}))) {
      return failure();
    }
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
