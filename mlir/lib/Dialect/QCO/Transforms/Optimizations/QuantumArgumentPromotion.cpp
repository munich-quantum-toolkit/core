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
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"

#include "DirectCallUtils.h"
#include "QubitReuse.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Pass/AnalysisManager.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace mlir::qco {

#define GEN_PASS_DEF_QUANTUMARGUMENTPROMOTION
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {
struct Access {
  qtensor::ExtractOp extract;
  qtensor::InsertOp insert;
};

struct Promotion {
  llvm::SmallMapVector<int64_t, SmallVector<Access, 1>, 2> slots;
  uint32_t argumentIndex;
  uint32_t resultIndex;
};
} // namespace

/// Only constant slots restored to the same register can cross the boundary.
static std::optional<Promotion>
analyzeArgument(BlockArgument argument, const DenseMap<Value, Value>& origins,
                size_t numCalls, bool allowGrowth) {
  Promotion promotion;
  auto& slots = promotion.slots;
  size_t pairs = 0;
  size_t open = 0;
  auto tensor = Value(argument);
  while (true) {
    auto& use = *tensor.use_begin();
    if (auto extract = dyn_cast<qtensor::ExtractOp>(use.getOwner())) {
      auto index = getConstantIntValue(extract.getIndex());
      if (!index) {
        return {};
      }
      slots[*index].push_back({extract, {}});
      ++open;
      tensor = extract.getOutTensor();
    } else if (auto insert = dyn_cast<qtensor::InsertOp>(use.getOwner())) {
      auto index = getConstantIntValue(insert.getIndex());
      auto* slot = index ? slots.find(*index) : slots.end();
      if (slot == slots.end()) {
        return {};
      }
      auto& access = slot->second.back();
      auto scalar = insert.getScalar();
      auto source = origins.lookup(scalar);
      if (access.insert ||
          (source ? source : scalar) != access.extract.getResult()) {
        return {};
      }
      access.insert = insert;
      ++pairs;
      --open;
      tensor = insert.getResult();
    } else if (isa<func::ReturnOp>(use.getOwner()) && !slots.empty() &&
               open == 0) {
      // Repeated calls normally cost one pair per slot and site. For
      // independent local registers, expose at most one extra operand
      // per register so reuse can schedule the slots independently.
      if (numCalls > pairs / slots.size() &&
          (!allowGrowth || slots.size() > 2)) {
        return {};
      }
      promotion.argumentIndex = argument.getArgNumber();
      promotion.resultIndex = use.getOperandNumber();
      return promotion;
    } else {
      return {};
    }
  }
}

// Build the replacement entry block in signature order. Repeated positional
// insertion into an MLIR block shifts and renumbers the remaining arguments.
static void promoteArguments(func::FuncOp function,
                             ArrayRef<CallOpInterface> calls,
                             ArrayRef<Promotion> promotions) {
  Block& entry = function.getBody().front();
  auto returnOp = cast<func::ReturnOp>(entry.getTerminator());
  IRRewriter rewriter(function.getContext());
  auto* newEntry = rewriter.createBlock(&function.getBody());
  SmallVector<DictionaryAttr> argAttrs;
  SmallVector<DictionaryAttr> resultAttrs;
  SmallVector<Value> returned;
  SmallVector<Value> replacements(entry.getNumArguments());
  SmallVector<const Promotion*> byArgument(function.getNumArguments());
  SmallVector<const Promotion*> byResult(function.getNumResults());
  for (const auto& promotion : promotions) {
    byArgument[promotion.argumentIndex] = &promotion;
    byResult[promotion.resultIndex] = &promotion;
  }

  for (auto [argument, promotion] :
       llvm::zip_equal(entry.getArguments(), byArgument)) {
    auto index = argument.getArgNumber();
    if (promotion == nullptr) {
      replacements[index] =
          newEntry->addArgument(argument.getType(), argument.getLoc());
      argAttrs.push_back(function.getArgAttrDict(index));
      continue;
    }

    auto qubitType = QubitType::get(function.getContext());
    for (const auto& [index, accesses] : promotion->slots) {
      Value scalar = newEntry->addArgument(qubitType, argument.getLoc());
      for (auto [extract, insert] : accesses) {
        extract.getResult().replaceAllUsesWith(scalar);
        scalar = insert.getScalar();
      }
      argAttrs.emplace_back();
    }
  }

  for (auto [index, result] : llvm::enumerate(returnOp.getOperands())) {
    if (const auto* promotion = byResult[index]) {
      for (const auto& [index, accesses] : promotion->slots) {
        auto last = accesses.back().insert;
        returned.push_back(last.getScalar());
        resultAttrs.emplace_back();
        for (auto [extract, insert] : accesses) {
          extract.getOutTensor().replaceAllUsesWith(extract.getTensor());
          insert.getResult().replaceAllUsesWith(insert.getDest());
          insert.erase();
          extract.erase();
        }
      }
    } else {
      returned.push_back(result);
      resultAttrs.push_back(function.getResultAttrDict(index));
    }
  }
  returnOp->setOperands(returned);
  rewriter.mergeBlocks(&entry, newEntry, replacements);
  function.setType(FunctionType::get(function.getContext(),
                                     newEntry->getArgumentTypes(),
                                     returnOp.getOperandTypes()));
  function.setAllArgAttrs(argAttrs);
  function.setAllResultAttrs(resultAttrs);

  for (auto call : calls) {
    // The call can be recursive. Read its scalar operands only after replacing
    // block arguments and extract results above.
    rewriter.setInsertionPoint(call);
    SmallVector<Value> operands;
    operands.reserve(function.getNumArguments());
    SmallVector<Value> results(byResult.size());
    llvm::SmallDenseMap<int64_t, Value, 4> indices;
    for (auto [input, promotion] :
         llvm::zip_equal(call.getArgOperands(), byArgument)) {
      if (promotion == nullptr) {
        operands.push_back(input);
        continue;
      }
      auto tensor = input;
      for (const auto& [index, accesses] : promotion->slots) {
        auto& offset = indices[index];
        if (!offset) {
          offset =
              arith::ConstantIndexOp::create(rewriter, call.getLoc(), index);
        }
        auto extract =
            qtensor::ExtractOp::create(rewriter, call.getLoc(), tensor, offset);
        tensor = extract.getOutTensor();
        operands.push_back(extract.getResult());
      }
      results[promotion->resultIndex] = tensor;
    }

    auto replacement =
        func::CallOp::create(rewriter, call.getLoc(), function, operands);
    replacement->setAttrs(call->getAttrs());
    uint32_t resultIndex = 0;
    for (auto [index, promotion] : llvm::enumerate(byResult)) {
      auto& result = results[index];
      if (promotion == nullptr) {
        result = replacement.getResult(resultIndex++);
        continue;
      }
      for (const auto& [slotIndex, accesses] : promotion->slots) {
        result = qtensor::InsertOp::create(rewriter, call.getLoc(),
                                           replacement.getResult(resultIndex++),
                                           result, indices.lookup(slotIndex));
      }
    }
    rewriter.replaceOp(call, results);
  }
}

void dropForwardedQubits(func::FuncOp function, AnalysisManager analyses) {
  // An unchanged qubit is a promotion with no accessed slots.
  SmallVector<Promotion, 1> forwarded;
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  for (auto [index, result] : llvm::enumerate(ret.getOperands())) {
    auto argument = dyn_cast<BlockArgument>(result);
    if (!argument || !isa<QubitType>(argument.getType())) {
      continue;
    }
    auto attrs = function.getArgAttrDict(argument.getArgNumber());
    if ((!attrs || attrs.empty()) && function.getResultAttrs(index).empty()) {
      forwarded.push_back(
          {{}, argument.getArgNumber(), static_cast<uint32_t>(index)});
    }
  }
  if (forwarded.empty()) {
    return;
  }
  auto calls =
      analyses.getAnalysis<DirectCallInventory, ModuleOp>().getCalls(function);
  if (!calls.empty() && llvm::all_of(calls, [](CallOpInterface call) {
        return isa<func::CallOp>(call.getOperation());
      })) {
    promoteArguments(function, calls, forwarded);
  }
}

// Reject dynamic slots before indexing calls or tracing wire origins.
static bool startsWithConstantExtract(BlockArgument arg) {
  if (arg.use_empty()) {
    return false;
  }
  auto extract = dyn_cast<qtensor::ExtractOp>(*arg.user_begin());
  return extract && extract.getTensor() == arg &&
         getConstantIntValue(extract.getIndex()).has_value();
}

// Two live, statically sized registers can share slots after promotion.
// An unused register must not make unrelated calls more expensive.
static Block* findRegisterBlock(ModuleOp moduleOp) {
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !entry.getBody().hasOneBlock() ||
      mqt::preservesProgramQubits(moduleOp)) {
    return nullptr;
  }
  auto registers = llvm::make_filter_range(
      entry.getOps<qtensor::AllocOp>(), [](qtensor::AllocOp alloc) {
        auto tensor = alloc.getResult();
        return tensor.getType().hasStaticShape() &&
               !isa<qtensor::DeallocOp>(*tensor.user_begin());
      });
  return llvm::hasNItemsOrMore(registers, 2) ? &entry.front() : nullptr;
}

namespace {
struct QuantumArgumentPromotion final
    : impl::QuantumArgumentPromotionBase<QuantumArgumentPromotion> {
  using impl::QuantumArgumentPromotionBase<
      QuantumArgumentPromotion>::QuantumArgumentPromotionBase;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    auto* registerBlock = findRegisterBlock(moduleOp);
    bool changed = false;
    // Visit the module's functions in symbol order without crossing into
    // nested symbol tables.
    for (auto function : moduleOp.getOps<func::FuncOp>()) {
      if (!function.isPrivate() || !function.getBody().hasOneBlock() ||
          llvm::none_of(function.getArguments(), startsWithConstantExtract)) {
        continue;
      }

      auto calls = getAnalysis<DirectCallInventory>().getCalls(function);
      if (calls.empty()) {
        continue;
      }

      const bool allowGrowth = registerBlock != nullptr && calls.size() > 1 &&
                               llvm::all_of(calls, [&](CallOpInterface call) {
                                 return call->getBlock() == registerBlock;
                               });
      DenseMap<Value, Value> origins;
      if (failed(collectWireOrigins(function, origins))) {
        return signalPassFailure();
      }
      SmallVector<Promotion, 1> promotions;
      for (auto arg : function.getArguments()) {
        auto attrs = function.getArgAttrDict(arg.getArgNumber());
        if (!startsWithConstantExtract(arg) || (attrs && !attrs.empty())) {
          continue;
        }
        auto promotion =
            analyzeArgument(arg, origins, calls.size(), allowGrowth);
        if (promotion &&
            function.getResultAttrs(promotion->resultIndex).empty()) {
          promotions.push_back(std::move(*promotion));
        }
      }
      if (!promotions.empty()) {
        promoteArguments(function, calls, promotions);
        changed = true;
      }
    }
    if (!changed) {
      markAllAnalysesPreserved();
    }
  }
};
} // namespace

} // namespace mlir::qco
