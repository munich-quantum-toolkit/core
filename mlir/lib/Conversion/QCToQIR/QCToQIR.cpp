/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Conversion/QCToQIR/QCToQIR.h"

#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Conversion/QCToQIR/QIRCommon.h"
#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/GlobalPhaseNormalization.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QIR/QIRDefinitions.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"

#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Rewrite/PatternApplicator.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/VersionTuple.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <utility>

namespace mlir {

#define GEN_PASS_DEF_QCTOQIR
#include "mqt/Conversion/QCToQIR/QCToQIR.h.inc"

//===----------------------------------------------------------------------===//
// Static resources
//===----------------------------------------------------------------------===//

/// Materialize a static ID in the entry block so it dominates every use.
static Value allocateStaticQubit(LoweringState& state, Location loc,
                                 ConversionPatternRewriter& rewriter) {
  const OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(state.entryBlock->getTerminator());
  return qir::createPointerFromIndex(rewriter, loc, state.nextQubit++);
}

/// Record each used register element once. Aliases, stores and runtime
/// indices require a contiguous pointer array.
static bool collectStaticElements(memref::AllocOp alloc,
                                  DenseMap<int64_t, Value>& elements) {
  for (auto* user : alloc->getUsers()) {
    if (isa<memref::DeallocOp>(user)) {
      continue;
    }
    auto load = dyn_cast<memref::LoadOp>(user);
    const auto index =
        load ? getConstantIntValue(load.getIndices().front()) : std::nullopt;
    if (!index) {
      return false;
    }
    elements.try_emplace(*index);
  }
  return true;
}

/// Select storage before converting operations. The runtime cannot mix
/// allocation modes. Dynamic allocation lets sampling recycle released wires
/// while state extraction retains them. It also avoids emitting a store per
/// element of a runtime-indexed register.
static void
prepareAdaptiveResources(ModuleOp moduleOp, Block& entry, LoweringState& state,
                         const std::optional<PayloadSpecification>& payload) {
  const auto permits = [&](StringRef id) {
    return !payload ||
           llvm::any_of(payload->capabilities(), [&](const auto& capability) {
             return capability.id == id && capability.value == 0 &&
                    capability.constraints.empty();
           });
  };
  const bool supports21 =
      !payload || payload->versionRange()->contains(llvm::VersionTuple(2, 1));
  state.dynamicResults = supports21 && permits("qir.arrays") &&
                         permits("qir.dynamic-result-management");
  state.useWritableResults = payload && payload->optionalCapabilitiesKnown() &&
                             supports21 && permits("qir.writable-results") &&
                             permits("qir.arrays");
  bool released = false;
  bool preferDynamic = false;
  bool hasRegisters = false;
  moduleOp.walk([&](Operation* op) {
    if (auto alloc = dyn_cast<memref::AllocOp>(op);
        alloc && isa<qc::QubitType>(alloc.getType().getElementType()) &&
        alloc.getType().getRank() == 1) {
      hasRegisters = true;
      preferDynamic |= released;
      if (op->getBlock() != &entry || !alloc.getType().hasStaticShape()) {
        state.dynamicQubits = true;
        return WalkResult::interrupt();
      }
      DenseMap<int64_t, Value> elements;
      if (collectStaticElements(alloc, elements)) {
        state.registerQubits.try_emplace(alloc.getResult(),
                                         std::move(elements));
      } else {
        preferDynamic = true;
      }
    } else if (isa<qc::AllocOp>(op)) {
      if (op->getBlock() != &entry) {
        state.dynamicQubits = true;
        return WalkResult::interrupt();
      }
      preferDynamic |= released;
    } else if (auto free = dyn_cast<memref::DeallocOp>(op)) {
      released |=
          isa<qc::QubitType>(free.getMemref().getType().getElementType());
    } else {
      released |= isa<qc::DeallocOp>(op);
    }
    return WalkResult::advance();
  });
  if (state.dynamicQubits) {
    // Scoped allocations need fresh qubits on every execution.
    state.registerQubits.clear();
  } else if (preferDynamic && supports21 &&
             permits("qir.dynamic-qubit-management") &&
             (!hasRegisters || permits("qir.arrays"))) {
    // Site-specific native operations need statically known qubit IDs.
    state.dynamicQubits =
        !state.nativeTarget ||
        llvm::none_of(state.nativeTarget->operations(),
                      [](const auto& operation) {
                        return !operation.siteTuples().empty();
                      });
  }
}

/// Constant-index loads and fused measurements can refer to results directly.
static bool hasOnlyStaticResults(cbit::AllocOp alloc) {
  return llvm::all_of(alloc->getUsers(), [](Operation* user) {
    if (auto load = dyn_cast<cbit::LoadOp>(user)) {
      return getConstantIntValue(load.getIndex()).has_value();
    }
    auto store = dyn_cast<cbit::StoreOp>(user);
    return store && store->hasAttr(QIR_FUSED_STORE_ATTR) &&
           getConstantIntValue(store.getIndex());
  });
}

//===----------------------------------------------------------------------===//
// Resources and measurements
//===----------------------------------------------------------------------===//

namespace lowering {

using namespace qc;
using namespace qir;

static Value loadPointer(Operation* op, Value reg, Value index,
                         ConversionPatternRewriter& rewriter) {
  auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  auto address = LLVM::GEPOp::create(rewriter, op->getLoc(), ptrType, ptrType,
                                     reg, ValueRange{index});
  return LLVM::LoadOp::create(rewriter, op->getLoc(), ptrType, address);
}

/// Infer the declaration from the operands of a runtime call.
static LLVM::CallOp createCall(OpBuilder& builder, Operation* op,
                               StringRef name, ValueRange args,
                               Type result = {}) {
  auto signature = LLVM::LLVMFunctionType::get(
      result ? result : LLVM::LLVMVoidType::get(builder.getContext()),
      llvm::to_vector(args.getTypes()));
  auto declaration =
      getOrCreateFunctionDeclaration(builder, op, name, signature);
  return declaration
             ? LLVM::CallOp::create(builder, op->getLoc(), declaration, args)
             : LLVM::CallOp{};
}

static LogicalResult replaceWithCall(ConversionPatternRewriter& rewriter,
                                     Operation* op, StringRef name,
                                     ValueRange args, Type result = {}) {
  auto call = createCall(rewriter, op, name, args, result);
  if (!call) {
    return failure();
  }
  rewriter.replaceOp(op, call.getResults());
  return success();
}

/// Store consecutive static resource IDs for runtime-indexed access.
static Value createPointerArray(ConversionPatternRewriter& rewriter,
                                Location loc, int64_t offset, int64_t width,
                                StringRef role) {
  auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext());
  auto size =
      LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), width);
  auto array = LLVM::AllocaOp::create(rewriter, loc, ptrType, ptrType, size);
  for (int64_t index = 0; index < width; ++index) {
    auto pointer = createPointerFromIndex(rewriter, loc, offset + index);
    auto position = LLVM::ConstantOp::create(rewriter, loc,
                                             rewriter.getI64IntegerAttr(index));
    auto element = LLVM::GEPOp::create(rewriter, loc, ptrType, ptrType, array,
                                       ValueRange{position});
    auto store = LLVM::StoreOp::create(rewriter, loc, pointer, element);
    store->setAttr(role, rewriter.getUnitAttr());
  }
  return array.getResult();
}

/// Return the result pointer that @p op writes to through its fused stores and
/// erase those stores, or return a null value without fused stores.
static Value resolveRegisterMeasurement(LoweringState& state, MeasureOp op,
                                        ConversionPatternRewriter& rewriter) {
  const auto stores = getFusedStores(op);
  if (stores.empty()) {
    return nullptr;
  }
  auto store = stores.front();
  auto& reg = state.lookupRegister(store.getReg().getDefiningOp());
  Value result;
  if (reg.staticResults) {
    result = reg.results[static_cast<size_t>(
        *getConstantIntValue(store.getIndex()))];
  } else {
    assert(reg.array && "result array must be allocated");
    result = loadPointer(op, reg.array,
                         rewriter.getRemappedValue(store.getIndex()), rewriter);
  }
  for (auto fused : stores) {
    rewriter.eraseOp(fused);
  }
  return result;
}

/// Allocate a qubit or result array in caller-provided storage.
static Value allocateArray(Operation* op, Value size, StringRef allocator,
                           ConversionPatternRewriter& rewriter) {
  auto loc = op->getLoc();
  auto ptrType = LLVM::LLVMPointerType::get(op->getContext());
  auto array = LLVM::AllocaOp::create(rewriter, loc, ptrType, ptrType, size);
  auto zero = LLVM::ZeroOp::create(rewriter, loc, ptrType);
  if (!createCall(rewriter, op, allocator, {size, array, zero})) {
    return {};
  }
  return array.getResult();
}

/// Select static result pointers for each register and reserve the result IDs
/// of static and array-backed registers.
///
/// Base registers always use static results; unsupported accesses are rejected
/// where they occur.
static LogicalResult reserveRegisterResults(ModuleOp moduleOp,
                                            LoweringState& state) {
  for (auto& [allocation, reg] : state.cregs) {
    if (!reg.record || reg.booleanStorage) {
      continue;
    }
    reg.staticResults = state.profile == QIRProfile::Base ||
                        hasOnlyStaticResults(cast<cbit::AllocOp>(allocation));
    if (reg.staticResults) {
      state.dynamicResults = false;
    }
    reg.resultOffset = state.staticRegisterResults;
    if (reg.size >
        std::numeric_limits<int64_t>::max() - state.staticRegisterResults) {
      return moduleOp.emitError("static result IDs exceed the supported range");
    }
    state.staticRegisterResults += reg.size;
  }
  // An unfused measurement needs a scalar or scratch ID. Static and dynamic
  // results cannot coexist in the same QIR module.
  if (state.dynamicResults && state.staticRegisterResults != 0 &&
      moduleOp
          .walk([](MeasureOp measure) {
            return getFusedStores(measure).empty() ? WalkResult::interrupt()
                                                   : WalkResult::advance();
          })
          .wasInterrupted()) {
    state.dynamicResults = false;
  }
  return success();
}

namespace {

/// Converts `cbit.alloc` to static result pointers or register storage.
///
/// Direct constant-index measurements and reads need no storage. Other
/// Adaptive registers use result arrays or Boolean storage for computed bits.
struct ConvertCBitAllocOp final : StatefulOpConversionPattern<cbit::AllocOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(cbit::AllocOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();
    auto& reg = state.lookupRegister(op);

    auto loc = op.getLoc();
    auto* ctx = op.getContext();
    auto ptrType = LLVM::LLVMPointerType::get(ctx);

    const OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(state.entryBlock->getTerminator());

    if (!reg.record && op->use_empty()) {
      rewriter.eraseOp(op);
      return success();
    }
    if (reg.staticResults) {
      for (int64_t index = 0; index < reg.size; ++index) {
        reg.results.push_back(
            createPointerFromIndex(rewriter, loc, reg.resultOffset + index));
      }
      rewriter.eraseOp(op);
      return success();
    }

    if (!reg.record || reg.booleanStorage) {
      auto size = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(),
                                           reg.size);
      auto i1Type = rewriter.getI1Type();
      auto storage =
          LLVM::AllocaOp::create(rewriter, loc, ptrType, i1Type, size)
              .getResult();
      reg.array = storage;
      if (op.getInitialization() == cbit::Initialization::Zero) {
        rewriter.setInsertionPoint(op);
        auto zero = LLVM::ZeroOp::create(
            rewriter, loc,
            LLVM::LLVMArrayType::get(i1Type, op.getType().getWidth()));
        LLVM::StoreOp::create(rewriter, loc, zero, storage);
      }
      rewriter.replaceOp(op, storage);
      return success();
    }

    if (state.dynamicResults) {
      auto size = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(),
                                           reg.size);
      reg.array = allocateArray(op, size, QIR_RESULT_ARRAY_ALLOC, rewriter);
      if (!reg.array) {
        return failure();
      }
      rewriter.setInsertionPoint(state.outputBlock->getTerminator());
      if (!createCall(rewriter, op, QIR_RESULT_ARRAY_RELEASE,
                      {size, reg.array})) {
        return failure();
      }
    } else {
      reg.array = createPointerArray(rewriter, loc, reg.resultOffset, reg.size,
                                     QIR_RESULT_STORE_ATTR);
    }
    rewriter.replaceOp(op, reg.array);
    return success();
  }
};

/// Converts a one-dimensional qubit-register `memref.alloc`.
///
/// Constant-index loads use static IDs. Targets without dynamic allocation
/// use a local pointer array for runtime-indexed registers.
struct ConvertMemRefAllocOp final
    : StatefulOpConversionPattern<memref::AllocOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::AllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto type = op.getType();
    if (type.getShape().size() != 1) {
      return rewriter.notifyMatchFailure(
          op, "Only one-dimensional registers are supported");
    }
    auto& state = getState();
    auto loc = op.getLoc();
    if (state.profile == QIRProfile::Base) {
      // Base assigns qubits on first use.
      state.registerQubits.try_emplace(op.getResult());
      rewriter.eraseOp(op);
      return success();
    }
    const auto constant = [&](int64_t n) {
      return LLVM::ConstantOp::create(rewriter, loc, rewriter.getI64Type(), n)
          .getResult();
    };
    auto it = state.registerQubits.find(op.getResult());
    const bool direct = it != state.registerQubits.end();
    const auto width =
        direct ? static_cast<int64_t>(it->second.size()) : type.getDimSize(0);
    Value array;
    if (state.dynamicQubits) {
      auto size = ShapedType::isDynamic(width)
                      ? adaptor.getDynamicSizes().front()
                      : constant(width);
      array = allocateArray(op, size, QIR_QUBIT_ARRAY_ALLOC, rewriter);
      if (!array) {
        return failure();
      }
      // Retain the size for releases through shape casts.
      state.qregSizes.try_emplace(array, size);
    }
    if (direct) {
      // Preserve wire order and compact sparse registers in both modes.
      auto indices = llvm::to_vector(llvm::make_first_range(it->second));
      llvm::sort(indices);
      for (auto [slot, index] : llvm::enumerate(indices)) {
        it->second.at(index) =
            array ? loadPointer(op, array, constant(static_cast<int64_t>(slot)),
                                rewriter)
                  : allocateStaticQubit(state, loc, rewriter);
      }
    } else if (!array) {
      if (width > std::numeric_limits<int64_t>::max() - state.nextQubit) {
        return op.emitError("static qubit IDs exceed the supported range");
      }
      array = createPointerArray(rewriter, loc, state.nextQubit, width,
                                 QIR_QUBIT_STORE_ATTR);
      state.nextQubit += width;
    }
    if (array) {
      rewriter.replaceOp(op, array);
    } else {
      rewriter.eraseOp(op);
    }
    return success();
  }
};

/// Converts a qubit-register `memref.load` to a static qubit or a load from
/// register storage.
struct ConvertMemRefLoadOp final : StatefulOpConversionPattern<memref::LoadOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto shape = op.getMemref().getType().getShape();
    if (shape.size() != 1) {
      return rewriter.notifyMatchFailure(
          op, "Only one-dimensional registers are supported");
    }
    auto& state = getState();
    auto it = state.registerQubits.find(op.getMemref());
    const auto index = getConstantIntValue(op.getIndices().front());
    if (state.profile == QIRProfile::Base &&
        (it == state.registerQubits.end() || !index ||
         ShapedType::isDynamic(shape.front()))) {
      return op.emitError("QIR Base Profile requires constant indices into "
                          "statically allocated qubit registers");
    }
    if (it != state.registerQubits.end()) {
      if (*index < 0 || *index >= shape.front()) {
        return op.emitError("qubit-register index is out of bounds");
      }
      auto& qubit = it->second[*index];
      if (!qubit) {
        qubit = allocateStaticQubit(state, op.getLoc(), rewriter);
      }
      rewriter.replaceOp(op, qubit);
      return success();
    }
    rewriter.replaceOp(op, loadPointer(op, adaptor.getMemref(),
                                       adaptor.getIndices().front(), rewriter));
    return success();
  }
};

/// Release a dynamically allocated qubit register.
struct ConvertMemRefDeallocOp final
    : StatefulOpConversionPattern<memref::DeallocOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::DeallocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (auto shape = op.getMemref().getType().getShape(); shape.size() != 1) {
      return rewriter.notifyMatchFailure(
          op, "Only one-dimensional registers are supported");
    }
    auto size = getState().qregSizes.lookup(adaptor.getMemref());
    if (size) {
      return replaceWithCall(rewriter, op, QIR_QUBIT_ARRAY_RELEASE,
                             {size, adaptor.getMemref()});
    }
    rewriter.eraseOp(op);
    return success();
  }
};

/// Allocate a qubit in the program's resource mode.
struct ConvertQCAllocOp final : StatefulOpConversionPattern<AllocOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(AllocOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();
    if (state.dynamicQubits) {
      auto ptrType = LLVM::LLVMPointerType::get(getContext());
      auto zero = LLVM::ZeroOp::create(rewriter, op.getLoc(), ptrType);
      return replaceWithCall(rewriter, op, QIR_QUBIT_ALLOC, zero.getResult(),
                             ptrType);
    }
    rewriter.replaceOp(op, allocateStaticQubit(state, op.getLoc(), rewriter));
    return success();
  }
};

/// Static qubits require no release.
struct ConvertQCDeallocOp final : StatefulOpConversionPattern<DeallocOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(DeallocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (getState().dynamicQubits) {
      return replaceWithCall(rewriter, op, QIR_QUBIT_RELEASE,
                             adaptor.getQubit());
    }
    rewriter.eraseOp(op);
    return success();
  }
};

/// Lowers measurements to static or register-backed result pointers.
///
/// Returned measurements use scalar IDs or register results. Adaptive
/// non-output measurements share a scratch result, and remaining SSA users
/// receive the measured bit through a read-result call.
struct ConvertQCMeasureOp final : StatefulOpConversionPattern<MeasureOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(MeasureOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();
    const bool base = state.profile == QIRProfile::Base;
    auto returnedResult = state.measuredResults.find(op);
    auto result = resolveRegisterMeasurement(state, op, rewriter);
    if (!result) {
      result = getResultPtr(state, op.getOperation(), rewriter);
    }

    if (returnedResult != state.measuredResults.end()) {
      returnedResult->second = result;
    }

    auto call =
        createCall(rewriter, op, QIR_MEASURE, {adaptor.getQubit(), result});
    if (!call ||
        failed(state.nameNativeCall(call, "measure", adaptor.getQubit()))) {
      return failure();
    }

    // Read the result only for users other than fused stores.
    if (base || llvm::all_of(op->getUsers(), [](Operation* user) {
          return user->hasAttr(QIR_FUSED_STORE_ATTR);
        })) {
      rewriter.eraseOp(op);
      return success();
    }
    return replaceWithCall(rewriter, op, QIR_READ_RESULT, result,
                           rewriter.getI1Type());
  }
};

} // namespace
} // namespace lowering

//===----------------------------------------------------------------------===//
// Block layout
//===----------------------------------------------------------------------===//

/// Place initialization and constants before the original body. Both profiles
/// record outputs at the sole return. Base also isolates terminal measurements.
static void ensureBlocks(LLVM::LLVMFuncOp main, LoweringState& state) {
  auto* body = &main.front();
  auto* exit = &*llvm::find_if(main.getBlocks(), [](Block& block) {
    return isa<LLVM::ReturnOp>(block.getTerminator());
  });
  OpBuilder builder(main.getBody());
  state.entryBlock = builder.createBlock(body);
  for (auto& block : main.getBlocks()) {
    if (&block == state.entryBlock) {
      continue;
    }
    for (auto& op : llvm::make_early_inc_range(block)) {
      if (op.hasTrait<OpTrait::ConstantLike>()) {
        op.moveBefore(state.entryBlock, state.entryBlock->end());
      }
    }
  }
  LLVM::BrOp::create(builder, main.getLoc(), body);
  state.outputBlock = exit->splitBlock(exit->getTerminator());
  if (state.profile == QIRProfile::Base) {
    state.measurementsBlock = builder.createBlock(state.outputBlock);
    LLVM::BrOp::create(builder, main.getLoc(), state.outputBlock);
  }
  builder.setInsertionPointToEnd(exit);
  LLVM::BrOp::create(builder, main.getLoc(),
                     state.measurementsBlock != nullptr
                         ? state.measurementsBlock
                         : state.outputBlock);
}

//===----------------------------------------------------------------------===//
// Adaptive Profile
//===----------------------------------------------------------------------===//

namespace adaptive {

using namespace qc;
using namespace qir;
using lowering::loadPointer;

namespace {

constexpr uint32_t LOCAL_CBIT_REGISTER = 1U;
constexpr uint32_t RETURNED_CBIT_REGISTER = 2U;
constexpr uint32_t MIXED_CBIT_REGISTER =
    LOCAL_CBIT_REGISTER | RETURNED_CBIT_REGISTER;

} // namespace

static LogicalResult prepareCBitRegisterAccesses(Operation* moduleOp,
                                                 LoweringState& state) {
  // Output recording and fused stores need no register-access analysis.
  if (llvm::none_of(state.cregs, [&](const auto& entry) {
        const auto& reg = entry.second;
        return reg.record && !reg.booleanStorage && !reg.staticResults &&
               llvm::any_of(entry.first->getUsers(), [](Operation* user) {
                 return !user->hasAttr(QIR_FUSED_STORE_ATTR);
               });
      })) {
    return success();
  }
  DenseMap<Value, SmallVector<Value>> forwardedRegisters;
  SmallVector<std::pair<Operation*, Value>> accesses;
  moduleOp->walk([&](Operation* op) {
    if (auto load = dyn_cast<cbit::LoadOp>(op)) {
      accesses.emplace_back(op, load.getReg());
    } else if (auto store = dyn_cast<cbit::StoreOp>(op)) {
      if (!op->hasAttr(QIR_FUSED_STORE_ATTR)) {
        accesses.emplace_back(op, store.getReg());
      }
    } else {
      visitForwardedCBitRegisters(op, [&](Value source, Value dest) {
        forwardedRegisters[source].push_back(dest);
      });
    }
  });

  DenseMap<Value, uint32_t> representations;
  SmallVector<Value> worklist;
  for (const auto& [allocation, reg] : state.cregs) {
    auto value = allocation->getResult(0);
    representations[value] = reg.record && !reg.booleanStorage
                                 ? RETURNED_CBIT_REGISTER
                                 : LOCAL_CBIT_REGISTER;
    worklist.push_back(value);
  }

  while (!worklist.empty()) {
    auto source = worklist.pop_back_val();
    const auto it = forwardedRegisters.find(source);
    if (it == forwardedRegisters.end()) {
      continue;
    }
    for (auto destination : it->second) {
      auto& representation = representations[destination];
      const auto merged = representation | representations.lookup(source);
      if (merged != representation) {
        representation = merged;
        worklist.push_back(destination);
      }
    }
  }

  bool hasInvalidAccess = false;
  for (auto [op, reg] : accesses) {
    const auto representation = representations.lookup(reg);
    if (representation == MIXED_CBIT_REGISTER) {
      op->emitOpError("adaptive QIR conversion cannot merge returned and "
                      "local CBit registers");
      hasInvalidAccess = true;
    } else if (representation == RETURNED_CBIT_REGISTER) {
      if (isa<cbit::StoreOp>(op) && !state.useWritableResults) {
        op->emitOpError("adaptive QIR conversion does not support "
                        "non-measurement writes to returned CBit registers");
        hasInvalidAccess = true;
      } else {
        state.returnedCBitAccesses.insert(op);
      }
    }
  }
  return success(!hasInvalidAccess);
}

namespace {

struct ConvertCBitLoadOp final : StatefulOpConversionPattern<cbit::LoadOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(cbit::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto& state = getState();
    if (auto alloc = op.getReg().getDefiningOp<cbit::AllocOp>()) {
      const auto& reg = state.lookupRegister(alloc);
      if (reg.staticResults) {
        auto result = reg.results[static_cast<size_t>(
            *getConstantIntValue(op.getIndex()))];
        return lowering::replaceWithCall(rewriter, op, QIR_READ_RESULT, result,
                                         rewriter.getI1Type());
      }
    }
    if (state.returnedCBitAccesses.contains(op)) {
      auto result =
          loadPointer(op, adaptor.getReg(), adaptor.getIndex(), rewriter);
      return lowering::replaceWithCall(rewriter, op, QIR_READ_RESULT, result,
                                       rewriter.getI1Type());
    }
    auto ptrType = LLVM::LLVMPointerType::get(getContext());
    auto element = LLVM::GEPOp::create(rewriter, op.getLoc(), ptrType,
                                       rewriter.getI1Type(), adaptor.getReg(),
                                       ValueRange{adaptor.getIndex()});
    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, rewriter.getI1Type(),
                                              element);
    return success();
  }
};

struct ConvertCBitStoreOp final : StatefulOpConversionPattern<cbit::StoreOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(cbit::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (getState().returnedCBitAccesses.contains(op.getOperation())) {
      auto result =
          loadPointer(op, adaptor.getReg(), adaptor.getIndex(), rewriter);
      return lowering::replaceWithCall(rewriter, op, QIR_WRITE_RESULT,
                                       {adaptor.getValue(), result});
    }
    if (op->hasAttr(QIR_FUSED_STORE_ATTR)) {
      // The measurement pattern owns this store.
      return failure();
    }
    const auto ptrType = LLVM::LLVMPointerType::get(getContext());
    auto elementptr = LLVM::GEPOp::create(
        rewriter, op.getLoc(), ptrType, rewriter.getI1Type(), adaptor.getReg(),
        ValueRange{adaptor.getIndex()});
    LLVM::StoreOp::create(rewriter, op.getLoc(), adaptor.getValue(),
                          elementptr);
    rewriter.eraseOp(op);
    return success();
  }
};

/// Allocate local storage for qubit references without allocating qubits.
struct ConvertQubitAllocaOp final : OpConversionPattern<memref::AllocaOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::AllocaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto type = op.getType();
    if (type.getRank() != 1 || !isa<QubitType>(type.getElementType())) {
      return failure();
    }
    auto ptrType = LLVM::LLVMPointerType::get(op.getContext());
    auto size = type.hasStaticShape()
                    ? LLVM::ConstantOp::create(rewriter, op.getLoc(),
                                               rewriter.getI64Type(),
                                               type.getNumElements())
                          .getResult()
                    : adaptor.getDynamicSizes().front();
    rewriter.replaceOpWithNewOp<LLVM::AllocaOp>(op, ptrType, ptrType, size);
    return success();
  }
};

/// Shape casts retain the same reference buffer and quantum allocation size.
struct ConvertQubitCastOp final : OpConversionPattern<memref::CastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::CastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto type = dyn_cast<MemRefType>(op.getType());
    if (!type || type.getRank() != 1 ||
        !isa<QubitType>(type.getElementType())) {
      return failure();
    }
    rewriter.replaceOp(op, adaptor.getSource());
    return success();
  }
};

/// Store a qubit reference in a register slot.
struct ConvertQubitStoreOp final : OpConversionPattern<memref::StoreOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto type = op.getMemref().getType();
    if (type.getRank() != 1 || !isa<QubitType>(type.getElementType())) {
      return failure();
    }
    auto ptrType = LLVM::LLVMPointerType::get(op.getContext());
    auto address =
        LLVM::GEPOp::create(rewriter, op.getLoc(), ptrType, ptrType,
                            adaptor.getMemref(), adaptor.getIndices()[0]);
    auto store = rewriter.replaceOpWithNewOp<LLVM::StoreOp>(
        op, adaptor.getValue(), address);
    store->setAttr(QIR_QUBIT_STORE_ATTR, rewriter.getUnitAttr());
    return success();
  }
};

/// Lower an explicit reset and retain the target's native operation name.
struct ConvertQCResetOp final : StatefulOpConversionPattern<ResetOp> {
  using StatefulOpConversionPattern::StatefulOpConversionPattern;

  LogicalResult
  matchAndRewrite(ResetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto call =
        lowering::createCall(rewriter, op, QIR_RESET, adaptor.getOperands());
    if (!call ||
        failed(getState().nameNativeCall(call, "reset", adaptor.getQubit()))) {
      return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

/// Lower structured control flow to the cf dialect before function conversion.
///
/// Lowering a parent first keeps its region terminators in place. Lowering the
/// last construct of a block first means each block split moves only the
/// operations up to the next construct; a dialect conversion would record every
/// moved operation, which is quadratic in the number of constructs per block.
static LogicalResult lowerStructuredControlFlow(ModuleOp moduleOp,
                                                ConversionTarget& target) {
  RewritePatternSet patterns(moduleOp.getContext());
  target.addIllegalDialect<scf::SCFDialect>();
  target.addLegalDialect<cf::ControlFlowDialect, arith::ArithDialect>();
  populateSCFToControlFlowConversionPatterns(patterns);
  const FrozenRewritePatternSet frozen(std::move(patterns));
  PatternApplicator applicator(frozen);
  applicator.applyDefaultCostModel();
  SmallVector<Operation*> ops;
  moduleOp->walk<WalkOrder::PreOrder, ReverseIterator>([&](Operation* op) {
    if (isa<scf::SCFDialect>(op->getDialect()) &&
        !op->hasTrait<OpTrait::IsTerminator>()) {
      ops.push_back(op);
    }
  });
  PatternRewriter rewriter(moduleOp.getContext());
  // Scoped registers are released in their allocating block. Reclaim their
  // pointer arrays together before SCF lowering splits that block.
  moduleOp.walk([&](Block* block) {
    if (block->isEntryBlock() && isa<func::FuncOp>(block->getParentOp())) {
      return;
    }
    for (auto alloc : block->getOps<memref::AllocOp>()) {
      if (!isa<qc::QubitType>(alloc.getType().getElementType())) {
        continue;
      }
      // Outside an automatic allocation scope, other stack allocations can
      // outlive this block. Leave their lifetime to the enclosing scope.
      if (!isa<scf::ForOp>(block->getParentOp()) &&
          block
              ->walk([](Operation* op) {
                return isa<memref::AllocaOp, cbit::AllocOp, LLVM::AllocaOp>(op)
                           ? WalkResult::interrupt()
                           : WalkResult::advance();
              })
              .wasInterrupted()) {
        return;
      }
      rewriter.setInsertionPoint(alloc);
      auto saved = LLVM::StackSaveOp::create(
          rewriter, alloc.getLoc(),
          LLVM::LLVMPointerType::get(alloc.getContext()));
      rewriter.setInsertionPoint(block->getTerminator());
      LLVM::StackRestoreOp::create(rewriter, alloc.getLoc(), saved);
      break;
    }
  });
  for (auto* op : ops) {
    rewriter.setInsertionPoint(op);
    if (failed(applicator.matchAndRewrite(op, rewriter))) {
      return op->emitOpError("cannot be lowered to unstructured control flow");
    }
  }
  return success();
}

} // namespace adaptive

/// Populates the resource, measurement and profile-specific patterns.
static void populatePatterns(RewritePatternSet& patterns,
                             QCToQIRTypeConverter& typeConverter,
                             MLIRContext* ctx, LoweringState& state) {
  patterns.add<lowering::ConvertCBitAllocOp, lowering::ConvertMemRefAllocOp,
               lowering::ConvertMemRefLoadOp, lowering::ConvertMemRefDeallocOp,
               lowering::ConvertQCAllocOp, lowering::ConvertQCDeallocOp,
               lowering::ConvertQCMeasureOp>(typeConverter, ctx, &state);
  if (state.profile == QIRProfile::Base) {
    return;
  }
  patterns.add<adaptive::ConvertQubitAllocaOp, adaptive::ConvertQubitStoreOp,
               adaptive::ConvertQubitCastOp>(typeConverter, ctx);
  patterns.add<adaptive::ConvertCBitLoadOp, adaptive::ConvertCBitStoreOp,
               adaptive::ConvertQCResetOp>(typeConverter, ctx, &state);
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

namespace {

/// Lower supported QC operations to QIR runtime calls and LLVM IR.
///
/// Matching target payloads are checked before and after lowering.
struct QCToQIR final : impl::QCToQIRBase<QCToQIR> {
  using QCToQIRBase::QCToQIRBase;

  void getDependentDialects(DialectRegistry& registry) const override {
    QCToQIRBase::getDependentDialects(registry);
    registerQIRClassicalTensorDialects(registry);
    mqt::createPromoteClassicalMemory()->getDependentDialects(registry);
    mqt::createLegalizeControlFlow()->getDependentDialects(registry);
  }

protected:
  void runOnOperation() override {
    if (failed(lower())) {
      signalPassFailure();
    }
  }

private:
  LogicalResult lower() {
    MLIRContext* ctx = &getContext();
    auto moduleOp = getOperation();
    const bool adaptive = profile == QIRProfile::Adaptive;
    if (failed(adaptive ? mqt::verifyQuantumAllocations(moduleOp)
                        : mqt::verifyEntryBlockQuantumAllocations(moduleOp)) ||
        failed(qc::verifyQuantumReleaseOrder(moduleOp))) {
      return failure();
    }
    // QIR has no qubit layout metadata.
    moduleOp->removeAttr(mqt::kLayoutAttr);
    auto entryPoint = mqt::getEntryPoint(moduleOp);
    if (!entryPoint) {
      return moduleOp->emitError("no main function with mqt.entry_point found");
    }
    if (entryPoint.getNumArguments() != 0) {
      return entryPoint.emitError(
          "QIR entry points do not support arguments; bind program parameters "
          "before lowering");
    }
    if (!adaptive && !entryPoint.getBody().hasOneBlock()) {
      return entryPoint.emitError(
          "QIR Base Profile requires a single-block entry function");
    }
    auto entryPointName = entryPoint.getSymNameAttr();
    const TargetEnvironment* environment = nullptr;
    if (moduleOp->hasAttr(mqt::TargetEnvAttr::name)) {
      const auto& attached = getAnalysis<TargetEnvironmentAnalysis>();
      if (!attached) {
        return moduleOp.emitError(attached.error());
      }
      environment = &attached.environment();
    }
    IRRewriter rewriter(ctx);
    if (failed(environment != nullptr && environment->dropsGlobalPhases()
                   ? mqt::normalizeAndDropEntryPhase(moduleOp, rewriter)
                   : mqt::normalizeGlobalPhases(moduleOp, rewriter))) {
      return failure();
    }
    const auto run = [&](OpPassManager& pm) {
      return runPipeline(pm, moduleOp);
    };
    LoweringState state;
    state.profile = profile;
    auto payload = prepareQIRTarget(moduleOp, profile, state, run, environment);
    if (failed(payload)) {
      return failure();
    }
    ConversionTarget target(*ctx);
    QCToQIRTypeConverter typeConverter(ctx);
    target.addLegalDialect<LLVM::LLVMDialect>();
    target.addLegalDialect<tensor::TensorDialect,
                           bufferization::BufferizationDialect>();

    if (adaptive) {
      prepareAdaptiveResources(moduleOp, entryPoint.front(), state, *payload);
      RewritePatternSet patterns(ctx);
      cbit::populateCBitDecompositionPatterns(patterns);
      walkAndApplyPatterns(moduleOp,
                           FrozenRewritePatternSet(std::move(patterns)));
    }
    if (failed(prepareClassicalResults(moduleOp, state,
                                       /*allowComputedOutputs=*/adaptive))) {
      return failure();
    }
    if (failed(lowering::reserveRegisterResults(moduleOp, state)) ||
        (adaptive &&
         (failed(adaptive::lowerStructuredControlFlow(moduleOp, target)) ||
          failed(adaptive::prepareCBitRegisterAccesses(moduleOp, state))))) {
      return failure();
    }

    {
      RewritePatternSet patterns(ctx);
      target.addIllegalDialect<func::FuncDialect>();
      populateFuncToLLVMConversionPatterns(typeConverter, patterns);
      if (failed(
              applyPartialConversion(moduleOp, target, std::move(patterns)))) {
        return failure();
      }
    }

    auto main = moduleOp.lookupSymbol<LLVM::LLVMFuncOp>(entryPointName);
    assert(main && "function conversion keeps the entry point");
    main.setPassthroughAttr(
        ArrayAttr::get(ctx, {StringAttr::get(ctx, ::qir::ENTRY_POINT_ATTR)}));
    mqt::removeEntryPoint(main);
    ensureBlocks(main, state);
    if (failed(addInitialize(main, ctx, state))) {
      return failure();
    }

    {
      RewritePatternSet patterns(ctx);
      target.addIllegalDialect<cbit::CBitDialect, qc::QCDialect,
                               scf::SCFDialect>();
      // Defer classical memory and index types to final MemRef-to-LLVM
      // lowering.
      target.addDynamicallyLegalDialect<memref::MemRefDialect>(
          [](Operation* op) {
            return llvm::none_of(
                llvm::concat<Type>(op->getOperandTypes(), op->getResultTypes()),
                isQubitRegister);
          });
      populateQCToQIRPatterns(patterns, typeConverter, ctx, state);
      populatePatterns(patterns, typeConverter, ctx, state);
      if (failed(
              applyPartialConversion(moduleOp, target, std::move(patterns)))) {
        return failure();
      }
    }
    if (failed(addOutputRecording(main, ctx, state)) ||
        failed(finalizeQIRConversion(moduleOp, target, typeConverter))) {
      return failure();
    }
    if (!adaptive) {
      // Reconcile argument casts before comparing canonical qubit pointers.
      auto& body = *std::next(main.getBody().begin());
      if (failed(
              qir::moveTerminalMeasurements(body, *state.measurementsBlock))) {
        return failure();
      }
    }
    return finalizeQIRMetadata(moduleOp, profile, *payload, run);
  }
};

} // namespace

} // namespace mlir
