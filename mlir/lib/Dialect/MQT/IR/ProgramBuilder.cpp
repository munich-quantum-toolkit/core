/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/MQT/IR/ProgramBuilder.h"

#include "mqt/Dialect/CBit/IR/CBitAttributes.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>
#include <variant>

namespace mlir::mqt {
ProgramBuilder::ProgramBuilder(MLIRContext* context, StringRef fileName)
    : ImplicitLocOpBuilder(FileLineColLoc::get(context, fileName, 1, 1),
                           context),
      moduleOp_(ModuleOp::create(*this)) {
  context->loadDialect<cbit::CBitDialect, func::FuncDialect, MQTDialect>();
  setInsertionPointToStart(moduleOp_->getBody());
  auto mainFunc = func::FuncOp::create(*this, "main", getFunctionType({}, {}));
  setEntryPoint(mainFunc);
  setInsertionPointToStart(mainFunc.addEntryBlock());
}

void ProgramBuilder::checkFinalized() const {
  if (!moduleOp_) {
    llvm::reportFatalUsageError("Program builder has been finalized");
  }
}

void ProgramBuilder::ensureAllocationMode(AllocationMode requestedMode) {
  if (requestedMode == AllocationMode::Dynamic) {
    auto* block = getInsertionBlock();
    auto function = dyn_cast_or_null<func::FuncOp>(
        block != nullptr ? block->getParentOp() : nullptr);
    if (!function || block != &function.getBody().front()) {
      llvm::reportFatalUsageError(
          "Dynamic qubit allocation requires the entry block of a function");
    }
  }
  if (allocationMode_ != AllocationMode::Unset &&
      allocationMode_ != requestedMode) {
    llvm::reportFatalUsageError(
        requestedMode == AllocationMode::Dynamic
            ? "Cannot mix static and dynamic qubit allocation modes"
            : "Cannot mix dynamic and static qubit allocation modes");
  }
  allocationMode_ = requestedMode;
}

func::FuncOp ProgramBuilder::beginFunction(StringRef name,
                                           TypeRange argumentTypes) {
  checkFinalized();
  auto moduleOp = *moduleOp_;
  auto mainFunc = getEntryPoint(moduleOp);
  if (!mainFunc) {
    llvm::reportFatalUsageError("Could not find entry-point function");
  }
  if (SymbolTable::lookupSymbolIn(moduleOp, name) != nullptr) {
    llvm::reportFatalUsageError("Function name is already defined");
  }

  setInsertionPoint(mainFunc);
  auto function = func::FuncOp::create(
      *this, name, getFunctionType(argumentTypes, TypeRange{}));
  function.setPrivate();
  setInsertionPointToStart(function.addEntryBlock());
  return function;
}

void ProgramBuilder::checkCall(func::FuncOp callee, ValueRange operands) const {
  checkFinalized();
  if (callee->getParentOp() != moduleOp_.get().getOperation() ||
      callee.getArgumentTypes() != operands.getTypes()) {
    llvm::reportFatalUsageError(
        "Call operands must match a function in the current module");
  }
}

Value ProgramBuilder::boolConstant(bool value) {
  checkFinalized();
  return arith::ConstantOp::create(*this, getBoolAttr(value)).getResult();
}

Value ProgramBuilder::intConstant(int64_t value) {
  checkFinalized();
  return arith::ConstantOp::create(*this, getI64IntegerAttr(value)).getResult();
}

Value ProgramBuilder::floatConstant(double value) {
  checkFinalized();
  return arith::ConstantOp::create(*this, getF64FloatAttr(value)).getResult();
}

Value ProgramBuilder::fixedAngleCast(Value ticks, Type result) {
  checkFinalized();
  const auto isFixed = [](Type type) {
    return type.isSignlessInteger() && type.getIntOrFloatBitWidth() != 0 &&
           type.getIntOrFloatBitWidth() <= MAX_FIXED_ANGLE_WIDTH;
  };
  auto source = ticks.getType();
  if (!isFixed(source) || (!result.isF64() && !isFixed(result))) {
    llvm::reportFatalUsageError(
        "Expected fixed angles of 1 to 52 bits or an f64 result");
  }
  if (source == result) {
    return ticks;
  }
  const auto width = source.getIntOrFloatBitWidth();
  if (result.isF64()) {
    auto count = createOrFold<arith::UIToFPOp>(result, ticks);
    return createOrFold<arith::MulFOp>(count,
                                       floatConstant(fixedAngleStep(width)));
  }
  const auto target = result.getIntOrFloatBitWidth();
  if (width < target) {
    auto extended = createOrFold<arith::ExtUIOp>(result, ticks);
    auto shift = arith::ConstantIntOp::create(*this, result, target - width);
    return createOrFold<arith::ShLIOp>(extended, shift);
  }
  // Add half a tick, less one for an even retained tick, then truncate.
  const auto shift = width - target;
  auto amount = arith::ConstantIntOp::create(*this, source, shift);
  auto retained = createOrFold<arith::ShRUIOp>(ticks, amount);
  auto one = arith::ConstantIntOp::create(*this, source, 1);
  auto odd = createOrFold<arith::AndIOp>(retained, one);
  auto bias = arith::ConstantIntOp::create(*this, source, llvm::maxIntN(shift));
  auto adjusted = createOrFold<arith::AddIOp>(
      ticks, createOrFold<arith::AddIOp>(bias, odd));
  return createOrFold<arith::TruncIOp>(
      result, createOrFold<arith::ShRUIOp>(adjusted, amount));
}

Value ProgramBuilder::allocClassicalBitRegister(
    int64_t size, StringRef name, cbit::Initialization initialization) {
  checkFinalized();

  if (size <= 0) {
    llvm::reportFatalUsageError("Size must be positive");
  }

  const auto type = cbit::RegisterType::get(getContext(), size);
  auto alloc = cbit::AllocOp::create(*this, type, initialization);
  if (!name.empty()) {
    getContext()
        ->getLoadedDialect<MQTDialect>()
        ->getRegisterNameAttrHelper()
        .setAttr(alloc, getStringAttr(name));
  }
  return alloc.getResult();
}

Value ProgramBuilder::loadClassicalBit(
    Value reg, const std::variant<int64_t, Value>& index) {
  checkFinalized();
  cbit::validateStaticRegisterIndex(reg, index);
  auto indexValue = variantToValue(*this, getLoc(), index);
  return cbit::LoadOp::create(*this, getI1Type(), reg, indexValue).getResult();
}

void ProgramBuilder::storeClassicalBit(
    Value value, Value reg, const std::variant<int64_t, Value>& index) {
  checkFinalized();
  cbit::validateStaticRegisterIndex(reg, index);
  auto indexValue = variantToValue(*this, getLoc(), index);
  cbit::StoreOp::create(*this, value, reg, indexValue);
}

OwningOpRef<ModuleOp>
ProgramBuilder::finishProgram(ValueRange returnValues,
                              function_ref<void()> releaseQubits) {
  checkFinalized();
  auto mainFunc = getEntryPoint(*moduleOp_);
  if (!mainFunc) {
    llvm::reportFatalUsageError("Could not find entry-point function");
  }
  if (getInsertionBlock() != &mainFunc.getBody().front()) {
    llvm::reportFatalUsageError(
        "Insertion point is not in entry block of main function");
  }

  mainFunc.setType(
      getFunctionType(mainFunc.getArgumentTypes(), returnValues.getTypes()));
  if (failed(verifyEntryPointResults(mainFunc))) {
    llvm::reportFatalUsageError(
        "Entry-point function cannot return quantum values");
  }

  releaseQubits();
  func::ReturnOp::create(*this, returnValues);
  return moduleOp_.release();
}
} // namespace mlir::mqt
