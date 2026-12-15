/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QIR/Utils/QIRUtils.h"

#include "mqt/Dialect/QIR/QIRDefinitions.h"

#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>
#include <cstdint>
#include <limits>
#include <string>

namespace mlir::qir {

void removeUnusedDeclarations(ModuleOp moduleOp, StringRef prefix) {
  DenseSet<StringAttr> referencedSymbols;
  const auto record = [&](Attribute attribute) {
    attribute.walk([&](SymbolRefAttr reference) {
      referencedSymbols.insert(reference.getRootReference());
    });
  };
  moduleOp.getBodyRegion().walk([&](Operation* operation) {
    // Materializing call properties dominates the walk. The callee is the
    // only symbol a call's properties reference.
    if (auto call = dyn_cast<LLVM::CallOp>(operation)) {
      if (auto callee = call.getCalleeAttr()) {
        referencedSymbols.insert(callee.getAttr());
      }
      record(operation->getDiscardableAttrDictionary());
      return;
    }
    record(operation->getAttrDictionary());
  });
  for (auto function :
       llvm::make_early_inc_range(moduleOp.getOps<LLVM::LLVMFuncOp>())) {
    if (function.isExternal() && function.getName().starts_with(prefix) &&
        !referencedSymbols.contains(function.getSymNameAttr())) {
      function.erase();
    }
  }
}

void normalizeQIRModuleFlags(llvm::Module& moduleOp) {
  // MLIR exports integer flags as i32; QIR specifies narrower types.
  for (const auto& [key, bitWidth, capability] : ::qir::MODULE_FLAGS) {
    if (bitWidth == 0 || bitWidth == 32) {
      continue;
    }
    if (auto* flag = moduleOp.getModuleFlag(key)) {
      const auto* integer = llvm::mdconst::dyn_extract<llvm::ConstantInt>(flag);
      moduleOp.setModuleFlag(
          llvm::Module::Error, key,
          llvm::ConstantInt::get(
              llvm::IntegerType::get(moduleOp.getContext(), bitWidth),
              integer != nullptr ? integer->getZExtValue() : 0));
    }
  }
}

LLVM::CallOp emitQISCall(OpBuilder& builder, Operation* anchor,
                         const Location loc, ValueRange parameters,
                         ValueRange controls, ValueRange targets,
                         const StringRef fnName) {
  const auto ptrType = LLVM::LLVMPointerType::get(builder.getContext());
  const auto voidType = LLVM::LLVMVoidType::get(builder.getContext());
  const auto isGenericControlled =
      fnName.ends_with("__ctl") || fnName.ends_with("__ctladj");

  if (!isGenericControlled) {
    SmallVector<Value> operands;
    operands.reserve(parameters.size() + controls.size() + targets.size());
    operands.append(parameters.begin(), parameters.end());
    operands.append(controls.begin(), controls.end());
    operands.append(targets.begin(), targets.end());

    const auto signature = LLVM::LLVMFunctionType::get(
        voidType, llvm::to_vector(ValueRange(operands).getTypes()));
    auto declaration =
        getOrCreateFunctionDeclaration(builder, anchor, fnName, signature);
    return declaration
               ? LLVM::CallOp::create(builder, loc, declaration, operands)
               : LLVM::CallOp{};
  }
  assert(!controls.empty() &&
         "generic controlled specialization requires controls");

  const auto i32Type = builder.getI32Type();
  const auto i64Type = builder.getI64Type();
  const auto layout = DataLayout::closest(anchor);
  const auto pointerSize = layout.getTypeSize(ptrType);
  assert(!pointerSize.isScalable() && "pointer size must be fixed");
  const auto pointerBytes = pointerSize.getFixedValue();
  assert(pointerBytes <= std::numeric_limits<uint32_t>::max());

  const auto arrayCreateType =
      LLVM::LLVMFunctionType::get(ptrType, {i32Type, i64Type});
  auto arrayCreate = getOrCreateFunctionDeclaration(
      builder, anchor, QIR_ARRAY_CREATE, arrayCreateType);
  if (!arrayCreate) {
    return {};
  }
  auto elementSize =
      LLVM::ConstantOp::create(
          builder, loc,
          builder.getI32IntegerAttr(static_cast<int32_t>(pointerBytes)))
          .getResult();
  auto controlCount =
      LLVM::ConstantOp::create(
          builder, loc,
          builder.getI64IntegerAttr(static_cast<int64_t>(controls.size())))
          .getResult();
  auto controlArray =
      LLVM::CallOp::create(builder, loc, arrayCreate,
                           ValueRange{elementSize, controlCount})
          .getResult();

  const auto arrayElementType =
      LLVM::LLVMFunctionType::get(ptrType, {ptrType, i64Type});
  auto arrayElement = getOrCreateFunctionDeclaration(
      builder, anchor, QIR_ARRAY_ELEMENT, arrayElementType);
  if (!arrayElement) {
    return {};
  }
  for (const auto& [index, control] : llvm::enumerate(controls)) {
    auto indexValue = LLVM::ConstantOp::create(builder, loc,
                                               builder.getI64IntegerAttr(
                                                   static_cast<int64_t>(index)))
                          .getResult();
    auto element = LLVM::CallOp::create(builder, loc, arrayElement,
                                        ValueRange{controlArray, indexValue})
                       .getResult();
    auto store = LLVM::StoreOp::create(builder, loc, control, element);
    store->setAttr(QIR_QUBIT_STORE_ATTR, builder.getUnitAttr());
  }

  const bool usesTuple = !parameters.empty() || targets.size() != 1;
  Value gateArgs;
  if (!usesTuple) {
    gateArgs = targets.front();
  } else {
    SmallVector<Value> payload;
    payload.reserve(parameters.size() + targets.size());
    payload.append(parameters.begin(), parameters.end());
    payload.append(targets.begin(), targets.end());

    const auto tupleType = LLVM::LLVMStructType::getLiteral(
        builder.getContext(), llvm::to_vector(ValueRange(payload).getTypes()));
    const auto tupleSize = layout.getTypeSize(tupleType);
    assert(!tupleSize.isScalable() && "QIR tuple size must be fixed");

    const auto tupleCreateType = LLVM::LLVMFunctionType::get(ptrType, i64Type);
    auto tupleCreate = getOrCreateFunctionDeclaration(
        builder, anchor, QIR_TUPLE_CREATE, tupleCreateType);
    if (!tupleCreate) {
      return {};
    }
    auto sizeValue =
        LLVM::ConstantOp::create(builder, loc,
                                 builder.getI64IntegerAttr(static_cast<int64_t>(
                                     tupleSize.getFixedValue())))
            .getResult();
    gateArgs =
        LLVM::CallOp::create(builder, loc, tupleCreate, sizeValue).getResult();

    for (const auto& [index, value] : llvm::enumerate(payload)) {
      const SmallVector<LLVM::GEPArg> indices{
          0,
          static_cast<int32_t>(index),
      };
      auto element = LLVM::GEPOp::create(builder, loc, ptrType, tupleType,
                                         gateArgs, indices)
                         .getResult();
      auto store = LLVM::StoreOp::create(builder, loc, value, element);
      if (index >= parameters.size()) {
        store->setAttr(QIR_QUBIT_STORE_ATTR, builder.getUnitAttr());
      }
    }
  }

  const auto controlledType =
      LLVM::LLVMFunctionType::get(voidType, {ptrType, ptrType});
  auto controlled =
      getOrCreateFunctionDeclaration(builder, anchor, fnName, controlledType);
  if (!controlled) {
    return {};
  }
  auto call = LLVM::CallOp::create(builder, loc, controlled,
                                   ValueRange{controlArray, gateArgs});

  const auto releaseType =
      LLVM::LLVMFunctionType::get(voidType, {ptrType, i32Type});
  auto decrement =
      LLVM::ConstantOp::create(builder, loc, builder.getI32IntegerAttr(-1))
          .getResult();
  if (usesTuple) {
    auto tupleRelease = getOrCreateFunctionDeclaration(
        builder, anchor, QIR_TUPLE_RELEASE, releaseType);
    if (!tupleRelease) {
      return {};
    }
    LLVM::CallOp::create(builder, loc, tupleRelease,
                         ValueRange{gateArgs, decrement});
  }
  auto arrayRelease = getOrCreateFunctionDeclaration(
      builder, anchor, QIR_ARRAY_RELEASE, releaseType);
  if (!arrayRelease) {
    return {};
  }
  LLVM::CallOp::create(builder, loc, arrayRelease,
                       ValueRange{controlArray, decrement});
  return call;
}

LLVM::LLVMFuncOp getMainFunction(Operation* op) {
  auto moduleOp = dyn_cast<ModuleOp>(op);
  if (!moduleOp) {
    moduleOp = op->getParentOfType<ModuleOp>();
  }
  if (!moduleOp) {
    return nullptr;
  }

  LLVM::LLVMFuncOp main;
  const auto entryPoint =
      StringAttr::get(op->getContext(), ::qir::ENTRY_POINT_ATTR);
  for (auto function : moduleOp.getOps<LLVM::LLVMFuncOp>()) {
    const auto passthrough = function.getPassthroughAttr();
    if (!passthrough || !llvm::is_contained(passthrough, entryPoint)) {
      continue;
    }
    if (main) {
      return nullptr;
    }
    main = function;
  }
  return main;
}

LLVM::LLVMFuncOp getOrCreateFunctionDeclaration(OpBuilder& builder,
                                                Operation* op, StringRef fnName,
                                                Type fnType) {
  auto moduleOp = dyn_cast<ModuleOp>(op);
  if (!moduleOp) {
    moduleOp = op->getParentOfType<ModuleOp>();
  }
  auto type = cast<LLVM::LLVMFunctionType>(fnType);
  auto declaration =
      LLVM::lookupOrCreateFn(builder, moduleOp, fnName, type.getParams(),
                             type.getReturnType(), type.isVarArg());
  if (failed(declaration) || !declaration->isExternal() ||
      declaration->getCConv() != LLVM::CConv::C) {
    op->emitError("conflicting QIR declaration: ") << fnName;
    return {};
  }
  auto function = *declaration;
  // Rebuilding argument attributes on every call dominates measurement-heavy
  // lowering, so set them only when they are missing.
  const auto ensureArgAttr = [&](unsigned index, StringRef name) {
    if (!function.getArgAttr(index, name)) {
      function.setArgAttr(index, name, builder.getUnitAttr());
    }
  };
  if (fnName == QIR_MEASURE || fnName == QIR_WRITE_RESULT) {
    ensureArgAttr(1, LLVM::LLVMDialect::getWriteOnlyAttrName());
  } else if (fnName == QIR_READ_RESULT) {
    ensureArgAttr(0, LLVM::LLVMDialect::getReadonlyAttrName());
  }
  if (fnName != QIR_MEASURE && fnName != QIR_RESET) {
    return function;
  }

  const auto irreversible = builder.getStringAttr(::qir::IRREVERSIBLE_ATTR);
  const auto passthrough = function->getAttrOfType<ArrayAttr>("passthrough");
  if (passthrough && llvm::is_contained(passthrough, irreversible)) {
    return function;
  }

  SmallVector<Attribute> entries;
  if (passthrough) {
    entries.append(passthrough.begin(), passthrough.end());
  }
  entries.push_back(irreversible);
  function->setAttr("passthrough", builder.getArrayAttr(entries));
  return function;
}

static LLVM::AddressOfOp createResultLabel(OpBuilder& builder,
                                           LLVM::LLVMFuncOp main, Location loc,
                                           SymbolTable& symbols,
                                           StringAttr name, StringRef label) {
  const OpBuilder::InsertionGuard guard(builder);
  auto moduleOp = main->getParentOfType<ModuleOp>();
  auto global = symbols.lookup<LLVM::GlobalOp>(name);
  auto initializer = builder.getStringAttr(label.str() + '\0');
  if (!global || !global.getConstant() || global.getAddrSpace() != 0 ||
      global.getValueAttr() != initializer) {
    builder.setInsertionPointToStart(moduleOp.getBody());
    global = LLVM::GlobalOp::create(
        builder, loc,
        LLVM::LLVMArrayType::get(builder.getI8Type(), label.size() + 1),
        /*isConstant=*/true, LLVM::Linkage::Internal, name, initializer);
    symbols.insert(global);
  }
  builder.setInsertionPointToStart(&main.front());
  return LLVM::AddressOfOp::create(builder, loc, global);
}

LLVM::AddressOfOp createResultLabel(OpBuilder& builder, Operation* op,
                                    StringRef label, StringRef symbolPrefix) {
  auto main = getMainFunction(op);
  if (!main) {
    llvm::reportFatalInternalError("Main function not found");
  }
  SymbolTable symbols(main->getParentOfType<ModuleOp>());
  auto name = builder.getStringAttr((symbolPrefix + "_" + label).str());
  return createResultLabel(builder, main, op->getLoc(), symbols, name, label);
}

Value createPointerFromIndex(OpBuilder& builder, const Location loc,
                             const int64_t index) {
  auto constantOp =
      LLVM::ConstantOp::create(builder, loc, builder.getI64IntegerAttr(index));
  auto intToPtrOp = LLVM::IntToPtrOp::create(
      builder, loc, LLVM::LLVMPointerType::get(builder.getContext()),
      constantOp.getResult());
  return intToPtrOp.getResult();
}

LogicalResult emitOutputRecording(OpBuilder& builder, LLVM::LLVMFuncOp main,
                                  ArrayRef<OutputRecord> outputs) {
  if (outputs.empty()) {
    return success();
  }

  auto* ctx = builder.getContext();
  auto ptrType = LLVM::LLVMPointerType::get(ctx);
  auto voidType = LLVM::LLVMVoidType::get(ctx);
  assert(main && "output recording requires the entry function");
  auto loc = main.getLoc();
  SymbolTable symbols(main->getParentOfType<ModuleOp>());
  llvm::StringSet<> outputLabels;
  for (const auto& output : outputs) {
    outputLabels.insert(output.label);
  }
  llvm::StringSet<> labels;
  size_t suffix = 0;
  const auto createLabel = [&](StringRef base, bool topLevel = false) {
    auto label = base.str();
    // Generated child labels must not consume original register names.
    while ((!topLevel && outputLabels.contains(label)) ||
           !labels.insert(label).second) {
      label = base.str() + "_" + std::to_string(++suffix);
      topLevel = false;
    }
    // Keep the full label only in the string data, once per output.
    auto name = builder.getStringAttr("l" + std::to_string(labels.size()));
    return createResultLabel(builder, main, loc, symbols, name, label)
        .getResult();
  };

  Operation* firstRecord = nullptr;
  llvm::SmallDenseMap<StringRef, LLVM::LLVMFuncOp, 8> declarations;
  const auto record = [&](StringRef name,
                          ValueRange operands) -> LogicalResult {
    auto& declaration = declarations[name];
    if (!declaration) {
      auto type = LLVM::LLVMFunctionType::get(
          voidType, llvm::to_vector(operands.getTypes()));
      declaration = getOrCreateFunctionDeclaration(builder, main, name, type);
      if (!declaration) {
        return failure();
      }
    }
    auto call = LLVM::CallOp::create(builder, loc, declaration, operands);
    if (!firstRecord) {
      firstRecord = call;
    }
    return success();
  };
  const auto recordScalar = [&](Value value, Value label) -> LogicalResult {
    auto type = value.getType();
    if (type.isInteger(1)) {
      return record(QIR_BOOL_RECORD_OUTPUT, {value, label});
    }
    if (type.isSignlessInteger(64)) {
      return record(QIR_INT_RECORD_OUTPUT, {value, label});
    }
    if (type.isF64()) {
      return record(QIR_DOUBLE_RECORD_OUTPUT, {value, label});
    }
    if (type == ptrType) {
      return record(QIR_RECORD_OUTPUT, {value, label});
    }
    return main.emitError("unsupported QIR output type: ") << type;
  };
  for (const auto& output : outputs) {
    auto label = createLabel(output.label, true);
    if (const auto* result = std::get_if<Value>(&output.value)) {
      if (failed(recordScalar(*result, label))) {
        return failure();
      }
      continue;
    }
    if (const auto* array = std::get_if<const ArrayOutput*>(&output.value)) {
      auto elements = ArrayRef<Value>((*array)->elements);
      const auto emitDimension = [&](auto&& self, ArrayRef<int64_t> shape,
                                     Value parent,
                                     const std::string& path) -> LogicalResult {
        if (shape.empty()) {
          auto element = elements.front();
          elements = elements.drop_front();
          return recordScalar(element, parent);
        }
        auto size = LLVM::ConstantOp::create(
            builder, loc, builder.getI64IntegerAttr(shape.front()));
        if (failed(record(QIR_ARRAY_RECORD_OUTPUT, {size, parent}))) {
          return failure();
        }
        for (int64_t index = 0; index < shape.front(); ++index) {
          auto name = path + "_" + std::to_string(index);
          if (failed(self(self, shape.drop_front(), createLabel(name), name))) {
            return failure();
          }
        }
        return success();
      };
      if (failed(emitDimension(emitDimension, (*array)->shape, label,
                               output.label))) {
        return failure();
      }
      continue;
    }
    const auto& reg = *std::get<const ClassicalRegister*>(output.value);
    auto size = LLVM::ConstantOp::create(builder, loc,
                                         builder.getI64IntegerAttr(reg.size));

    // Adaptive Profile: emit `__quantum__rt__result_array_record_output`
    if (reg.array && !reg.booleanStorage) {
      if (failed(record(QIR_RESULT_ARRAY_RECORD_OUTPUT,
                        {size, reg.array, label}))) {
        return failure();
      }
      continue;
    }

    if (!reg.booleanStorage &&
        reg.results.size() != static_cast<size_t>(reg.size)) {
      return main.emitError("QIR result count does not match register size");
    }
    // Record the array header, then each Result or Boolean element.
    if (failed(record(QIR_ARRAY_RECORD_OUTPUT, {size, label}))) {
      return failure();
    }
    for (int64_t index = 0; index < reg.size; ++index) {
      Value bit;
      if (reg.booleanStorage) {
        // QIR requires output recording to follow all computation.
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPoint(firstRecord);
        auto position = LLVM::ConstantOp::create(
            builder, loc, builder.getI64IntegerAttr(index));
        auto address =
            LLVM::GEPOp::create(builder, loc, ptrType, builder.getI1Type(),
                                reg.array, ValueRange{position});
        bit = LLVM::LoadOp::create(builder, loc, builder.getI1Type(), address);
      } else {
        bit = reg.results[static_cast<size_t>(index)];
      }
      auto bitLabel = createLabel(output.label + "_" + std::to_string(index));
      if (failed(recordScalar(bit, bitLabel))) {
        return failure();
      }
    }
  }
  return success();
}

} // namespace mlir::qir
