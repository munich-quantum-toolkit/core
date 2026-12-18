/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/FoldUtils.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace mlir {
static void
forEachParameter(func::FuncOp entry,
                 function_ref<void(StringRef, BlockArgument)> visit) {
  const auto nameOf = [&](BlockArgument arg) {
    return entry.getArgAttrOfType<StringAttr>(
        arg.getArgNumber(), mqt::MQTDialect::InputNameAttrHelper::getNameStr());
  };
  // Mixing positional keys with source names could shadow an input named argN.
  const bool named =
      entry.getArgAttrsAttr() && llvm::any_of(entry.getArguments(), nameOf);
  for (auto arg : entry.getArguments()) {
    const auto type = arg.getType();
    const auto tensor = dyn_cast<RankedTensorType>(type);
    if (!type.isF64() &&
        !(type.isSignlessInteger() && type.getIntOrFloatBitWidth() <= 64) &&
        !(tensor && tensor.hasStaticShape() && tensor.getRank() == 1 &&
          tensor.getElementType().isF64())) {
      continue;
    }
    if (!named) {
      visit("arg" + std::to_string(arg.getArgNumber()), arg);
    } else if (auto name = nameOf(arg)) {
      visit(name.getValue(), arg);
    }
  }
}

static std::vector<std::string> parameterNames(ModuleOp moduleOp) {
  std::vector<std::string> names;
  forEachParameter(
      mqt::getEntryPoint(moduleOp),
      [&](StringRef name, BlockArgument) { names.emplace_back(name); });
  return names;
}

// A fully bound, straight-line circuit only needs residual arithmetic
// folded. Keep the canonicalizer for control flow and reducible modifiers.
static bool foldScalarOps(func::FuncOp entry) {
  if (entry.getNumArguments() != 0 || !entry.getBody().hasOneBlock()) {
    return false;
  }
  SmallVector<Operation*> arithmetic;
  const auto scan = entry.getBody().walk([&](Operation* op) {
    if (isa<arith::ConstantOp, func::ReturnOp, qco::CtrlOp, qco::StaticOp,
            qco::SinkOp>(op) ||
        isa_and_present<qtensor::QTensorDialect>(op->getDialect()) ||
        (op->getNumRegions() == 0 && isa<qco::UnitaryOpInterface>(op))) {
      return WalkResult::advance();
    }
    if (auto yield = dyn_cast<qco::YieldOp>(op);
        yield && yield->getNumOperands() != 0 &&
        llvm::none_of(yield->getOperands(),
                      [](Value v) { return isa<BlockArgument>(v); })) {
      return WalkResult::advance();
    }
    if (op->getNumResults() == 1 && op->getResult(0).getType().isF64() &&
        isa_and_present<arith::ArithDialect, math::MathDialect>(
            op->getDialect())) {
      arithmetic.push_back(op);
      return WalkResult::advance();
    }
    return WalkResult::interrupt();
  });
  if (scan.wasInterrupted()) {
    return false;
  }
  if (!arithmetic.empty()) {
    OperationFolder folder(entry.getContext());
    for (auto* op : arithmetic) {
      (void)folder.tryToFold(op);
    }
    entry.walk([](arith::ConstantOp op) {
      if (op->use_empty()) {
        op.erase();
      }
    });
  }
  return true;
}

static LogicalResult bind(ModuleOp moduleOp,
                          const std::map<std::string, ParameterValue>& values) {
  if (values.empty()) {
    return success();
  }
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!SymbolTable::symbolKnownUseEmpty(entry, moduleOp)) {
    entry.emitError("cannot bind parameters of a referenced entry point");
    return failure();
  }
  llvm::StringMap<BlockArgument> arguments;
  forEachParameter(entry, [&](StringRef name, BlockArgument arg) {
    arguments.try_emplace(name, arg);
  });
  OpBuilder builder(moduleOp.getContext());
  SmallVector<std::pair<BlockArgument, TypedAttr>> replacements;
  replacements.reserve(values.size());
  for (const auto& [name, value] : values) {
    const auto argument = arguments.find(name);
    if (argument == arguments.end()) {
      entry.emitError() << "unknown parameter '" << name << "'";
      return failure();
    }
    const auto type = argument->second.getType();
    TypedAttr attribute;
    const auto* const integer = std::get_if<int64_t>(&value);
    if (type.isSignlessInteger()) {
      const auto width = type.getIntOrFloatBitWidth();
      if (integer == nullptr || (width == 1 ? (*integer != 0 && *integer != 1)
                                            : !llvm::isIntN(width, *integer))) {
        entry.emitError() << "parameter '" << name
                          << "' requires an integer in range for " << type;
        return failure();
      }
      attribute = builder.getIntegerAttr(type, *integer);
    } else if (type.isF64()) {
      const auto* const scalar = std::get_if<double>(&value);
      if (scalar == nullptr && integer == nullptr) {
        entry.emitError() << "parameter '" << name << "' requires a scalar";
        return failure();
      }
      const double number =
          scalar != nullptr ? *scalar : static_cast<double>(*integer);
      if (!std::isfinite(number)) {
        entry.emitError() << "parameter '" << name << "' must be finite";
        return failure();
      }
      attribute = builder.getF64FloatAttr(number);
    } else {
      const auto* const array = std::get_if<std::vector<double>>(&value);
      if (array == nullptr) {
        entry.emitError() << "parameter '" << name << "' requires an array";
        return failure();
      }
      const auto size = cast<RankedTensorType>(type).getDimSize(0);
      if (array->size() != static_cast<size_t>(size)) {
        entry.emitError() << "parameter '" << name << "' requires " << size
                          << " elements, got " << array->size();
        return failure();
      }
      if (!std::ranges::all_of(
              *array, [](double element) { return std::isfinite(element); })) {
        entry.emitError() << "parameter '" << name
                          << "' must contain finite values";
        return failure();
      }
      attribute =
          DenseFPElementsAttr::get(cast<RankedTensorType>(type), *array);
    }
    replacements.emplace_back(argument->second, attribute);
  }
  llvm::BitVector erased(entry.getNumArguments());
  for (auto [argument, attribute] : replacements) {
    builder.setInsertionPointToStart(&entry.getBody().front());
    auto constant =
        arith::ConstantOp::create(builder, entry.getLoc(), attribute);
    argument.replaceAllUsesWith(constant);
    erased.set(argument.getArgNumber());
  }
  if (failed(entry.eraseArguments(erased))) {
    return failure();
  }
  if (foldScalarOps(entry)) {
    return verify(entry);
  }
  auto pm = PassManager::on<func::FuncOp>(moduleOp.getContext());
  // Fold expressions and dead branches without specializing allocation
  // shapes behind the backs of helpers that borrow dynamic registers.
  pm.addPass(createCanonicalizerPass(CanonicalizerPassOptions{
      .regionSimplifyLevel = GreedySimplifyRegionLevel::Disabled,
      .filterDialects = {"arith", "math", "scf", "qco", "tensor"},
  }));
  return pm.run(entry);
}
std::vector<std::string> QCProgram::parameters() const {
  return parameterNames(mod());
}
std::vector<std::string> QCOProgram::parameters() const {
  return parameterNames(mod());
}
LogicalResult
QCProgram::bindParameters(const std::map<std::string, ParameterValue>& values) {
  return bind(mod(), values);
}
LogicalResult QCOProgram::bindParameters(
    const std::map<std::string, ParameterValue>& values) {
  if (failed(bind(mod(), values))) {
    return failure();
  }
  return qco::verifyLinearity(mod());
}
} // namespace mlir
