/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/IR/QCOOps.h"

#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h" // IWYU pragma: associated

#include "SCF/BranchUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectImplementation.h" // IWYU pragma: keep (template instantiations)
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/InliningUtils.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h" // IWYU pragma: keep (template instantiations)

#include <cstdint>
#include <type_traits>

using namespace mlir;
using namespace mlir::qco;

LogicalResult DelayOp::verify() {
  return mqt::verifyDelayDuration(*this, getDuration(), getUnit());
}

namespace {

struct QCOInlinerInterface final : DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  bool isLegalToInline(Operation* call, Operation* callable,
                       bool /*wouldBeCloned*/) const final {
    auto callee = dyn_cast<func::FuncOp>(callable);
    return isa<CallOp>(call) && callee && !callee.getNoInline();
  }

  bool isLegalToInline(Region* destination, Region* source,
                       bool /*wouldBeCloned*/,
                       IRMapping& /*valueMapping*/) const final {
    if (!destination->hasOneBlock() || !source->hasOneBlock()) {
      return false;
    }
    // Modifier bodies cannot contain structured control flow.
    return !isa<UnitaryOpInterface>(destination->getParentOp()) ||
           llvm::all_of(source->front(), [](Operation& operation) {
             return operation.getNumRegions() == 0 ||
                    isa<UnitaryOpInterface>(operation);
           });
  }

  bool isLegalToInline(Operation* /*operation*/, Region* /*destination*/,
                       bool /*wouldBeCloned*/,
                       IRMapping& /*valueMapping*/) const final {
    return true;
  }
};

} // namespace

static bool isQCOLinearType(Type type) {
  if (isa<QubitType>(type)) {
    return true;
  }
  const auto tensorType = dyn_cast<RankedTensorType>(type);
  return tensorType && tensorType.getRank() == 1 &&
         isa<QubitType>(tensorType.getElementType());
}

//===----------------------------------------------------------------------===//
// Custom Parsers
//===----------------------------------------------------------------------===//

static ParseResult
parseTargetAliasing(OpAsmParser& parser, Region& region,
                    SmallVectorImpl<OpAsmParser::UnresolvedOperand>& operands) {
  return mqt::parseTargetAliasing<QubitType>(parser, region, operands);
}

static void printTargetAliasing(OpAsmPrinter& printer, Operation* /*op*/,
                                Region& region, OperandRange targetsIn) {
  mqt::printTargetAliasing(printer, region, targetsIn);
}

void MeasureOp::getAsmResultNames(
    function_ref<void(Value, StringRef)> setNameFn) {
  setNameFn(getQubitOut(), "q");
  setNameFn(getResult(), "b");
}

// The first branch binds the linear inputs. Every other branch must bind
// the same SSA values in the same order, even when there are no inputs.
template <typename BranchOp>
static ParseResult parseBranch(OpAsmParser& parser, OperationState& result,
                               Region& region, bool first) {
  SmallVector<OpAsmParser::Argument> args;
  SmallVector<OpAsmParser::UnresolvedOperand> operands;
  if (parser.parseKeyword("args") ||
      parser.parseAssignmentList(args, operands)) {
    return failure();
  }
  if (first && std::is_same_v<BranchOp, IfOp> &&
      parser.parseArrowTypeList(result.types)) {
    return failure();
  }

  auto loc = parser.getCurrentLocation();
  const auto count = operands.size();
  if (first) {
    if (result.types.size() < count) {
      return parser.emitError(
          loc,
          "expected at least one linear result type per assigned argument");
    }
    result.getOrAddProperties<typename BranchOp::Properties>()
        .resultSegmentSizes = {
        static_cast<int32_t>(result.types.size() - count),
        static_cast<int32_t>(count),
    };
  } else if (count != result.operands.size() - 1) {
    return parser.emitError(
        loc, "all branches must have the same number of linear arguments");
  }

  auto types = ArrayRef(result.types).take_back(count);
  if (first && !llvm::all_of(types, isQCOLinearType)) {
    return parser.emitError(
        loc,
        "assigned arguments must correspond to trailing linear result types");
  }
  SmallVector<Value> resolved;
  if (parser.resolveOperands(operands, types, loc, resolved)) {
    return failure();
  }
  if (first) {
    result.addOperands(resolved);
  } else if (!llvm::equal(resolved, llvm::drop_begin(result.operands))) {
    return parser.emitError(
        loc,
        "all branches must reference the same SSA values in the same order");
  }
  for (auto [arg, type] : llvm::zip_equal(args, types)) {
    arg.type = type;
  }
  return parser.parseRegion(region, args);
}

ParseResult IfOp::parse(OpAsmParser& parser, OperationState& result) {
  OpAsmParser::UnresolvedOperand condition;
  if (parser.parseOperand(condition) ||
      parser.resolveOperand(condition, parser.getBuilder().getI1Type(),
                            result.operands) ||
      parseBranch<IfOp>(parser, result, *result.addRegion(), /*first=*/true) ||
      parser.parseKeyword("else") ||
      parseBranch<IfOp>(parser, result, *result.addRegion(), /*first=*/false)) {
    return failure();
  }
  return parser.parseOptionalAttrDict(result.attributes);
}

void IfOp::print(OpAsmPrinter& p) {
  p << " " << getCondition() << " args";
  mqt::printTargetAssignments(p, getThenRegion(), getQubits());
  p << " -> (";
  llvm::interleaveComma(getResultTypes(), p);
  p << ") ";
  p.printRegion(getThenRegion(), /*printEntryBlockArgs=*/false);
  p << " else args";
  mqt::printTargetAliasing(p, getElseRegion(), getQubits());
  p.printOptionalAttrDict((*this)->getAttrs(), {"resultSegmentSizes"});
}

LogicalResult YieldOp::verify() {
  SmallVector<Type> expectedTypes;
  bool validParent = true;
  TypeSwitch<Operation*>(getOperation()->getParentOp())
      .Case<IfOp, IndexSwitchOp, InvOp, PowOp>([&](auto parent) {
        llvm::append_range(expectedTypes, parent.getResultTypes());
      })
      .Case([&](CtrlOp parent) {
        llvm::append_range(expectedTypes, parent.getTargetsOut().getTypes());
      })
      .Default([&](Operation*) { validParent = false; });
  if (!validParent) {
    return emitOpError("has an unsupported parent operation");
  }

  if (getTargets().size() != expectedTypes.size()) {
    return emitOpError() << "must yield " << expectedTypes.size()
                         << " values for parent operation but yields "
                         << getTargets().size();
  }

  for (const auto [index, types] : llvm::enumerate(llvm::zip_equal(
           getTargets().getTypes(), TypeRange(expectedTypes)))) {
    const auto [actual, expected] = types;
    if (actual != expected) {
      return emitOpError() << "operand " << index << " has type " << actual
                           << " but parent operation expects " << expected;
    }
  }
  return success();
}

ParseResult IndexSwitchOp::parse(OpAsmParser& parser, OperationState& result) {
  OpAsmParser::UnresolvedOperand index;
  if (parser.parseOperand(index) ||
      parser.resolveOperand(index, parser.getBuilder().getIndexType(),
                            result.operands) ||
      parser.parseOptionalArrowTypeList(result.types) ||
      parser.parseOptionalAttrDict(result.attributes)) {
    return failure();
  }

  // The default is the first region in the operation and the last in assembly.
  auto* defaultRegion = result.addRegion();
  SmallVector<int64_t> cases;
  while (succeeded(parser.parseOptionalKeyword("case"))) {
    int64_t value = 0;
    if (parser.parseInteger(value) ||
        parseBranch<IndexSwitchOp>(parser, result, *result.addRegion(),
                                   cases.empty())) {
      return failure();
    }
    cases.push_back(value);
  }
  result.addAttribute("cases", parser.getBuilder().getDenseI64ArrayAttr(cases));
  if (parser.parseKeyword("default")) {
    return failure();
  }
  return parseBranch<IndexSwitchOp>(parser, result, *defaultRegion,
                                    cases.empty());
}

void IndexSwitchOp::print(OpAsmPrinter& p) {
  p << " " << getArg();
  p.printOptionalArrowTypeList(getResultTypes());
  p.printOptionalAttrDict((*this)->getAttrs(), {"cases", "resultSegmentSizes"});
  for (auto [key, region] : llvm::zip_equal(getCases(), getCaseRegions())) {
    p.printNewline();
    p << "case " << key << " args";
    mqt::printTargetAliasing(p, region, getTargets());
  }
  p.printNewline();
  p << "default args";
  mqt::printTargetAliasing(p, getDefaultRegion(), getTargets());
}

//===----------------------------------------------------------------------===//
// Dialect
//===----------------------------------------------------------------------===//

#include "mqt/Dialect/QCO/IR/QCOOpsDialect.cpp.inc"

void QCODialect::initialize() {
  // NOLINTNEXTLINE(clang-analyzer-core.StackAddressEscape)
  addTypes<
#define GET_TYPEDEF_LIST
#include "mqt/Dialect/QCO/IR/QCOOpsTypes.cpp.inc"

      >();

  addOperations<
#define GET_OP_LIST
#include "mqt/Dialect/QCO/IR/QCOOps.cpp.inc"

      >();

  addInterfaces<QCOInlinerInterface>();
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

#define GET_TYPEDEF_CLASSES
#include "mqt/Dialect/QCO/IR/QCOOpsTypes.cpp.inc"

//===----------------------------------------------------------------------===//
// Interfaces
//===----------------------------------------------------------------------===//

LogicalResult mlir::qco::verifyUnitaryOpInterface(Operation* op) {
  return mqt::verifyFiniteConstantParameters(
      op, cast<UnitaryOpInterface>(op).getParameters());
}

#include "mqt/Dialect/QCO/IR/QCOInterfaces.cpp.inc"

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "mqt/Dialect/QCO/IR/QCOOps.cpp.inc"
