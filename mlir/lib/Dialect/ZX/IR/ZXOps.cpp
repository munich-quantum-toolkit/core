/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/ZX/IR/ZXOps.h"

#include "mqt/Dialect/ZX/IR/Phase.h"
#include "mqt/Dialect/ZX/IR/ZXDialect.h"

#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectImplementation.h" // IWYU pragma: keep
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Region.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h" // IWYU pragma: keep
#include "llvm/Support/MathExtras.h"

#include <cstdint>
#include <numeric>
#include <string>

using namespace mlir;
using namespace mlir::zx;

#include "mqt/Dialect/ZX/IR/ZXOpsDialect.cpp.inc"

void ZXDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "mqt/Dialect/ZX/IR/ZXOpsTypes.cpp.inc"

      >();

  addOperations<
#define GET_OP_LIST
#include "mqt/Dialect/ZX/IR/ZXOps.cpp.inc"

      >();
}

#define GET_TYPEDEF_CLASSES
#include "mqt/Dialect/ZX/IR/ZXOpsTypes.cpp.inc"

void InputOp::getAsmResultNames(
    function_ref<void(Value, StringRef)> setNameFn) {
  setNameFn(getNode(), "in");
}

void OutputOp::getAsmResultNames(
    function_ref<void(Value, StringRef)> setNameFn) {
  setNameFn(getNode(), "out");
}

// Spiders and the scalar use the same phase units.
static ParseResult parsePhase(OpAsmParser& parser, IntegerAttr& constant,
                              DictionaryAttr& coefficients, bool scalar) {
  auto& builder = parser.getBuilder();
  NamedAttrList terms;
  int64_t pi = 0;
  if (succeeded(scalar ? parser.parseOptionalKeyword("phase")
                       : parser.parseOptionalLParen())) {
    if (scalar && parser.parseLParen()) {
      return failure();
    }
    bool negative = succeeded(parser.parseOptionalMinus());
    while (true) {
      const auto loc = parser.getCurrentLocation();
      llvm::APInt factor(64, 1);
      if (auto parsed = parser.parseOptionalDecimalInteger(factor);
          parsed.has_value()) {
        if (failed(*parsed) || parser.parseStar()) {
          return failure();
        }
      }
      if (factor.isNegative() || factor.isZero()) {
        return parser.emitError(loc,
                                "expected a positive coefficient magnitude");
      }
      if (negative) {
        factor.negate();
      }
      const bool isPi = succeeded(parser.parseOptionalKeyword("pi"));
      std::string name;
      if (!isPi && parser.parseKeywordOrString(&name)) {
        return failure();
      }
      int64_t denominator = 1;
      if (succeeded(parser.parseOptionalSlash()) &&
          parser.parseDecimalInteger(denominator)) {
        return failure();
      }
      const int64_t units = isPi ? 8 : 2;
      if (!factor.isSignedIntN(64) || denominator <= 0) {
        return parser.emitError(
            loc, "expected an i64 numerator and a positive denominator");
      }
      // Cancel before multiplying so representable fractions cannot overflow.
      const auto divisor = std::gcd(denominator, units);
      denominator /= divisor;
      const auto numerator = factor.getSExtValue();
      int64_t value = 0;
      if (numerator % denominator != 0 ||
          llvm::MulOverflow(numerator / denominator, units / divisor, value) !=
              0) {
        return parser.emitError(loc, "phase term is not representable");
      }
      if (isPi) {
        if (pi != 0) {
          return parser.emitError(loc, "duplicate pi term");
        }
        pi = value;
      } else {
        if (name.empty()) {
          return parser.emitError(loc, "expected a nonempty parameter ID");
        }
        terms.append(name, builder.getI64IntegerAttr(value));
      }
      negative = succeeded(parser.parseOptionalMinus());
      if (!negative && failed(parser.parseOptionalPlus())) {
        break;
      }
    }
    if (parser.parseRParen()) {
      return failure();
    }
  }
  if (terms.findDuplicate()) {
    return parser.emitError(parser.getCurrentLocation(),
                            "duplicate parameter term");
  }
  constant = builder.getIntegerAttr(builder.getIntegerType(64, true), pi);
  coefficients = terms.getDictionary(parser.getContext());
  return success();
}

static void printPhase(OpAsmPrinter& printer, Operation*, IntegerAttr constant,
                       DictionaryAttr coefficients, bool scalar) {
  bool first = true;
  const auto emit = [&](int64_t value, int64_t units, StringRef id = {}) {
    if (first) {
      printer << (scalar ? " phase(" : "(");
      if (value < 0) {
        printer << '-';
      }
      first = false;
    } else {
      printer << (value < 0 ? " - " : " + ");
    }
    const auto divisor = std::gcd(value % units, units);
    if (const auto magnitude = llvm::AbsoluteValue(value / divisor);
        magnitude != 1) {
      printer << magnitude << '*';
    }
    if (id.empty()) {
      printer << "pi";
    } else if (id == "pi") {
      printer.printString(id);
    } else {
      printer.printKeywordOrString(id);
    }
    if (divisor != units) {
      printer << '/' << units / divisor;
    }
  };
  if (const auto pi = constant.getSInt(); pi != 0) {
    emit(pi, 8);
  }
  // Print additions before subtractions, in dictionary order within each group.
  for (bool negative : {false, true}) {
    for (auto term : coefficients) {
      const auto value = cast<IntegerAttr>(term.getValue()).getInt();
      if ((value < 0) == negative) {
        emit(value, 2, term.getName().getValue());
      }
    }
  }
  if (!first) {
    printer << ')';
  }
}

static ParseResult parseSpiderOffset(OpAsmParser& parser, Attribute& offset) {
  if (succeeded(parser.parseOptionalKeyword("half_rad"))) {
    return parser.parseAttribute(offset);
  }
  if (failed(parser.parseOptionalKeyword("rad"))) {
    return success();
  }
  if (failed(parser.parseAttribute(offset))) {
    return failure();
  }
  // Normalize whole-radian literals to the common half-radian unit.
  const auto literal = dyn_cast<FloatAttr>(offset);
  const auto exact = dyn_cast<IntegerAttr>(offset);
  if ((literal && literal.getType().isF64() &&
       literal.getValue().isFiniteNonZero()) ||
      (exact && exact.getType().isInteger(2176) &&
       !exact.getValue().isZero())) {
    AngleSum sum;
    if (failed(
            sum.add({parser.getBuilder().getDictionaryAttr({}), offset}, 2))) {
      return parser.emitError(parser.getCurrentLocation(),
                              "phase offset overflow");
    }
    offset = sum.get(parser.getBuilder()).radians;
  }
  // The verifier diagnoses an invalid literal or integer attribute.
  return success();
}

static void printSpiderOffset(OpAsmPrinter& printer, Operation*,
                              Attribute offset) {
  if (offset) {
    printer << " half_rad ";
    printer.printAttribute(offset);
  }
}

LogicalResult DiagramOp::verifyRegions() {
  llvm::SmallDenseSet<StringRef> parameterIds;
  for (auto id : getSignature().getAsRange<StringAttr>()) {
    if (id.getValue().empty() || !parameterIds.insert(id.getValue()).second) {
      return emitOpError("parameter IDs must be nonempty and unique");
    }
  }

  const auto verifyTerms = [&](Operation* op,
                               DictionaryAttr terms) -> LogicalResult {
    for (auto term : terms) {
      if (!parameterIds.contains(term.getName().getValue())) {
        return op->emitOpError() << "undeclared parameter " << term.getName();
      }
      auto coefficient = dyn_cast<IntegerAttr>(term.getValue());
      if (!coefficient || !coefficient.getType().isSignlessInteger(64) ||
          coefficient.getInt() == 0) {
        return op->emitOpError("expected nonzero i64 coefficients");
      }
    }
    return success();
  };
  if (failed(verifyTerms(*this, getScalarCoefficients()))) {
    return failure();
  }
  SmallVector<int64_t> inputs;
  SmallVector<int64_t> outputs;
  for (auto& op : getBody().getOps()) {
    if (isa<EdgeOp>(op)) {
      continue;
    }
    if (auto spider = dyn_cast<ZSpiderOp>(op)) {
      if (failed(verifyTerms(spider, spider.getCoefficients()))) {
        return failure();
      }
      continue;
    }
    if (auto input = dyn_cast<InputOp>(op)) {
      inputs.push_back(input.getIndexAttr().getInt());
    } else if (auto output = dyn_cast<OutputOp>(op)) {
      outputs.push_back(output.getIndexAttr().getInt());
    } else {
      return op.emitOpError("is not permitted in a ZX diagram");
    }
    if (!op.getResult(0).hasOneUse()) {
      return op.emitOpError("must be incident to exactly one wire");
    }
  }
  if (!isPermutationVector(inputs) || !isPermutationVector(outputs)) {
    return emitOpError(
        "expected distinct, consecutive indices from zero on each boundary");
  }
  return success();
}

#define GET_OP_CLASSES
#include "mqt/Dialect/ZX/IR/ZXOps.cpp.inc"
