/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/MQTEnums.h.inc" // IWYU pragma: export

#include "mlir/IR/Attributes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseMapInfo.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <optional>

namespace mlir::mqt::detail {
template <typename Element>
[[nodiscard]] FailureOr<llvm::SmallVector<Element>>
parseArray(AsmParser& parser) {
  llvm::SmallVector<Element> elements;
  const auto parseElement = [&]() -> ParseResult {
    auto element = FieldParser<Element>::parse(parser);
    if (failed(element)) {
      return failure();
    }
    elements.emplace_back(std::move(*element));
    return success();
  };
  if (failed(parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                            parseElement))) {
    return failure();
  }
  return elements;
}

template <typename Element>
void printArray(AsmPrinter& printer, const llvm::ArrayRef<Element> elements) {
  printer << '[';
  llvm::interleaveComma(elements, printer, [&](const Element element) {
    printer.printStrippedAttrOrType(element);
  });
  printer << ']';
}
} // namespace mlir::mqt::detail

#define GET_ATTRDEF_CLASSES
#include "mqt/Dialect/MQT/IR/MQTAttributes.h.inc" // IWYU pragma: export

namespace mlir {
class ModuleOp;
class Operation;
namespace mqt {
/// Whether the enclosing target requires retaining the program qubit interface.
[[nodiscard]] bool preservesProgramQubits(Operation* operation);

/// Remap the views copied to a resized allocation.
///
/// Return -1 for a removed slot. Exporters omit incomplete views.
void remapRegisterViews(Operation* allocation,
                        function_ref<int64_t(int64_t)> newIndex);

namespace detail {
using RegisterSlots = llvm::SmallDenseMap<int64_t, int64_t>;

/// Number the live slots in source order and transfer the register metadata.
void compactRegister(Operation* source, Operation* allocation,
                     RegisterSlots& slots);
} // namespace detail

/// Whether a routed CZ can require additional MOVEs on the physical target.
[[nodiscard]] bool usesVirtualCZ(ModuleOp moduleOp);
} // namespace mqt
} // namespace mlir
