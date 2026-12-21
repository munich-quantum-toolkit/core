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
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/LogicalResult.h"

#include <cstdint>

namespace mqt::bench::detail {

/// Append a named angle array to the benchmark entry point.
[[nodiscard]] inline mlir::Value
addAngleInput(mlir::qc::QCProgramBuilder& builder, llvm::StringRef name,
              int64_t size) {
  auto entry = llvm::cast<mlir::func::FuncOp>(
      builder.getInsertionBlock()->getParentOp());
  auto type = mlir::RankedTensorType::get({size}, builder.getF64Type());
  auto attr = builder.getNamedAttr(
      mlir::mqt::MQTDialect::InputNameAttrHelper::getNameStr(),
      builder.getStringAttr(name));
  const auto index = entry.getNumArguments();
  if (llvm::failed(entry.insertArgument(
          index, type, builder.getDictionaryAttr({attr}), builder.getLoc()))) {
    entry.emitError("cannot add angle input ") << name;
    return {};
  }
  return entry.getArgument(index);
}

} // namespace mqt::bench::detail
