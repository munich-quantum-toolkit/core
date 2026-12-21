/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "AngleInput.h"

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"

#include <cstdint>

namespace mqt::bench::detail {

using namespace mlir;

AngleInput::AngleInput(qc::QCProgramBuilder& builder, StringRef name,
                       int64_t size)
    : builder_(builder) {
  auto* block = builder.getInsertionBlock();
  auto entry = cast<func::FuncOp>(block->getParentOp());
  auto type = RankedTensorType::get({size}, builder.getF64Type());
  auto input = block->addArgument(type, builder.getLoc());
  entry.setType(builder.getFunctionType(block->getArgumentTypes(),
                                        entry.getResultTypes()));
  entry.setArgAttr(input.getArgNumber(),
                   mlir::mqt::MQTDialect::InputNameAttrHelper::getNameStr(),
                   builder.getStringAttr(name));
  angles_ = input;
}

Value AngleInput::operator[](Value index) const {
  return tensor::ExtractOp::create(builder_, angles_, ValueRange{index})
      .getResult();
}

} // namespace mqt::bench::detail
