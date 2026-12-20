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

#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {

/// Retype SSA definitions on calls and structured operations when converting
/// scalar wires in place. The enclosing conversion handles the signatures.
inline void convertBoundaryTypes(Operation* op, Type from, Type to) {
  auto convert = [&](ValueRange values) {
    for (auto value : values) {
      if (value.getType() == from) {
        value.setType(to);
      }
    }
  };
  convert(op->getResults());
  for (auto& region : op->getRegions()) {
    for (auto& block : region) {
      convert(block.getArguments());
    }
  }
}

/// Convert a register operation with identical operand and result ordering.
template <typename From, typename To>
struct ConvertRegisterOp final : OpConversionPattern<From> {
  using OpConversionPattern<From>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(From op, typename From::Adaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    SmallVector<Type> types;
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(),
                                                      types))) {
      return failure();
    }
    rewriter.replaceOpWithNewOp<To>(op, types, adaptor.getOperands());
    return success();
  }
};

} // namespace mlir
