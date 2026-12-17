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

/// Inlines @p source into @p dest and converts the entry block signature.
///
/// Moves all blocks of @p source to the end of @p dest and converts the
/// argument types of the resulting entry block using @p typeConverter. This is
/// the canonical way to migrate a region from one dialect to another during a
/// dialect conversion when the block arguments change type.
///
/// @param source The region whose blocks are moved out.
/// @param dest The region the blocks are moved into.
/// @param rewriter The conversion rewriter driving the current pass.
/// @param typeConverter The type converter used to convert the entry block
/// signature.
/// @return Whether converting the entry block signature succeeded.
inline LogicalResult moveRegion(Region& source, Region& dest,
                                ConversionPatternRewriter& rewriter,
                                const TypeConverter* typeConverter) {
  auto* block = &source.front();
  TypeConverter::SignatureConversion sc(block->getNumArguments());
  if (failed(
          typeConverter->convertSignatureArgs(block->getArgumentTypes(), sc))) {
    return failure();
  }
  rewriter.inlineRegionBefore(source, dest, dest.end());
  rewriter.applySignatureConversion(block, sc);
  return success();
}

} // namespace mlir
