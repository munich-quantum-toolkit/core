/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QIR/Transforms/Passes.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"

#include <tuple>

namespace mlir::qir {

#define GEN_PASS_DEF_QIRCLEANUPPASS
#include "mqt/Dialect/QIR/Transforms/Passes.h.inc"

/// Preserve the low bits without a value-changing QIR truncation.
static void legalizeTruncation(LLVM::TruncOp op, IRRewriter& rewriter) {
  auto target = dyn_cast<IntegerType>(op.getType());
  if (!target) {
    return;
  }
  const auto width = target.getWidth();
  auto input = op.getArg();
  auto source = cast<IntegerType>(input.getType());
  // A previous cleanup may already have masked the input to fit both
  // signed and unsigned interpretations of the destination.
  if (auto mask = input.getDefiningOp<LLVM::AndOp>();
      mask && llvm::any_of(mask->getOperands(), [width](Value operand) {
        APInt bits;
        return matchPattern(operand, m_ConstantInt(&bits)) &&
               bits.getActiveBits() < width;
      })) {
    op.setOverflowFlags(LLVM::IntegerOverflowFlags::none);
    return;
  }

  rewriter.setInsertionPoint(op);
  auto loc = op.getLoc();
  const auto masked = [&](const APInt& mask) {
    auto bits = LLVM::ConstantOp::create(rewriter, loc, source, mask);
    return LLVM::AndOp::create(rewriter, loc, input, bits);
  };
  // Restore the sign bit separately so that the truncation preserves the
  // value for both signed and unsigned integers.
  const auto high = APInt::getOneBitSet(source.getWidth(), width - 1);
  auto bit = masked(high);
  auto zero = LLVM::ConstantOp::create(rewriter, loc, source, 0);
  auto set =
      LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::ne, bit, zero);
  if (width == 1) {
    rewriter.replaceOp(op, set);
    return;
  }
  auto low = masked(high - 1);
  auto narrowed = LLVM::TruncOp::create(rewriter, loc, target, low);
  auto signBit =
      LLVM::ConstantOp::create(rewriter, loc, target, high.trunc(width));
  auto clear = LLVM::ConstantOp::create(rewriter, loc, target, 0);
  auto sign = LLVM::SelectOp::create(rewriter, loc, set, signBit, clear);
  rewriter.replaceOpWithNewOp<LLVM::OrOp>(op, narrowed, sign);
}

namespace {

struct QIRCleanupPass final : impl::QIRCleanupPassBase<QIRCleanupPass> {
protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    // The cleanup canonicalizer skips region simplification, whose dead-value
    // analysis dominates large programs; erasing unreachable blocks suffices.
    IRRewriter rewriter(moduleOp.getContext());
    for (auto function : moduleOp.getOps<LLVM::LLVMFuncOp>()) {
      std::ignore = eraseUnreachableBlocks(rewriter, function.getBody());
      function.walk(
          [&](LLVM::TruncOp op) { legalizeTruncation(op, rewriter); });
    }
    removeUnusedDeclarations(moduleOp);
  }
};

} // namespace
} // namespace mlir::qir
