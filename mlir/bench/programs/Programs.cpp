/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Programs.h"

#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"

#include <cstdint>

namespace mqt::bench::detail {

using namespace mlir;

Value angleInput(qc::QCProgramBuilder& builder, StringRef name, int64_t size) {
  auto* block = builder.getInsertionBlock();
  auto entry = cast<func::FuncOp>(block->getParentOp());
  auto type = RankedTensorType::get({size}, builder.getF64Type());
  auto input = block->addArgument(type, builder.getLoc());
  entry.setType(builder.getFunctionType(block->getArgumentTypes(),
                                        entry.getResultTypes()));
  entry.setArgAttr(input.getArgNumber(),
                   mlir::mqt::MQTDialect::InputNameAttrHelper::getNameStr(),
                   builder.getStringAttr(name));
  return input;
}

void applyCNOTChain(qc::QCProgramBuilder& builder, Value qubits, int64_t size) {
  auto one = builder.indexConstant(1);
  builder.scfFor(one, size, one, [&](Value i) {
    auto previous = arith::SubIOp::create(builder, i, one);
    builder.cx(builder.loadQubit(qubits, previous),
               builder.loadQubit(qubits, i));
  });
}

} // namespace mqt::bench::detail
