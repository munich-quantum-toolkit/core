/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QPEUtils.h"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "QFTUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace mqt::bench::detail {

using namespace mlir;

void measureEigenphase(qc::QCProgramBuilder& builder, int64_t precision,
                       Value result, Value initialPower,
                       const function_ref<Value(Value, Value)>& applyPower) {
  auto query = builder.allocQubitRegisterStorage(precision, "query");
  auto last = builder.indexConstant(precision - 1);
  builder.scfFor(0, precision, 1, initialPower, [&](Value i, ValueRange args) {
    auto index = arith::SubIOp::create(builder, last, i);
    auto control = builder.loadQubit(query, index);
    builder.h(control);
    return SmallVector<Value>{applyPower(control, args.front())};
  });
  qft(builder, query, precision, true);
  builder.measureQubitRegister(query, result, precision);
}

} // namespace mqt::bench::detail
