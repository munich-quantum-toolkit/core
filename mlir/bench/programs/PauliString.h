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

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "mlir/IR/Value.h"

#include <cstdint>

namespace mqt::bench::detail {

/// Apply X to every data qubit controlled by the ancilla.
inline void applyControlledXString(mlir::qc::QCProgramBuilder& builder,
                                   mlir::Value ancilla, mlir::Value data,
                                   int64_t size) {
  builder.scfFor(0, size, 1, [&](mlir::Value iv) {
    builder.cx(ancilla, builder.loadQubit(data, iv));
  });
}

/// Measure X parity into bit zero of the result register.
inline void measureXParity(mlir::qc::QCProgramBuilder& builder,
                           mlir::Value data, int64_t size, mlir::Value first,
                           mlir::Value result) {
  builder.h(first);
  builder.scfFor(1, size, 1, [&](mlir::Value iv) {
    auto qubit = builder.loadQubit(data, iv);
    builder.h(qubit);
    builder.cx(qubit, first);
  });
  builder.measure(first, result, 0);
}

/// Apply the unitary encoding of \f$(3I + X^{\otimes n}) / 4\f$.
void applyBlockEncoding(mlir::qc::QCProgramBuilder& builder,
                        mlir::Value ancilla, mlir::Value data, int64_t size);

} // namespace mqt::bench::detail
