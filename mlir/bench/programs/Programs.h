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

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>

namespace mlir::qc {
class QCProgramBuilder;
} // namespace mlir::qc

namespace mqt::bench {

using namespace mlir;

namespace detail {

/// Append a named array of rotation angles to the entry point.
Value angleInput(qc::QCProgramBuilder& builder, StringRef name, int64_t size);

/// Apply CX(i - 1, i) in ascending order for 1 <= i < size.
void applyCNOTChain(qc::QCProgramBuilder& builder, Value qubits, int64_t size);

} // namespace detail

// Each emitter returns the benchmark outputs, or an empty list on failure.
// Class names in forward declarations cannot be parenthesized.
// NOLINTBEGIN(bugprone-macro-parentheses)
#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  class TYPE;                                                                  \
  SmallVector<Value> STEM(qc::QCProgramBuilder& builder, const TYPE& benchmark);
// NOLINTEND(bugprone-macro-parentheses)
#include "bench/BenchmarkFamilies.inc"

} // namespace mqt::bench
