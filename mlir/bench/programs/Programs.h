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

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace mlir {
class CompilerTarget;
namespace qc {
class QCProgramBuilder;
} // namespace qc
} // namespace mlir

namespace mqt::bench {

using namespace mlir;

// Each measured emitter returns the benchmark outputs, or an empty list on
// failure. Class names in forward declarations cannot be parenthesized.
// NOLINTBEGIN(bugprone-macro-parentheses)
#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  class TYPE;                                                                  \
  SmallVector<Value> STEM(qc::QCProgramBuilder& builder, const TYPE& benchmark);
// NOLINTEND(bugprone-macro-parentheses)
#include "bench/BenchmarkFamilies.inc"

class Hopping;
class MaxCut;

void hopping(qc::QCProgramBuilder& builder, const Hopping& benchmark,
             ArrayRef<Value> wires, bool reference);
void maxCut(qc::QCProgramBuilder& builder, const MaxCut& benchmark,
            ArrayRef<Value> wires, bool reference);

/// Initial placement and adjacent exchanges produced with the routing circuit.
struct Route {
  std::vector<int64_t> initialLayout;
  std::vector<std::tuple<size_t, int64_t, int64_t>> swaps;
};

llvm::Expected<Route> routing(qc::QCProgramBuilder& builder,
                              const CompilerTarget& device, int64_t depth,
                              uint64_t seed, int64_t swaps);

} // namespace mqt::bench
