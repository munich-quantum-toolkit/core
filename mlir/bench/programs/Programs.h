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

// Each emitter returns the benchmark outputs, or an empty list on failure.
// Class names in forward declarations cannot be parenthesized.
// NOLINTBEGIN(bugprone-macro-parentheses)
#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  class TYPE;                                                                  \
  SmallVector<Value> STEM(qc::QCProgramBuilder& builder, const TYPE& benchmark);
// NOLINTEND(bugprone-macro-parentheses)
#include "bench/BenchmarkFamilies.inc"

/// Apply controlled X to targets in [begin, end).
void applyFanOut(qc::QCProgramBuilder& builder, Value control, Value targets,
                 int64_t begin, int64_t end);

/// Measure the X parity of the register into result bit zero.
void measureXParity(qc::QCProgramBuilder& builder, Value data, int64_t size,
                    Value result);

/// Prepare a W state on size consecutive qubits starting at offset.
void prepareWState(qc::QCProgramBuilder& builder, Value qubits, Value offset,
                   int64_t size);

class Hopping;

void hopping(qc::QCProgramBuilder& builder, const Hopping& benchmark,
             ArrayRef<Value> wires, bool reference);

class MaxCut;

void maxCut(qc::QCProgramBuilder& builder, const MaxCut& benchmark,
            ArrayRef<Value> wires, bool reference);

struct Routing {
  const CompilerTarget& device;
  int64_t depth;
  uint64_t seed;
  int64_t swaps;
};

/// Initial placement and adjacent exchanges produced with the routing circuit.
struct Route {
  std::vector<int64_t> initialLayout;
  std::vector<std::tuple<size_t, int64_t, int64_t>> swaps;
};

llvm::Expected<Route> routing(qc::QCProgramBuilder& builder,
                              const Routing& benchmark);

} // namespace mqt::bench
