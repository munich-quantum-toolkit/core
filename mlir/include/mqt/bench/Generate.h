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

#include "mqt/Compiler/Programs.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mqt::bench {

/// A routing problem and a placement that achieves the requested depth.
struct RoutingBenchmark {
  mlir::QCProgram program;
  /// Target site ID for each program qubit in register order.
  std::vector<int64_t> initialLayout;
};

/// Generate a native circuit with a known optimal layout.
///
/// The target must provide sites and a supported two-qubit gate. Each layer
/// uses a common qubit, so preserving the gates and their order requires at
/// least `depth` layers. The returned layout attains that depth without swaps.
[[nodiscard]] llvm::Expected<RoutingBenchmark>
generateRoutingBenchmark(const mlir::CompilerTarget& target, int64_t depth,
                         uint64_t seed = 10);

/// A generated program and the normalized semantic instance that produced it.
struct GeneratedBenchmark {
  std::string benchmarkId;
  std::string caseId;
  std::string manifestJSON;
  mlir::QCProgram program;
};

// Class names in forward declarations cannot be parenthesized.
// NOLINTBEGIN(bugprone-macro-parentheses)
#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  class TYPE;                                                                  \
  /** Generate the QC program for a configured benchmark. */                   \
  [[nodiscard]] llvm::FailureOr<mlir::QCProgram> generate(                     \
      const TYPE& benchmark);
// NOLINTEND(bugprone-macro-parentheses)
#include "bench/BenchmarkFamilies.inc"

/// Parse a benchmark instance specification and generate the benchmark.
[[nodiscard]] llvm::FailureOr<GeneratedBenchmark>
generate(std::string_view instanceSpecificationJSON,
         std::string_view source = "<instance-specification>");

} // namespace mqt::bench
