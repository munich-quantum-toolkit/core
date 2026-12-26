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

#include "bench/CostEvaluation.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace mqt::bench {

/// A native circuit and a minimum-SWAP route on its placement target.
struct RoutingBenchmark {
  mlir::QCProgram program;
  mlir::CompilerTarget target;
  int64_t depth;
  uint64_t seed;
  /// Target site ID for each program qubit in register order.
  std::vector<int64_t> initialLayout;
  /// Each entry gives the number of preceding source gates and two site IDs.
  std::vector<std::tuple<size_t, int64_t, int64_t>> swaps;

  [[nodiscard]] CostReference reference() const {
    return {.metric = CostMetric::InsertedSwaps, .minimum = swaps.size()};
  }
};

/// Generate a circuit of unit-gate depth `depth` with a known routing cost.
///
/// Minimize adjacent SWAP insertions with free initial and final layouts,
/// preserving every gate and the order on each wire. A positive cost requires
/// a triangle-free placement graph and six layers per requested SWAP.
/// With zero insertions the layout also attains minimum depth in this model.
/// Neither bound applies after resynthesis.
[[nodiscard]] llvm::Expected<RoutingBenchmark>
generateRoutingBenchmark(const mlir::CompilerTarget& target, int64_t depth,
                         uint64_t seed = 10, int64_t swaps = 0);

/// A full-unitary benchmark on a tree with local unitaries and adjacent CX.
///
/// The minimum allows free input and output layouts and no auxiliary sites.
/// The reference circuit uses the same program qubits as the source.
class TreeBenchmark {
public:
  [[nodiscard]] const mlir::CompilerTarget& target() const { return target_; }
  [[nodiscard]] uint64_t seed() const { return seed_; }
  /// Map each program qubit index to its site in the reference circuit.
  [[nodiscard]] const std::vector<int64_t>& initialLayout() const {
    return initialLayout_;
  }
  /// Return the interaction angle in radians.
  [[nodiscard]] double angle() const { return angle_; }
  [[nodiscard]] CostReference reference() const {
    return {
        .metric = CostMetric::NativeCXCount,
        .minimum = 2 * (target_.numSites() - 1),
    };
  }

private:
  // Only these two families establish the CX bound on a validated tree.
  friend class Hopping;
  friend class MaxCut;
  TreeBenchmark(const mlir::CompilerTarget& target, uint64_t seed,
                double scale);
  // Keep the angle bound with its family when copying or assigning instances.
  TreeBenchmark(const TreeBenchmark&) = default;
  TreeBenchmark(TreeBenchmark&&) = default;
  TreeBenchmark& operator=(const TreeBenchmark&) = default;
  TreeBenchmark& operator=(TreeBenchmark&&) = default;
  ~TreeBenchmark() = default;

  mlir::CompilerTarget target_;
  uint64_t seed_;
  std::vector<int64_t> initialLayout_;
  double angle_;
};

enum class HoppingMethod : uint8_t { Grouped, Separate };

/// Jordan-Wigner hopping with shared or independent Pauli evolutions.
class Hopping final : public TreeBenchmark {
public:
  /// The edges must form a tree on sites 0 through edges.size().
  [[nodiscard]] static llvm::Expected<Hopping>
  create(llvm::ArrayRef<mlir::CompilerTarget::Coupling> edges,
         uint64_t seed = 10, HoppingMethod method = HoppingMethod::Grouped);

  [[nodiscard]] HoppingMethod method() const { return method_; }
  /// Generate the unplaced input program.
  [[nodiscard]] mlir::QCProgram generate() const;
  /// Generate a circuit that attains the CX minimum with initialLayout().
  [[nodiscard]] mlir::QCProgram generateReference() const;

private:
  Hopping(const mlir::CompilerTarget& target, uint64_t seed,
          HoppingMethod method)
      : TreeBenchmark(target, seed, 1.), method_(method) {}
  HoppingMethod method_;
};

/// One unmeasured MaxCut QAOA layer on the target tree.
class MaxCut final : public TreeBenchmark {
public:
  /// The edges must form a tree on sites 0 through edges.size().
  [[nodiscard]] static llvm::Expected<MaxCut>
  create(llvm::ArrayRef<mlir::CompilerTarget::Coupling> edges,
         uint64_t seed = 10);

  /// Generate the unplaced input program.
  [[nodiscard]] mlir::QCProgram generate() const;
  /// Generate a circuit that attains the CX minimum with initialLayout().
  [[nodiscard]] mlir::QCProgram generateReference() const;

private:
  using TreeBenchmark::TreeBenchmark;
};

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
