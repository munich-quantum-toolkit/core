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
#include "mqt/Compiler/Target.h"
#include "mqt/bench/Tree.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace mqt::bench {

enum class HoppingMethod : uint8_t { Grouped, Separate };

/// Jordan-Wigner hopping with shared or independent Pauli evolutions.
class Hopping final {
public:
  /// Create an instance from a tree on sites zero through `edges.size()`.
  [[nodiscard]] static llvm::Expected<Hopping>
  create(llvm::ArrayRef<mlir::CompilerTarget::Coupling> edges,
         uint64_t seed = 10, HoppingMethod method = HoppingMethod::Grouped);

  [[nodiscard]] HoppingMethod method() const { return method_; }
  [[nodiscard]] const mlir::CompilerTarget& target() const {
    return tree_.target;
  }
  [[nodiscard]] uint64_t seed() const { return tree_.seed; }
  /// Site ID of each program qubit in the reference circuit.
  [[nodiscard]] const std::vector<int64_t>& initialLayout() const {
    return tree_.initialLayout;
  }
  /// Interaction angle in radians.
  [[nodiscard]] double angle() const { return tree_.angle; }
  [[nodiscard]] CostReference reference() const { return tree_.reference(); }

private:
  Hopping(detail::Tree tree, HoppingMethod method)
      : tree_(std::move(tree)), method_(method) {}
  detail::Tree tree_;
  HoppingMethod method_;
};

} // namespace mqt::bench
