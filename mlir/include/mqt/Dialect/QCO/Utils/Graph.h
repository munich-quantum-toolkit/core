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

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <utility>

namespace mlir::qco {

/// Outgoing edges of a directed graph. Sinks may be omitted.
using Graph = llvm::DenseMap<size_t, SmallVector<size_t>>;

/// Return a directed cycle without its repeated vertex, or an empty vector.
[[nodiscard]] SmallVector<size_t> findCycle(const Graph& graph);

/// Return the vertices of an undirected graph in Cuthill–McKee order.
///
/// For each vertex in [0, size), neighbors returns a sized range of vertex
/// indices. Choose each component root and order each vertex's newly discovered
/// neighbors by increasing degree, breaking ties by vertex index.
[[nodiscard]] SmallVector<size_t> cuthillMcKeeOrder(size_t size,
                                                    auto neighbors) {
  const auto earlier = [&](size_t i, size_t j) {
    return std::pair{neighbors(i).size(), i} <
           std::pair{neighbors(j).size(), j};
  };
  auto roots = llvm::to_vector(llvm::seq(size));
  llvm::sort(roots, earlier);
  SmallVector<size_t> order;
  order.reserve(size);
  llvm::SmallBitVector seen(size);
  const auto visit = [&](size_t v) {
    if (!seen[v]) {
      seen[v] = true;
      order.push_back(v);
    }
  };
  size_t next = 0;
  for (auto root : roots) {
    visit(root);
    while (next < order.size()) {
      const auto first = order.size();
      for (auto v : neighbors(order[next++])) {
        visit(v);
      }
      llvm::sort(MutableArrayRef(order).drop_front(first), earlier);
    }
  }
  return order;
}
} // namespace mlir::qco
