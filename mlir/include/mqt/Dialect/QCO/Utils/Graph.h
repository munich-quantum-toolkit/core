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

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <optional>
#include <utility>

namespace mlir::qco {

/// A directed graph.
class Graph {
public:
  /// Construct graph from node identifiers.
  explicit Graph(ArrayRef<size_t> nodes) {
    for_each(nodes, [this](const auto u) { std::ignore = adj_[u]; });
  }

  /// Add a directed edge to the internal representation of the graph.
  ///
  /// Implicitly adds nodes.
  void addEdge(size_t u, size_t v);

  /// Return the neighbours of a node.
  [[nodiscard]] ArrayRef<size_t> getNeighbours(size_t id) const;

  /// Iterate over node identifiers until the graph is modified.
  [[nodiscard]] auto getNodes() const { return adj_.keys(); }

  /// Return the degree of a node.
  [[nodiscard]] size_t getDegree(const size_t id) const {
    return adj_.at(id).size();
  }

  /// Remove the edges from the graph.
  ///
  /// Keep the nodes.
  void clearEdges();

  /// Return cycle in graph or `std::nullopt` if none exists.
  ///
  /// Implements an iterative depth-first search inspired by LLVM's SCC
  /// utilities. For a cycle [A, B, C, A], the function returns [A, B, C].
  [[nodiscard]] std::optional<SmallVector<size_t>> findCycle() const;

private:
  llvm::DenseMap<size_t, SmallVector<size_t>> adj_;
};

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
