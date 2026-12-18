/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Utils/Graph.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

#include <cstddef>
#include <optional>
#include <utility>

namespace mlir::qco {
void Graph::addEdge(size_t u, size_t v) {
  adj_[u].emplace_back(v);
  std::ignore = adj_[v]; // Ensure v exists in the map.
}

ArrayRef<size_t> Graph::getNeighbours(size_t id) const { return adj_.at(id); }

void Graph::clearEdges() {
  for_each(adj_, [](auto& kv) { kv.second.clear(); });
}

std::optional<SmallVector<size_t>> Graph::findCycle() const {
  struct Frame {
    size_t node;
    ArrayRef<size_t> edges;
  };

  SmallVector<Frame> stack;
  // A visited node has a position only while it is on the current DFS path.
  llvm::SmallDenseMap<size_t, std::optional<size_t>, 8> positions;
  for (const auto& [start, edges] : adj_) {
    if (edges.empty() || !positions.try_emplace(start, 0).second) {
      continue;
    }
    stack.emplace_back(start, edges);
    while (!stack.empty()) {
      auto& [node, remaining] = stack.back();
      if (remaining.empty()) {
        positions[node].reset();
        stack.pop_back();
        continue;
      }
      const auto next = remaining.front();
      remaining = remaining.drop_front();
      auto [it, fresh] = positions.try_emplace(next, stack.size());
      if (fresh) {
        stack.emplace_back(next, getNeighbours(next));
      } else if (it->second) {
        return llvm::map_to_vector(ArrayRef(stack).drop_front(*it->second),
                                   [](const Frame& f) { return f.node; });
      }
    }
  }
  return std::nullopt;
}

} // namespace mlir::qco
