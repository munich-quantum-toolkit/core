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

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <optional>

namespace mlir {
class CompilerTarget;

namespace qco {
/// One neighbor in the weighted interaction graph of the program qubits.
struct Interaction {
  size_t neighbor;
  size_t weight;
};

/// A wire and the index of its parent in postorder.
struct TreeVertex {
  size_t wire;
  size_t parent = 0;
};

/// Map a simple undirected interaction graph to adjacent target sites.
///
/// With @p tree, the last wire is the root and must have a fixed
/// interaction. All earlier wires must be isolated. On success each
/// of them names a later parent connected by a supported edge.
/// Include only edges whose weight exceeds @p cutoff. Complete the
/// permutation with the unused sites.
/// Deduct attempted program-wire assignments from @p budget.
/// With @p attachLeaf, replace one edge of a single cycle by a distance-two
/// interaction, attaching its final wire to a cycle with one fewer vertex.
/// If the search runs out of budget, store its deepest partial assignment in
/// @p partial when requested. An unassigned wire has index target.numSites().
[[nodiscard]] std::optional<SmallVector<size_t>>
findTopologyLayout(ArrayRef<SmallVector<Interaction>> interactions,
                   const CompilerTarget& target, size_t& budget,
                   size_t cutoff = 0, bool attachLeaf = false,
                   SmallVectorImpl<size_t>* partial = nullptr,
                   MutableArrayRef<TreeVertex> tree = {});

/// Place the roots of the given wires at distinct vertices and fill idle sites.
LogicalResult placeOnSites(func::FuncOp entry, const CompilerTarget& target,
                           DenseMap<Value, size_t> sites);

} // namespace qco
} // namespace mlir
