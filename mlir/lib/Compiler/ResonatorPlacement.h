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

#include "ResonatorScheduler.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <compare>
#include <cstddef>
#include <optional>

namespace mlir::resonator {
struct PlacementSwap {
  size_t gate, a, b; ///< Exchange these homes immediately before this gate.
  auto operator<=>(const PlacementSwap&) const = default;
};

struct Placement {
  using Layout = SmallVector<size_t, 16>;
  Layout initial; ///< Home of each program qubit before the first gate.
  SmallVector<PlacementSwap> swaps;
  // Original gate indices in execution order. Empty preserves source order.
  // SWAP positions refer to the selected order.
  SmallVector<size_t> order;

  [[nodiscard]] size_t gateIndex(size_t i) const {
    return order.empty() ? i : order[i];
  }

  /// Append vacant sites in ascending order to complete the permutation.
  [[nodiscard]] Layout sitePermutation(size_t numHomes) const;
};

/// Expand a routing SWAP as three CXs using R and CZ gates.
void forEachSwapGate(size_t a, size_t b,
                     function_ref<void(size_t, double, double)> rotate,
                     function_ref<void(size_t, size_t)> cz);

/// Undirected calibrated CZ edge. A direct CZ has no eligible buses.
struct PlacementEdge {
  size_t a, b;
  ArrayRef<size_t> buses;
  bool closed = false; ///< Only a can move to the selected bus.
};

/// Place program qubits and route CZs on the calibrated home graph.
std::optional<Placement> placeGates(ArrayRef<Gate> gates, size_t numQubits,
                                    size_t numHomes, size_t numBuses,
                                    ArrayRef<PlacementEdge> edges);
} // namespace mlir::resonator
