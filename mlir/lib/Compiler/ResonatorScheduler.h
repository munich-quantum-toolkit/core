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
#include "llvm/ADT/STLFunctionalExtras.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace mlir::resonator {

// Shared, dimensionless priorities for placement and MOVE insertion.
// Count a two-qubit gate as two rotation layers. Waiting in a resonator
// is more expensive than waiting at home.
inline constexpr size_t TWO_QUBIT_LAYERS = 2;
inline constexpr size_t MOVE_WEIGHT = 8;
inline constexpr size_t BUS_IDLE_WEIGHT = 4;

struct Gate {
  uint64_t a;
  std::optional<uint64_t> b; ///< Second site of a CZ, if present.
};

struct PlacedGate {
  size_t a;
  std::optional<size_t> b; ///< Second home for a CZ.
  ArrayRef<size_t> buses;  ///< Empty for gates executed at home.
};

using EmitMove = function_ref<void(size_t, size_t)>;
using EmitCZ = function_ref<void(size_t, size_t, size_t)>;
using EmitHomeGate = function_ref<void(size_t)>;

/// Schedule a placed run of rotations and CZs on shared resonators.
///
/// Homes and resonators use separate dense indices. A CZ with no eligible
/// buses executes directly between homes. Callbacks receive (home, bus)
/// for a MOVE, (gate index, stationary home, bus) for a mediated CZ, and
/// a gate index for a gate at home. All states start and finish at home.
void schedulePlacedGates(ArrayRef<PlacedGate> gates, size_t numHomes,
                         size_t numBuses, EmitMove move, EmitCZ cz,
                         EmitHomeGate emitHome);

/// Group CZs by resident and bus, including on an ideal star during placement.
void scheduleVisits(ArrayRef<PlacedGate> gates, size_t numHomes,
                    size_t numBuses, EmitMove move, EmitCZ cz,
                    EmitHomeGate emitHome);

} // namespace mlir::resonator
