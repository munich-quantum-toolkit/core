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

#include "mqt/Dialect/QC/Translation/StandardGate.h"

#include "llvm/ADT/StringRef.h"

#include <array>

namespace mlir::qc {

struct QuakeGate {
  llvm::StringRef name;
  StandardGate gate;
};

inline constexpr auto QUAKE_GATES = std::to_array<QuakeGate>({
    {"h", StandardGate::H},
    {"phase", StandardGate::GPhase},
    {"phased_rx", StandardGate::R},
    {"r1", StandardGate::P},
    {"rx", StandardGate::RX},
    {"ry", StandardGate::RY},
    {"rz", StandardGate::RZ},
    {"s", StandardGate::S},
    {"swap", StandardGate::SWAP},
    {"t", StandardGate::T},
    {"u2", StandardGate::U2},
    {"u3", StandardGate::U},
    {"x", StandardGate::X},
    {"y", StandardGate::Y},
    {"z", StandardGate::Z},
});

} // namespace mlir::qc
