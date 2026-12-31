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

#include "mqt/Dialect/QCO/Utils/VerificationTypes.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"

#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <stop_token>
#include <utility>

namespace mlir::zx::detail {

/// Pairs of sources for each selected bit. After the program wires,
/// the next two indices denote the constants zero and one.
struct Readout {
  SmallVector<std::pair<unsigned, unsigned>> wires;
  bool mismatch = false;
  bool fixed = false;
};

/// Test whether the normalized trace of L†R has unit magnitude.
///
/// Both maps must be contractions with the same free inputs and `width`
/// program outputs. Set hasAncillas if either map projects ancillas
/// onto zero. Such a map need not be an isometry. Transpose the maps only
/// for readout on unrestricted inputs. With fixed inputs, compare joint
/// effects on the free inputs. For a rejection, require a normalized
/// overlap deficit above minGap, or a distance above minGap for fixed
/// readout. For matching graphs from QCO lowering, phaseSlack bounds
/// the sum of absolute differences in stored half-angle units. Leave
/// phaseSlack at zero for arbitrary diagrams. Zero selects exact comparison.
/// Consumes the right graph and charges the shared rewrite budget.
[[nodiscard]] qco::VerificationVerdict
verifyOverlap(DiagramOp left, DiagramOp right, size_t width, bool hasAncillas,
              int64_t& remaining, const Readout* readout = nullptr,
              const std::stop_token& stop = {}, double minGap = 0.,
              double phaseSlack = 0.);

} // namespace mlir::zx::detail
