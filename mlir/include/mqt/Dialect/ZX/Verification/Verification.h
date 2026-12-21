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

#include "mlir/IR/OwningOpRef.h"

#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <stop_token>
#include <utility>

namespace mlir::zx {

/// Construct L†R by joining equally numbered outputs of L and R.
///
/// The diagrams must have matching input and output counts and declare the
/// same parameter IDs in any order. Neither diagram is modified. The result
/// belongs to the right context. Invalid inputs, mismatched interfaces and
/// unrepresentable phases or scalars produce a diagnostic and a null handle.
[[nodiscard]] OwningOpRef<DiagramOp> buildMiter(DiagramOp left,
                                                DiagramOp right);

namespace detail {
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
/// effects on the free inputs.
/// Consumes the right graph and charges the shared rewrite budget.
[[nodiscard]] qco::VerificationVerdict
verifyOverlap(DiagramOp left, DiagramOp right, size_t width, bool hasAncillas,
              int64_t& remaining, const Readout* readout = nullptr,
              const std::stop_token& stop = {});
} // namespace detail
} // namespace mlir::zx
