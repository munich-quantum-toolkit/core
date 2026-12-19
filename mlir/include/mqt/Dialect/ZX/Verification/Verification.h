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

#include "mqt/Dialect/QCO/Utils/VerificationVerdict.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/OwningOpRef.h"

#include "llvm/ADT/SmallVector.h"

#include <cstddef>
#include <cstdint>
#include <stop_token>
#include <utility>

namespace mlir::zx {
inline constexpr int64_t DEFAULT_MAX_REWRITES = 100'000;

/// Construct L†R by joining equally numbered outputs of L and R.
///
/// The diagrams must have matching input and output counts and declare the
/// same parameter IDs in any order. Neither diagram is modified. The result
/// belongs to the right context. Invalid inputs, mismatched interfaces and
/// unrepresentable phases or scalars produce a diagnostic and a null handle.
[[nodiscard]] OwningOpRef<DiagramOp> buildMiter(DiagramOp left,
                                                DiagramOp right);

/// Check two coherent QCO functions for all quantum inputs and real parameters.
///
/// Return Unsupported unless both functions lower with convertToZX and have
/// matching qubit counts and parameter IDs. A global phase may depend on the
/// parameters. NotEquivalent refutes equality up to phase for at least one
/// assignment. The rewrite budget also covers enumerated residual assignments
/// and their parameter coefficients. Unresolved graphs, composition overflow
/// and exhausted budgets give Inconclusive.
[[nodiscard]] qco::VerificationVerdict
verify(func::FuncOp left, func::FuncOp right,
       int64_t maxRewrites = DEFAULT_MAX_REWRITES);

namespace detail {
/// Pairs of sources for each selected bit. After the program wires,
/// the next two indices denote the constants zero and one.
struct Readout {
  SmallVector<std::pair<unsigned, unsigned>> wires;
  bool mismatch = false;
  bool workspace = false;
  bool fixed = false;
};

/// Test whether the normalized trace of L†R has unit magnitude.
///
/// Both maps must be contractions with the same free inputs and `width`
/// program outputs. Transpose the maps only for readout on unrestricted
/// inputs. With fixed inputs, compare joint effects on the free inputs.
/// Consumes the right graph and charges the shared rewrite budget.
[[nodiscard]] qco::VerificationVerdict
verifyOverlap(DiagramOp left, DiagramOp right, size_t width, int64_t& remaining,
              const Readout* readout = nullptr,
              const std::stop_token& stop = {});
} // namespace detail
} // namespace mlir::zx
