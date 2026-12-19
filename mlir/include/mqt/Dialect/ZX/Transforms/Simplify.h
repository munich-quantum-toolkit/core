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

#include "mlir/Support/LogicalResult.h"

#include <cstdint>

namespace mlir::zx {
class DiagramOp;

/// Apply exact tensor-preserving rewrites to a verified ZX diagram.
///
/// Return success at a fixed point. Stop after at most `maxRewrites`
/// successful rewrites. A negative budget or exhaustion before convergence
/// returns failure. The partially simplified diagram remains valid and
/// represents the original linear map, including its global phase.
[[nodiscard]] LogicalResult simplifyZX(DiagramOp diagram, int64_t maxRewrites);

namespace detail {
/// Deduct successful rewrites from a budget shared across simplification
/// stages.
[[nodiscard]] LogicalResult simplifyWithBudget(DiagramOp diagram,
                                               int64_t& remaining);
} // namespace detail
} // namespace mlir::zx
