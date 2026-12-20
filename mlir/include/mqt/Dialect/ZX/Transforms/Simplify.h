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
#include <stop_token>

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
/// Deduct successful rewrites from the shared simplification budget.
///
/// Retry on a closed trace with parity row additions and wider neighborhoods.
/// A stop request leaves the partially simplified diagram valid.
[[nodiscard]] LogicalResult simplifyWithBudget(DiagramOp diagram,
                                               int64_t& remaining,
                                               const std::stop_token& stop,
                                               bool retry = false);
} // namespace detail
} // namespace mlir::zx
