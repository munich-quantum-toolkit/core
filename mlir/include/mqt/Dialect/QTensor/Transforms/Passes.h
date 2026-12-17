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

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

#include <cstdint>
#include <optional>

namespace mlir::qtensor {

class AllocOp;

/// Return the number of slots retained by static compaction, the declared
/// width for unsupported accesses, or nullopt for a dynamic size.
[[nodiscard]] std::optional<int64_t> compactedSize(AllocOp alloc);

#define GEN_PASS_DECL
#include "mqt/Dialect/QTensor/Transforms/Passes.h.inc" // IWYU pragma: export

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "mqt/Dialect/QTensor/Transforms/Passes.h.inc" // IWYU pragma: export

} // namespace mlir::qtensor
