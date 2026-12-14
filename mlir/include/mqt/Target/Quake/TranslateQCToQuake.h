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

#include <string>

namespace mlir {
class ModuleOp;

namespace qc {

/// Export a static QC entry point as generic Quake MLIR assembly.
///
/// Report unsupported operations through the source module's diagnostic engine.
[[nodiscard]] FailureOr<std::string> translateQCToQuake(ModuleOp moduleOp);

} // namespace qc
} // namespace mlir
