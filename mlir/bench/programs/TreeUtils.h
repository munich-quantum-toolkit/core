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

#include "mqt/Compiler/Target.h"
#include "mqt/bench/Tree.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>

namespace mqt::bench::detail {

/// Validate the tree and draw the layout and interaction angle.
llvm::Expected<Tree>
makeTree(llvm::ArrayRef<mlir::CompilerTarget::Coupling> edges, uint64_t seed);

} // namespace mqt::bench::detail
