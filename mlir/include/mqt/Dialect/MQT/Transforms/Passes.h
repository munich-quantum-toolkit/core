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
#include "mlir/Support/LLVM.h"

#include <cstdint>
#include <memory>
#include <string>

namespace mlir {
class CompilerTarget;
class GreedyRewriteConfig;
class MemRefType;
class ModuleOp;
class RewritePatternSet;
class Value;
} // namespace mlir

namespace mlir::mqt {

/// Expand ranked array copies into elementwise loads and stores unless the
/// target has a direct lowering for the source and destination layouts.
[[nodiscard]] LogicalResult
lowerArrayCopies(ModuleOp moduleOp,
                 function_ref<bool(MemRefType, MemRefType)> keepCopy = nullptr);

/// Fold array views into their accesses and lower the resulting affine indices.
[[nodiscard]] LogicalResult foldArrayViews(ModuleOp moduleOp);

/// Skip the extra control-flow walk when rewriting single-block regions.
[[nodiscard]] GreedyRewriteConfig localRewriteConfig();

/// Canonicalize structured programs with the pass's usual top-down traversal.
[[nodiscard]] std::unique_ptr<Pass>
createStructuredCanonicalizer(bool cseBetweenIterations = false);

/// Propagate scoped QCO branch conditions.
void simplifyClassicalControl(Operation* operation);

/// Combine rotations before placement or at the supplied physical sites.
void populateTwoQubitRotationPatterns(
    RewritePatternSet& patterns, const CompilerTarget* target,
    const DenseMap<Value, int64_t>* sites = nullptr);

#define GEN_PASS_DECL
#include "mqt/Dialect/MQT/Transforms/Passes.h.inc" // IWYU pragma: export

#define GEN_PASS_REGISTRATION
#include "mqt/Dialect/MQT/Transforms/Passes.h.inc" // IWYU pragma: export

} // namespace mlir::mqt
