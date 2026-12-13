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
#include <string>

namespace mlir {
class CompilerTarget;
class RewritePatternSet;
class Value;
} // namespace mlir

namespace mlir::mqt {

/// Record which classical transformations have work in the current module.
///
/// Consecutive passes share one walk until a transformation changes the IR.
struct ClassicalWorkAnalysis {
  explicit ClassicalWorkAnalysis(Operation* operation);

  bool hasCalls = false;
  bool hasControlFlow = false;
  bool hasConditions = false;
  bool needsMemoryPromotion = false;
};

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
