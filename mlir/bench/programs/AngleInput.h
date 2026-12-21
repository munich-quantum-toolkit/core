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

#include "mlir/IR/Value.h"

#include "llvm/ADT/StringRef.h"

#include <cstdint>

namespace mlir::qc {
class QCProgramBuilder;
} // namespace mlir::qc

namespace mqt::bench::detail {

/// A named array of rotation angles on the benchmark entry point.
class AngleInput {
public:
  AngleInput(mlir::qc::QCProgramBuilder& builder, llvm::StringRef name,
             int64_t size);

  [[nodiscard]] mlir::Value operator[](mlir::Value index) const;

private:
  mlir::qc::QCProgramBuilder& builder_;
  mlir::Value angles_;
};

} // namespace mqt::bench::detail
