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

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/QDMIAdapter.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <string>

namespace mlir {

/// A QPY circuit and its classical width, including temporary bits.
struct QPYExport {
  std::string payload;
  size_t rawWidth = 0;
};

/// Register the Python callbacks together so they always describe one writer.
struct QPYExporters {
  QPYExporter writer = nullptr;
  bool (*available)() = nullptr;
  llvm::Expected<QPYExport> (*withReadout)(QCProgram) = nullptr;
};

void setQPYExporters(QPYExporters exporters);

} // namespace mlir
