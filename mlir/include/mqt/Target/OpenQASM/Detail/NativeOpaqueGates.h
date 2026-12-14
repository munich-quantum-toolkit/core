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

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"

#include <cstddef>

namespace mlir {

class ModuleOp;

namespace qc::detail {
/// Supply catalog bodies for opaque gates supported by the OpenQASM 2 receiver.
void defineNativeOpenQASM2OpaqueGates(
    ModuleOp moduleOp,
    llvm::function_ref<bool(StringRef name, size_t parameters, size_t qubits)>
        supportsGate);
} // namespace qc::detail

} // namespace mlir
