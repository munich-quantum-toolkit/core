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

#include "mqt/Compiler/ProgramFormat.h"

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"

#include <cstddef>
#include <string>

namespace mlir {
class ModuleOp;

namespace qc {

#define GEN_PASS_DECL
#include "mqt/Target/OpenQASM/Passes.h.inc" // IWYU pragma: export

#define GEN_PASS_REGISTRATION
#include "mqt/Target/OpenQASM/Passes.h.inc" // IWYU pragma: export

/// Return OpenQASM 2 or 3 source for a prepared QC module.
///
/// The module must satisfy the QC program invariants, including a defined
/// `mqt.entry_point`, and `mqt-prepare-openqasm-export` must have run on it in
/// its context. The pass also registers the `arith` and `memref` value-bounds
/// models that emission queries to recover concatenations of dynamic array
/// slices; without them, such copies keep a scratch array or fail on the
/// storage limit. Emission borrows the module. An attached `mqt.target_env`
/// selects native gate names, alias phase corrections, and payload limits.
/// OpenQASM 3 can retain gates, classical subroutines with borrowed arrays,
/// and quantum subroutines with borrowed registers. Diagnostics report
/// failures.
///
/// For binary sampling, pass extraBits to store discarded measurements in
/// named registers. It receives the number of temporary bits following the
/// logical outputs in each raw sample.
[[nodiscard]] FailureOr<std::string> emitOpenQASM(ModuleOp moduleOp,
                                                  ProgramFormat format,
                                                  size_t* extraBits = nullptr);

} // namespace qc
} // namespace mlir
