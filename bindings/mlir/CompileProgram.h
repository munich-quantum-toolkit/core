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
#include "qdmi/QDMI.hpp"

#include "nanobind/nanobind.h"

#include "llvm/ADT/StringRef.h"

#include <optional>

namespace mqt {
namespace nb = nanobind;
void registerOutputFormats(nb::module_& m);
void registerCompilation(nb::module_& m);

/// Shared input conversions for verification, simulation and direct submission.
[[nodiscard]] mlir::CompilerInput importProgram(nb::handle program);
[[nodiscard]] mlir::QCOProgram lowerToQCO(mlir::CompilerInput input);
[[nodiscard]] std::optional<mlir::InputFormat>
sourceFormat(llvm::StringRef input);
void checkSessionParameters(nb::handle target,
                            const std::optional<nb::dict>& session);
[[nodiscard]] qdmi::Device
resolveDevice(nb::handle target, const std::optional<nb::dict>& session);
} // namespace mqt
