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

namespace llvm {
class Error;
class StringRef;
} // namespace llvm

/// Select the registry file before opening any QDMI device.
[[nodiscard]] llvm::Error configureQDMIRegistry(llvm::StringRef path);

int mqtCoreRunCompiler(int argc, char** argv);
int mqtCoreRunBench(int argc, char** argv);
int mqtCoreRunProgram(int argc, char** argv);
int mqtCoreRunWorker(const char* endpoint);
