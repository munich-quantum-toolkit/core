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

#include "mqt/Compiler/CompilationOptions.h"
#include "mqt/Support/Passes.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Error.h"

#include <optional>
#include <utility>

namespace mlir {

/// Trace a value-returning compilation step in the same context as its passes.
template <typename T>
[[nodiscard]] llvm::Expected<T> withActionTrace(
    MLIRContext& context, const CompilationOptions& options,
    llvm::function_ref<llvm::Expected<T>(const CompilationOptions&)> run) {
  std::optional<T> value;
  if (auto error = ::withActionTrace(
          context, options,
          [&](const CompilationOptions& stepOptions) -> llvm::Error {
            auto result = run(stepOptions);
            if (!result) {
              return result.takeError();
            }
            value.emplace(std::move(*result));
            return llvm::Error::success();
          })) {
    return std::move(error);
  }
  return std::move(*value);
}

} // namespace mlir
