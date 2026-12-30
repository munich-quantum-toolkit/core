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

#include "Compiler/Diagnostics.h"

#include "nanobind/nanobind.h"

#include "mlir/IR/MLIRContext.h"

#include "llvm/Support/LogicalResult.h"

#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace mqt {
namespace nb = nanobind;

inline void requireValid(const mlir::Program& program) {
  if (!program.isValid()) {
    throw nb::builtin_exception(
        nb::exception_type::runtime_error,
        "This compiler program has already been consumed.");
  }
}

template <class ProgramType>
[[nodiscard]] inline ProgramType copyProgram(const ProgramType& program) {
  requireValid(program);
  return program.copy();
}

/// Run @p fn under a diagnostic handler and raise the chosen Python exception,
/// appending any emitted MLIR diagnostics to @p message.
template <nb::exception_type Exception = nb::exception_type::value_error,
          typename Fn>
inline auto withDiagnostics(mlir::MLIRContext* context, const char* message,
                            Fn&& fn, mlir::MLIRContext* other = nullptr) {
  mlir::CompilerDiagnostics diagnostics(
      context, other, mlir::CompilerDiagnostics::Capture::All);
  auto result = std::forward<Fn>(fn)();
  if (mlir::failed(result)) {
    std::string full = message;
    if (auto detail = diagnostics.takeMessage(); !detail.empty()) {
      full.append(": ").append(detail);
    }
    throw nb::builtin_exception(Exception, full.c_str());
  }
  if constexpr (!std::is_same_v<decltype(result), mlir::LogicalResult>) {
    return std::move(*result);
  }
}

template <class ProgramType>
[[nodiscard]] inline ProgramType copiedOrConsumed(ProgramType& program,
                                                  const bool copy) {
  requireValid(program);
  if (copy) {
    return program.copy();
  }
  return std::move(program);
}

using PythonSource = std::variant<std::string_view, nb::bytes>;

/// Borrow Python's text or binary buffer, including any embedded nulls.
[[nodiscard]] inline std::string_view sourceView(const PythonSource& source) {
  if (const auto* bytes = std::get_if<nb::bytes>(&source)) {
    return {bytes->c_str(), bytes->size()};
  }
  return std::get<std::string_view>(source);
}

} // namespace mqt
