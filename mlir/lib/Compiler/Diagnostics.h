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

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

namespace mlir {
class CompilerDiagnostics {
public:
  enum class Capture : uint8_t { Errors, All, Summary };

  explicit CompilerDiagnostics(MLIRContext* context,
                               MLIRContext* other = nullptr,
                               Capture capture = Capture::Errors) {
    // Program verification borrows both contexts and walks on the caller.
    const auto collect =
        [this, other, capture,
         caller = std::this_thread::get_id()](Diagnostic& diagnostic) {
          if ((capture != Capture::All &&
               diagnostic.getSeverity() != DiagnosticSeverity::Error) ||
              (other != nullptr && std::this_thread::get_id() != caller)) {
            return failure();
          }
          if (capture == Capture::Summary) {
            // An operation note may contain the entire program.
            if (message.empty()) {
              message = diagnostic.str();
            }
            return success();
          }
          if (!message.empty()) {
            message.push_back('\n');
          }
          llvm::raw_string_ostream stream(message);
          print(stream, diagnostic);
          for (auto& note : diagnostic.getNotes()) {
            stream << "\nnote: ";
            print(stream, note);
          }
          return success();
        };
    handler.emplace(context, collect);
    if (other != nullptr && other != context) {
      second.emplace(other, collect);
    }
  }

  [[nodiscard]] std::string takeMessage() { return std::move(message); }

  [[nodiscard]] llvm::Error
  takeError(std::error_code code = llvm::inconvertibleErrorCode()) {
    if (message.empty()) {
      message = "Compiler action failed";
    }
    return llvm::createStringError(std::move(message), code);
  }

private:
  static void print(llvm::raw_ostream& stream, Diagnostic& diagnostic) {
    if (!llvm::isa<UnknownLoc>(diagnostic.getLocation())) {
      stream << diagnostic.getLocation() << ": ";
    }
    diagnostic.print(stream);
  }

  std::string message;
  std::optional<ScopedDiagnosticHandler> handler;
  std::optional<ScopedDiagnosticHandler> second;
};
} // namespace mlir
