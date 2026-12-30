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

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cstddef>
#include <memory>
#include <utility>

namespace mlir {
class DialectRegistry;

/// Share validated targets between passes and program copies in a compiler
/// context.
void registerTargetAttributeCache(DialectRegistry& registry);

/// Importers can reuse a context once its last program has been released.
struct ImportContext {
  std::shared_ptr<MLIRContext> context;
  static constexpr size_t MAX_OPERATIONS = 4096;
  size_t remaining = MAX_OPERATIONS;
  size_t uses = 0;

  static ImportContext acquire();
  void retain(const QCProgram& program);
};

/// A generator can import through an SDK before yielding to the compiler.
/// Nested batches save and restore the calling thread's cache.
struct ImportCache {
  llvm::SmallVector<ImportContext, 2> contexts;
  bool batch = false;

  static ImportCache& current();
};

/// Parse a source buffer with the same diagnostics and context policy as files.
[[nodiscard]] llvm::Expected<CompilerInput>
importCompilerBuffer(std::unique_ptr<llvm::MemoryBuffer> buffer,
                     InputFormat format, std::shared_ptr<MLIRContext> context,
                     QIRProfile* profile = nullptr);

/// Move module ownership between program types inside the compiler library.
///
/// Pipelines that verify their result use this instead of the program
/// factories, which verify the module again.
struct ProgramAccess {
  using Storage = Program::Storage;

  /// Take ownership of a program's context and module.
  [[nodiscard]] static Storage release(Program&& program) {
    return std::move(program).releaseStorage();
  }

  /// Adopt a verified, linear QCO module.
  [[nodiscard]] static QCOProgram makeQCO(Storage storage) {
    return QCOProgram(std::move(storage));
  }
};

} // namespace mlir
