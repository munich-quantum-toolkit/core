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

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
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
  size_t remaining = 4096;
  size_t uses = 0;

  static ImportContext acquire();
  void retain(const QCProgram& program, size_t inputSize = 0);
};

/// A generator can call any SDK importer before yielding to the compiler.
struct ImportCache {
  static constexpr unsigned IDLE_CAPACITY = 2;
  llvm::SmallVector<ImportContext, IDLE_CAPACITY> contexts;
  bool batch = false;
  static thread_local ImportCache current;

  /// Ordered delivery can stall behind one slow input. Keep enough work
  /// queued to overlap routing, and never evict a context just before reuse.
  static constexpr unsigned batchCapacity(unsigned workers) {
    return 4 * workers;
  }

  /// Share idle contexts between stream chunks. Only the outermost batch
  /// restores the scalar retention limit.
  [[nodiscard]] auto enterBatch() {
    const bool nested = std::exchange(batch, true);
    return llvm::scope_exit([this, nested] {
      batch = nested;
      if (!nested && contexts.size() > IDLE_CAPACITY) {
        contexts.truncate(IDLE_CAPACITY);
      }
    });
  }
};

/// Parse files and in-memory sources with the same diagnostics and ownership.
[[nodiscard]] llvm::Expected<CompilerInput>
importCompilerBuffer(std::unique_ptr<llvm::MemoryBuffer> buffer,
                     InputFormat format, QIRProfile* profile,
                     std::shared_ptr<MLIRContext> context = {});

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
