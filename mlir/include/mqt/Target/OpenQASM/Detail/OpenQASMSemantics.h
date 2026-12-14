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

#include "mqt/Target/OpenQASM/Detail/Frontend.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMSyntax.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/SourceMgr.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

namespace mlir::openqasm::frontend::detail {

/// A nonempty array selection along one dimension. A scalar selects one
/// element.
struct StaticArraySlice {
  int64_t offset;
  int64_t size;
  int64_t stride;
};

/// Return true if the bounds or the strides prove the selections disjoint.
[[nodiscard]] bool areDisjoint(StaticArraySlice lhs, StaticArraySlice rhs);

[[nodiscard]] AnalysisResult
analyzeSyntaxProgram(const SyntaxProgram& syntax,
                     const llvm::SourceMgr& sources, GatePolicy gatePolicy);

/// Resolve source-manager locations, sharing one file record per buffer and
/// include expansion.
class SourceLocationResolver {
public:
  /// `includeContexts` resolves the include sites of textually expanded
  /// statements; without a context, include sites come from `sources`.
  explicit SourceLocationResolver(
      const llvm::SourceMgr& sources,
      llvm::ArrayRef<SyntaxIncludeContext> includeContexts = {})
      : sources_(sources), includeContexts_(includeContexts) {}

  [[nodiscard]] SourceLocation
  resolve(llvm::SMLoc location,
          std::optional<SyntaxIncludeContextId> context = std::nullopt);

private:
  [[nodiscard]] std::shared_ptr<const SourceFile>
  getFile(unsigned bufferId, std::optional<SyntaxIncludeContextId> context);

  const llvm::SourceMgr& sources_;
  llvm::ArrayRef<SyntaxIncludeContext> includeContexts_;
  llvm::DenseMap<std::pair<SyntaxIncludeContextId, unsigned>,
                 std::shared_ptr<const SourceFile>>
      files_;
};

} // namespace mlir::openqasm::frontend::detail
