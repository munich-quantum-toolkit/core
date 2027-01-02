/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Dialect/QC/Translation/StandardGate.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace mlir::openqasm::frontend {

enum class GateAvailability : uint8_t {
  Language,
  StandardLibrary,
  QELib1,
  StandardLibraryAndQELib1,
  Compatibility,
  Native,
};

struct GateCatalogEntry {
  GateCatalogEntry(llvm::StringRef name, qc::StandardGate gate,
                   size_t controlCount, GateAvailability availability,
                   bool variadicControls = false,
                   bool inverse = false) noexcept;

  llvm::StringRef name;
  qc::StandardGate gate;
  size_t parameterCount;
  size_t controlCount;
  size_t targetCount;
  GateAvailability availability;
  bool variadicControls;
  bool inverse;

  [[nodiscard]] size_t qubitCount() const { return controlCount + targetCount; }

  /// Return the trailing ancilla count, or no value for an invalid width.
  [[nodiscard]] std::optional<size_t> ancillaCount(size_t operands) const;
};

[[nodiscard]] llvm::ArrayRef<GateCatalogEntry> getGateCatalog();

[[nodiscard]] const GateCatalogEntry* lookupGate(llvm::StringRef name);

/// Resolve a gate call using the additional spellings of compiler targets.
[[nodiscard]] const GateCatalogEntry* lookupNativeGate(llvm::StringRef name);

/// Return whether the OpenQASM spelling has a different phase from QC.
[[nodiscard]] inline bool hasSpecialUPhase(llvm::StringRef name) {
  return name == "U" || name == "u2" || name == "u3";
}

[[nodiscard]] llvm::StringRef canonicalGateName(qc::StandardGate gate);

} // namespace mlir::openqasm::frontend
