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

#include "mqt/Compiler/QDMIAdapter.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "qdmi/QDMI.hpp"
#include "qdmi/common/Common.hpp"

#include "llvm/ADT/ArrayRef.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace mqt::runtime {

/// Own a provider session, its target snapshot, and its default job parameters.
class Context {
public:
  Context(qdmi::Device device, mlir::TargetEnvironment environment,
          qdmi::JobParameters defaults = {});
  /// Reuse an open session and target snapshot with a new set of job
  /// parameters.
  Context(const Context& source, qdmi::JobParameters parameters);
  virtual ~Context() = default;
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  [[nodiscard]] const mlir::TargetEnvironment& environment() const noexcept {
    return environment_;
  }
  /// Build a submission's parameters. Byte spans borrow this context's storage.
  [[nodiscard]] qdmi::JobParameters
  jobParameters(size_t shots, std::optional<uint32_t> seed) const;
  /// Probe the selected target format before compiling the first batch.
  [[nodiscard]] llvm::Expected<size_t>
  suggestBatchSize(size_t limit, size_t shots,
                   std::optional<uint32_t> seed) const;
  /// Supply one shot count or one per input. The batch borrows payloads and
  /// parameter bytes from the programs and context.
  [[nodiscard]] llvm::Expected<qdmi::Batch>
  batch(llvm::ArrayRef<const mlir::CompiledProgram*> programs,
        llvm::ArrayRef<size_t> shots, std::optional<uint32_t> seed,
        size_t maxRetries) const;
  /// Submit compatible programs, or return nothing if the provider declines.
  [[nodiscard]] llvm::Expected<std::optional<qdmi::Job>>
  trySubmit(llvm::ArrayRef<const mlir::CompiledProgram*> programs,
            const qdmi::JobParameters& parameters) const;

private:
  qdmi::Device device_;
  mlir::TargetEnvironment environment_;
  qdmi::JobParameters defaults_;
  std::vector<std::vector<std::byte>> parameterBytes_;
};

} // namespace mqt::runtime
