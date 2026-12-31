/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QDMIContext.h"

#include "qdmi/common/Common.hpp"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <system_error>
#include <utility>
#include <variant>

namespace mqt::runtime {

Context::Context(qdmi::Device device, mlir::TargetEnvironment environment,
                 qdmi::JobParameters defaults)
    : device_(std::move(device)), environment_(std::move(environment)),
      defaults_(std::move(defaults)) {
  for (auto& value : defaults_.custom) {
    if (!value) {
      continue;
    }
    if (auto* bytes = std::get_if<std::span<const std::byte>>(&*value)) {
      // Moving the inner vectors leaves their storage in place.
      *bytes = parameterBytes_.emplace_back(bytes->begin(), bytes->end());
    }
  }
}

Context::Context(const Context& source, qdmi::JobParameters parameters)
    : Context(source.device_, source.environment_, std::move(parameters)) {}

qdmi::JobParameters Context::jobParameters(size_t shots,
                                           std::optional<uint32_t> seed) const {
  auto parameters = defaults_;
  parameters.shots = shots;
  parameters.seed = seed;
  return parameters;
}

llvm::Expected<size_t>
Context::suggestBatchSize(size_t limit, size_t shots,
                          std::optional<uint32_t> seed) const {
  auto format = mlir::qdmiFormatForPayload(environment_.payloadSpecification());
  if (!format) {
    return format.takeError();
  }
  return device_.suggestBatchSize(*format, limit, jobParameters(shots, seed));
}

llvm::Expected<qdmi::Batch>
Context::batch(llvm::ArrayRef<const mlir::CompiledProgram*> programs,
               llvm::ArrayRef<size_t> shots, std::optional<uint32_t> seed,
               size_t maxRetries) const {
  auto parameters = defaults_;
  parameters.seed = seed;
  if (shots.size() == 1) {
    parameters.shots = shots.front();
    shots = {};
  } else if (shots.empty() && !programs.empty()) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "Expected at least one shot count");
  }
  return mlir::prepareProgramBatch(device_, programs, parameters, &environment_,
                                   maxRetries, shots);
}

llvm::Expected<std::optional<qdmi::Job>>
Context::trySubmit(llvm::ArrayRef<const mlir::CompiledProgram*> programs,
                   const qdmi::JobParameters& parameters) const {
  return mlir::trySubmitPrograms(device_, programs, parameters, &environment_);
}

} // namespace mqt::runtime
