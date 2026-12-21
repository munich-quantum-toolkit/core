/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/VQEAnsatz.hpp"

#include "bench/BenchmarkBase.hpp"
#include "bench/Fields.hpp"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <system_error>

namespace mqt::bench {

VQEAnsatz::VQEAnsatz(VQEAnsatzOptions options)
    : BenchmarkBase(options, options.qubits) {}

llvm::Expected<VQEAnsatz> VQEAnsatz::create(VQEAnsatzOptions options) {
  if (auto error = validateFields(options, "VQE ansatz")) {
    return error;
  }
  if (options.depth >= VQEAnsatzOptions::MAX_PARAMETERS / options.qubits /
                           options.rotationAxes().size()) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "VQE ansatz parameter count must fit circuit input dimensions");
  }
  return VQEAnsatz(options);
}

size_t VQEAnsatz::numParameters() const noexcept {
  return options_.qubits * options_.rotationAxes().size() *
         (options_.depth + 1);
}

} // namespace mqt::bench
