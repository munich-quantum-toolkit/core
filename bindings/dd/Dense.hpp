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

#include "dd/DDDefinitions.hpp"
#include "dd/Node.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"

#include "llvm/Support/Error.h"

#include <complex>
#include <cstddef>
#include <utility>

namespace mqt {
using DenseMatrix =
    nanobind::ndarray<nanobind::numpy, std::complex<dd::fp>, nanobind::ndim<2>,
                      nanobind::c_contig, nanobind::device::cpu>;

/// Report invalid dense dimensions as ValueError in the compiler API.
inline dd::CVec denseEntries(llvm::Expected<dd::CVec> result) {
  if (!result) {
    throw nanobind::value_error(llvm::toString(result.takeError()).c_str());
  }
  return std::move(*result);
}

/// Materialize a DD directly into a NumPy-owned row-major matrix.
DenseMatrix toDenseMatrix(const dd::mEdge& matrix, size_t numQubits,
                          dd::fp threshold = 0.);
} // namespace mqt
