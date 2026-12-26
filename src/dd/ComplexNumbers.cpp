/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/ComplexNumbers.hpp"

#include "dd/Complex.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"

#include "llvm/Support/Error.h"

#include <cmath>
#include <system_error>

namespace dd {

llvm::Error ComplexNumbers::setTolerance(fp tol) {
  if (!std::isnormal(tol) || tol <= 0.) {
    return llvm::createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "DD tolerance must be positive and normal");
  }
  tolerance_ = tol;
  return llvm::Error::success();
}

// The tolerance comparisons stay out of line. Inlining them at every call
// site makes IPO builds execute more instructions.
bool ComplexNumbers::approximatelyEquals(const fp left,
                                         const fp right) noexcept {
  return std::abs(left - right) <= tolerance_;
}

bool ComplexNumbers::approximatelyZero(const fp value) noexcept {
  return std::abs(value) <= tolerance_;
}

fp ComplexNumbers::arg(const Complex& a) noexcept {
  const auto val = static_cast<ComplexValue>(a);
  return std::atan2(val.i, val.r);
}

} // namespace dd
