/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/RealNumber.hpp"

#include "dd/DDDefinitions.hpp"

#include "llvm/Support/raw_ostream.h"

#include <cmath>

namespace dd {
void RealNumber::writeBinary(const fp num, llvm::raw_ostream& os) {
  os.write(reinterpret_cast<const char*>(&num), sizeof(fp));
}

// The tolerance comparisons stay out of line. Inlining them at every call
// site makes IPO builds execute more instructions.
bool RealNumber::approximatelyEquals(const fp left, const fp right) noexcept {
  return std::abs(left - right) <= eps;
}

bool RealNumber::approximatelyZero(const fp e) noexcept {
  return std::abs(e) <= eps;
}
} // namespace dd
