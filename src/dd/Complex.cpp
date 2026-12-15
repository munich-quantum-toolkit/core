/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/Complex.hpp"

#include "dd/ComplexValue.hpp"
#include "dd/RealNumber.hpp"

#include "llvm/Support/raw_ostream.h"

#include <string>

namespace dd {

std::string Complex::toString(bool formatted, int precision) const {
  return ComplexValue::toString(RealNumber::val(r), RealNumber::val(i),
                                formatted, precision);
}

void Complex::writeBinary(llvm::raw_ostream& os) const {
  RealNumber::writeBinary(r, os);
  RealNumber::writeBinary(i, os);
}

llvm::raw_ostream& operator<<(llvm::raw_ostream& os, const Complex& c) {
  return os << c.toString();
}
} // namespace dd
