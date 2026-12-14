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
#include "dd/DDDefinitions.hpp"
#include "dd/RealNumber.hpp"

#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstddef>
#include <string>

namespace dd {

namespace constants {
namespace {
constexpr std::array<ComplexEntry, NUM_STATIC_ENTRIES> makeStaticEntries() {
  constexpr std::array<fp, 3> parts{0., SQRT2_2, 1.};
  std::array<ComplexEntry, NUM_STATIC_ENTRIES> entries{};
  for (std::size_t i = 0; i < NUM_STATIC_ENTRIES; ++i) {
    auto& entry = entries.at(i);
    entry.re = parts.at(i / 3U);
    entry.im = parts.at(i % 3U);
    entry.hash = ComplexEntry::hashOf(entry.re, entry.im);
  }
  return entries;
}
} // namespace

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
constinit std::array<ComplexEntry, NUM_STATIC_ENTRIES> staticEntries =
    makeStaticEntries();
} // namespace constants

std::string Complex::toString(bool formatted, int precision) const {
  return ComplexValue::toString(real(), imag(), formatted, precision);
}

void Complex::writeBinary(llvm::raw_ostream& os) const {
  RealNumber::writeBinary(real(), os);
  RealNumber::writeBinary(imag(), os);
}

llvm::raw_ostream& operator<<(llvm::raw_ostream& os, const Complex& c) {
  return os << c.toString();
}
} // namespace dd
