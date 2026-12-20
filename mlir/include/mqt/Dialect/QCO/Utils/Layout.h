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

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>

namespace mlir::qco {

/// A permutation of program slots onto hardware sites, including idle slots.
///
/// Both directions support constant-time lookup and swaps. The number of
/// slots must fit in the index type.
template <class T>
  requires(std::is_integral_v<T> && std::is_unsigned_v<T> &&
           !std::is_same_v<T, bool>)
class Layout {
  static constexpr T MAX_SIZE = std::numeric_limits<T>::max();

public:
  Layout() = default;

  /// Return the number of slots in the permutation.
  [[nodiscard]] size_t size() const { return programToHardware_.size(); }

  /// Append a slot at the matching hardware site and return its index.
  [[nodiscard]] T appendIdentity() {
    if (size() >= MAX_SIZE) {
      llvm::reportFatalUsageError("layout exceeds qubit index capacity");
    }
    const auto index = static_cast<T>(size());
    programToHardware_.push_back(index);
    hardwareToProgram_.push_back(index);
    return index;
  }

  /// Map each slot to the hardware site with the same index.
  static Layout identity(size_t width) {
    Layout layout(width);
    std::iota(layout.programToHardware_.begin(),
              layout.programToHardware_.end(), T{0});
    layout.hardwareToProgram_ = layout.programToHardware_;
    return layout;
  }

  /// Shuffle all slots using the given seed.
  static Layout random(size_t width, size_t seed) {
    auto layout = identity(width);
    auto& mapping = layout.programToHardware_;
    llvm::shuffle(mapping.begin(), mapping.end(), std::mt19937_64{seed});
    for (const auto [prog, hw] : enumerate(mapping)) {
      layout.hardwareToProgram_[hw] = static_cast<T>(prog);
    }
    return layout;
  }

  /// Construct a layout from a program-to-hardware permutation.
  static Layout fromMapping(ArrayRef<T> mapping) {
    Layout layout(mapping.size());
    llvm::fill(layout.hardwareToProgram_, MAX_SIZE);
    for (const auto [prog, hw] : enumerate(mapping)) {
      if (hw >= mapping.size() || layout.hardwareToProgram_[hw] != MAX_SIZE) {
        llvm::reportFatalUsageError("mapping must be a permutation");
      }
      layout.programToHardware_[prog] = hw;
      layout.hardwareToProgram_[hw] = static_cast<T>(prog);
    }
    return layout;
  }

  /// Return the program index at a hardware site.
  [[nodiscard]] T getProgramIndex(size_t hw) const {
    assert(hw < size() && "hardware index out of bounds");
    return hardwareToProgram_[hw];
  }

  /// Return the hardware site of a program index.
  [[nodiscard]] T getHardwareIndex(size_t prog) const {
    assert(prog < size() && "program index out of bounds");
    return programToHardware_[prog];
  }

  /// Lookup and return multiple hardware indices at once.
  template <typename... ProgIndices>
    requires(sizeof...(ProgIndices) > 0) &&
            ((std::is_convertible_v<ProgIndices, size_t>) && ...)
  [[nodiscard]] auto getHardwareIndices(ProgIndices... progs) const {
    return std::tuple{getHardwareIndex(static_cast<size_t>(progs))...};
  }

  /// Exchange the slots at two hardware sites.
  void swap(size_t hwA, size_t hwB) {
    const auto progA = getProgramIndex(hwA);
    const auto progB = getProgramIndex(hwB);
    std::swap(hardwareToProgram_[hwA], hardwareToProgram_[hwB]);
    std::swap(programToHardware_[progA], programToHardware_[progB]);
  }

  /// Return the hardware sites in program order.
  [[nodiscard]] ArrayRef<T> getProgramToHardware() const {
    return programToHardware_;
  }

  [[nodiscard]] bool operator==(const Layout& other) const {
    return programToHardware_ == other.programToHardware_;
  }

private:
  explicit Layout(size_t width) {
    if (width > MAX_SIZE) {
      llvm::reportFatalUsageError("layout exceeds qubit index capacity");
    }
    programToHardware_.resize_for_overwrite(width);
    hardwareToProgram_.resize_for_overwrite(width);
  }

  /// Maps a program qubit index to its hardware index.
  SmallVector<T> programToHardware_;
  /// Maps a hardware qubit index to its program index.
  SmallVector<T> hardwareToProgram_;
};
} // namespace mlir::qco
