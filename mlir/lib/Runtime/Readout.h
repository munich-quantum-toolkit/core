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

#include "mqt/Compiler/ResultLayout.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <optional>
#include <string>
#include <utility>

namespace mqt::runtime {

/// Validated logical outcomes and their multiplicities.
///
/// Ordered SHOTS additionally retain an outcome index for every shot.
/// Histograms have no order; aggregate consumers sum projected collisions.
struct Readout {
  llvm::SmallVector<std::pair<std::string, size_t>> outcomes;
  llvm::SmallVector<size_t> order;
};

/// Visit the outcome of every shot.
///
/// Shots are visited in their retained order, or grouped by outcome when the
/// readout has no order.
template <class Visitor>
void forEachShot(const Readout& readout, Visitor visit) {
  if (!readout.order.empty()) {
    for (const auto index : readout.order) {
      visit(readout.outcomes[index].first);
    }
    return;
  }
  for (const auto& [bits, count] : readout.outcomes) {
    for (size_t shot = 0; shot < count; ++shot) {
      visit(bits);
    }
  }
}

/// Decode distinct raw outcomes once, merging equal logical outcomes.
///
/// Retain per-shot outcome indices for consumers that need sample order.
[[nodiscard]] llvm::Expected<Readout>
decodePackedReadout(const llvm::iterator_range<llvm::SplittingIterator>& rows,
                    size_t rowCount, std::optional<size_t> width, size_t shots,
                    const std::optional<mlir::ResultLayout>& layout,
                    mlir::Endianness endianness = mlir::Endianness::MSB,
                    bool retainOrder = true);

} // namespace mqt::runtime
