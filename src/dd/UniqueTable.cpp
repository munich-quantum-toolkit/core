/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/UniqueTable.hpp"

#include "dd/MemoryManager.hpp"
#include "dd/Node.hpp"
#include "dd/statistics/TableStatistics.hpp"

#include "llvm/Support/Error.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <system_error>

using llvm::createStringError;
using llvm::Error;
using llvm::Expected;

namespace dd {

Error UniqueTable::checkCapacity(const size_t initial, const size_t maximum) {
  if (!std::has_single_bit(initial) || !std::has_single_bit(maximum) ||
      maximum < initial) {
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "Unique table capacities must be powers of two, with maximum "
        "at least the initial capacity.");
  }
  return Error::success();
}

Expected<UniqueTable> UniqueTable::create(MemoryManager& manager,
                                          const UniqueTableConfig& config) {
  if (auto error = checkCapacity(config.nBuckets, config.maxBuckets)) {
    return error;
  }
  return UniqueTable(manager, config);
}

UniqueTable::UniqueTable(MemoryManager& manager,
                         const UniqueTableConfig& config)
    : initialBuckets(config.nBuckets), maxBuckets(config.maxBuckets),
      initialGCLimit(config.initialGCLimit), memoryManager(&manager),
      levels(config.nVars) {}

Error UniqueTable::resize(const std::size_t nVars) {
  if (nVars < levels.size()) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "A unique table cannot be shrunk.");
  }
  levels.resize(nVars);
  return Error::success();
}

bool UniqueTable::possiblyNeedsCollection() const {
  return getNumEntries() >= gcLimit;
}

template <class Node>
std::size_t UniqueTable::garbageCollect(const bool force) {
  const std::size_t numEntriesBefore = getNumEntries();
  if ((!force && numEntriesBefore < gcLimit) || numEntriesBefore == 0U) {
    return 0U;
  }

  // Few nodes survive most collections, so rebuild the buckets from a linear
  // walk over node memory instead of unlinking dead nodes chain by chain.
  clearBuckets();
  memoryManager->sweep<Node>([&](Node& p) {
    if (!p.isMarked()) {
      return false;
    }
    p.unmark();
    auto& level = levels[p.v];
    level.link(p, fullHash(p));
    ++level.numEntries;
    return true;
  });

  // Adapt the threshold to live entries so a mostly full table does not
  // trigger a complete scan on every subsequent collection request.
  entryCount_ = memoryManager->getStats().numUsed;
  if (entryCount_ > gcLimit / 10 * 9) {
    gcLimit = entryCount_ + initialGCLimit;
  }
  return numEntriesBefore - entryCount_;
}

template std::size_t UniqueTable::garbageCollect<vNode>(bool);
template std::size_t UniqueTable::garbageCollect<mNode>(bool);

void UniqueTable::clearBuckets() {
  for (auto& level : levels) {
    std::ranges::fill(level.buckets, Bucket{});
    level.numEntries = 0U;
  }
}

void UniqueTable::clear() {
  clearBuckets();
  memoryManager->reset();
  nextId_ = 0U;
  gcLimit = initialGCLimit;
  entryCount_ = 0U;
}

Expected<TableStatistics> UniqueTable::getStats(const std::size_t idx) const {
  if (idx >= levels.size()) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "Unique table level is out of range.");
  }
  const auto& level = levels[idx];
  return TableStatistics{
      .numBuckets = level.buckets.size(),
      .numEntries = level.numEntries,
      .lookups = level.lookups,
  };
}

std::size_t UniqueTable::getNumEntries() const noexcept { return entryCount_; }

} // namespace dd
