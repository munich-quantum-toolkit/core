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
    : cfg(config), gcLimit(config.initialGCLimit), memoryManager(&manager) {
  llvm::cantFail(resize(config.nVars));
}

Error UniqueTable::resize(const std::size_t nVars) {
  const auto oldSize = tables.size();
  if (nVars < oldSize) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "A unique table cannot be shrunk.");
  }
  tables.resize(nVars);
  stats.resize(nVars);
  for (auto i = oldSize; i < nVars; ++i) {
    tables[i].resize(cfg.nBuckets);
    stats[i].numBuckets = cfg.nBuckets;
  }
  cfg.nVars = nVars;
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
  for (auto& table : tables) {
    std::ranges::fill(table, nullptr);
  }
  for (auto& stat : stats) {
    stat.numEntries = 0U;
  }
  entryCount_ = 0U;
  memoryManager->sweep<Node>([&](Node& p) {
    if (!p.isMarked()) {
      return false;
    }
    p.unmark();
    auto& bucket = tables[p.v][hash(p)];
    p.setNext(bucket);
    bucket = &p;
    ++stats[p.v].numEntries;
    ++entryCount_;
    return true;
  });

  // Adapt the threshold to live entries so a mostly full table does not
  // trigger a complete scan on every subsequent collection request.
  const auto numEntries = getNumEntries();
  if (numEntries > gcLimit / 10 * 9) {
    gcLimit = numEntries + cfg.initialGCLimit;
  }
  return numEntriesBefore - numEntries;
}

template std::size_t UniqueTable::garbageCollect<vNode>(bool);
template std::size_t UniqueTable::garbageCollect<mNode>(bool);

void UniqueTable::clear() {
  for (auto& table : tables) {
    for (auto& bucket : table) {
      bucket = nullptr;
    }
  }
  gcLimit = cfg.initialGCLimit;
  entryCount_ = 0U;
  for (auto& stat : stats) {
    stat.numEntries = 0U;
  }
};

Expected<const TableStatistics&>
UniqueTable::getStats(const std::size_t idx) const {
  if (idx >= stats.size()) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "Unique table level is out of range.");
  }
  return stats[idx];
}

std::size_t UniqueTable::getNumEntries() const noexcept { return entryCount_; }

} // namespace dd
