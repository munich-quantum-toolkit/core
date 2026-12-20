/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file UniqueTable.hpp
/// Data structure for uniquely storing DD nodes

#pragma once

#include "dd/Edge.hpp"
#include "dd/FilteredBucket.hpp"
#include "dd/MemoryManager.hpp"
#include "dd/Node.hpp"
#include "dd/statistics/TableStatistics.hpp"

#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace dd {

/// Data structure for uniquely storing DD nodes
class UniqueTable {
public:
  /// The initial garbage collection limit.
  ///
  /// The initial garbage collection limit is the number of entries that
  /// must be present in the table before garbage collection is triggered.
  /// Increasing this number reduces the number of garbage collections, but
  /// increases the memory usage.
  static constexpr std::size_t INITIAL_GC_LIMIT = 131072U;

  struct UniqueTableConfig {
    /// The number of variables
    std::size_t nVars = 0U;

    /// Buckets allocated on first use of a level (must be a power of two).
    std::size_t nBuckets = 64U;

    /// The initial garbage collection limit
    std::size_t initialGCLimit = INITIAL_GC_LIMIT;

    /// Per-level bucket ceiling; must be a power of two and at least nBuckets.
    ///
    /// Set equal to nBuckets for fixed sizing. clear() retains grown
    /// capacities.
    size_t maxBuckets = 1048576U;
  };

  /// Validate capacities and create a table.
  ///
  /// The manager must be dedicated to this table, allocate the node type
  /// used in lookup and outlive the table.
  [[nodiscard]] static llvm::Expected<UniqueTable>
  create(MemoryManager& manager, const UniqueTableConfig& config);

  /// Grow the table without invalidating existing entries.
  ///
  /// @param nVars The requested number of levels.
  /// Returns an error if nVars is less than the current number of
  /// levels.
  [[nodiscard]] llvm::Error resize(std::size_t nVars);

  template <class Node>
  [[nodiscard]] static bool nodesAreEqual(const Node& p, const Node& q) {
    // Child weights are interned, so equal weights share one handle.
    return std::ranges::equal(p.e, q.e, [](const auto& a, const auto& b) {
      return a.p == b.p && a.w == b.w;
    });
  }

  // Lookup a node in the unique table for the appropriate variable and insert
  // it if it has not been found. Only normalized nodes shall be stored.
  template <class Node> [[nodiscard]] Node* lookup(Node* p) {
    static_assert(std::is_base_of_v<NodeBase, Node>,
                  "Node must be derived from NodeBase");
    // there are unique terminal nodes
    if (NodeBase::isTerminal(p)) {
      return p;
    }

    const auto full = fullHash(*p);
    auto& level = levels[p->v];
    ++level.lookups;
    if (level.buckets.empty()) {
      level.buckets.resize(cfg.nBuckets);
    } else if (auto* match = searchTable(*p, level.bucket(full), full)) {
      return match;
    }

    // Rehashing only this level preserves node addresses and roots.
    if (level.numEntries >= Bucket::MAX_LOAD * level.buckets.size() &&
        level.buckets.size() < cfg.maxBuckets) {
      grow<Node>(level);
    }

    if (p->id == 0U) {
      if (nextId_ == std::numeric_limits<uint32_t>::max()) {
        llvm::report_fatal_error("Unique table node IDs exhausted.");
      }
      p->id = ++nextId_;
    }
    level.link(*p, full);
    ++level.numEntries;
    ++entryCount_;

    return p;
  }

  /// Get a snapshot of the statistics for a level.
  ///
  /// @param idx The level index.
  /// Returns an error if idx does not name an allocated level.
  [[nodiscard]] llvm::Expected<TableStatistics> getStats(std::size_t idx) const;

  /// Get the total number of entries
  [[nodiscard]] std::size_t getNumEntries() const noexcept;

  /// Determine whether the table possibly requires garbage collection.
  [[nodiscard]] bool possiblyNeedsCollection() const;

  /// Remove unmarked nodes and clear the marks of the nodes that remain.
  ///
  /// The collection walks the node memory and rebuilds the buckets from the
  /// marked nodes, so every node obtained from the memory manager must be in
  /// the table or returned to the manager.
  /// @param force Sweep even if the collection limit is not reached.
  /// @returns The number of removed nodes.
  /// @tparam Node The node type allocated by the table's memory manager.
  template <class Node> std::size_t garbageCollect(bool force = false);

  /// Discard all nodes and reset their storage and IDs. Keep bucket capacities.
  void clear();

private:
  friend class Package;
  void clearBuckets();
  UniqueTable(MemoryManager& manager, const UniqueTableConfig& config);
  [[nodiscard]] static llvm::Error checkCapacity(size_t initial,
                                                 size_t maximum);

  using Bucket = FilteredBucket<NodeBase>;

  struct Level {
    std::vector<Bucket> buckets;
    std::size_t numEntries = 0U;
    std::size_t lookups = 0U;

    [[nodiscard]] Bucket& bucket(const std::size_t full) noexcept {
      return buckets[full & (buckets.size() - 1U)];
    }

    void link(NodeBase& p, const std::size_t full) noexcept {
      p.setNext(bucket(full).push(&p, Bucket::filterBit(full)));
    }
  };

  UniqueTableConfig cfg;

  /// The current garbage collection limit
  std::size_t gcLimit;

  /// A pointer to the memory manager for the nodes stored in the table.
  MemoryManager* memoryManager;

  std::vector<Level> levels;

  /// Total entries across all levels, used by per-operation collection checks.
  std::size_t entryCount_ = 0U;

  /// IDs belong to memory slots and persist across GC and slot reuse.
  uint32_t nextId_ = 0U;

  template <class Node> static void grow(Level& level) {
    std::vector<Bucket> old(level.buckets.size() * 2U);
    level.buckets.swap(old);
    for (const auto& bucket : old) {
      auto* node = static_cast<Node*>(bucket.head());
      while (node != nullptr) {
        auto* next = node->next();
        level.link(*node, fullHash(*node));
        node = next;
      }
    }
  }

  // Rotate between children to preserve their order. Shift the stable node
  // ID past the two sign bits in the weight.
  // Mix once per node for both the bucket index and its fingerprint.
  template <class Node>
  [[nodiscard]] static std::size_t fullHash(const Node& p) noexcept {
    std::size_t key = 0U;
    for (const auto& succ : p.e) {
      const auto id = succ.p == nullptr ? 0U : succ.p->id;
      key =
          std::rotl(key, 29) ^ succ.w.key() ^ (static_cast<uint64_t>(id) << 2U);
    }
    return murmur64(key);
  }

  template <class Node>
  [[nodiscard]] Node* searchTable(Node& p, const Bucket& head,
                                  const std::size_t full) {
    if (!head.mayContain(Bucket::filterBit(full))) {
      return Node::getTerminal();
    }
    for (auto* node = static_cast<Node*>(head.head()); node != nullptr;
         node = node->next()) {
      if (nodesAreEqual(p, *node)) {
        if (&p != node) {
          memoryManager->returnEntry(p);
        }
        return node;
      }
    }
    return Node::getTerminal();
  }
};

} // namespace dd
