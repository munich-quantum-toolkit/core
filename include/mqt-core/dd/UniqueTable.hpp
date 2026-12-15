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
#include <cstddef>
#include <cstdint>
#include <functional>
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

    /// Initial buckets per level (must be a power of two).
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
    const auto v = p->v;
    ++stats[v].lookups;

    // search bucket in table corresponding to hashed value for the given node
    // and return it if found.
    if (auto* hashedNode = searchTable(*p, full);
        !Node::isTerminal(hashedNode)) {
      return hashedNode;
    }

    // Grow only this populated level; node addresses and roots stay valid.
    if (stats[v].numEntries >= Bucket::MAX_LOAD * tables[v].size() &&
        tables[v].size() < cfg.maxBuckets) {
      grow<Node>(v);
    }

    // if node not found → add it to front of unique table bucket
    if (p->id == 0U) {
      if (nextId_ == std::numeric_limits<uint32_t>::max()) {
        llvm::report_fatal_error("Unique table node IDs exhausted.");
      }
      p->id = ++nextId_;
    }
    link(*p, full);
    ++stats[v].numEntries;
    ++entryCount_;

    return p;
  }

  /// Get a reference to the tables.
  ///
  /// Bucket storage may change after insertion or resize; node addresses stay
  /// valid.
  [[nodiscard]] const auto& getTables() const { return tables; }

  /// Get a reference to the statistics
  [[nodiscard]] const auto& getStats() const noexcept { return stats; }

  /// Get a reference to the statistics for a level.
  ///
  /// @param idx The level index.
  /// Returns an error if idx does not name an allocated level.
  [[nodiscard]] llvm::Expected<const TableStatistics&>
  getStats(std::size_t idx) const;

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

  /// Restart ID assignment after the associated memory manager has reset.
  void resetIds() noexcept { nextId_ = 0U; }

private:
  friend class Package;
  void clearBuckets();
  UniqueTable(MemoryManager& manager, const UniqueTableConfig& config);
  [[nodiscard]] static llvm::Error checkCapacity(size_t initial,
                                                 size_t maximum);

  /// Typedef for a bucket in the table
  using Bucket = FilteredBucket<NodeBase>;
  /// Typedef for the table
  using Table = std::vector<Bucket>;

  UniqueTableConfig cfg;

  /// The current garbage collection limit
  std::size_t gcLimit;

  /// A pointer to the memory manager for the nodes stored in the table.
  MemoryManager* memoryManager;

  /// The actual tables (one for each variable)
  ///
  /// Each hash table is an array of buckets. Each bucket is a linked
  /// list of entries. The linked list is implemented by using the next pointer
  /// of the entries.
  std::vector<Table> tables;

  /// A collection of statistics
  std::vector<TableStatistics> stats;

  /// Total entries across all levels, used by per-operation collection checks.
  std::size_t entryCount_ = 0U;

  /// IDs belong to memory slots and persist across GC and slot reuse.
  uint32_t nextId_ = 0U;

  template <class Node> void grow(const size_t v) {
    Table old(tables[v].size() * 2U);
    tables[v].swap(old);
    for (const auto& bucket : old) {
      auto* node = static_cast<Node*>(bucket.head());
      while (node != nullptr) {
        auto* next = node->next();
        link(*node, fullHash(*node));
        node = next;
      }
    }
    stats[v].numBuckets = tables[v].size();
  }

  /// Combine the hashes of the child edges of a node.
  template <class Node>
  [[nodiscard]] static std::size_t fullHash(const Node& p) noexcept {
    std::size_t key = 0U;
    for (const auto& succ : p.e) {
      hashCombine(key, std::hash<Edge<Node>>{}(succ));
    }
    return key;
  }

  /// Return the filter bit of a combined hash.
  ///
  /// The multiplication moves the low bits, which differ most between nodes,
  /// into the top bits that select the filter bit.
  [[nodiscard]] static std::uint64_t
  filterBit(const std::size_t full) noexcept {
    return Bucket::filterBit(full * 0x9e3779b97f4a7c15ULL);
  }

  /// Link a node in front of the bucket of its combined hash @p full.
  void link(NodeBase& p, const std::size_t full) noexcept {
    auto& bucket = tables[p.v][full & (tables[p.v].size() - 1)];
    p.setNext(bucket.push(&p, filterBit(full)));
  }

  /// Search for a node in the bucket of its combined hash.
  ///
  /// @param p The node to search for.
  /// @param full The combined hash of the node.
  /// @returns A pointer to the node if found or Node::getTerminal() otherwise.
  template <class Node>
  [[nodiscard]] Node* searchTable(Node& p, const std::size_t full) {
    static_assert(std::is_base_of_v<NodeBase, Node>,
                  "Node must be derived from NodeBase");
    const auto& head = tables[p.v][full & (tables[p.v].size() - 1)];
    if (!head.mayContain(filterBit(full))) {
      return Node::getTerminal();
    }
    Node* bucket = static_cast<Node*>(head.head());
    while (bucket != nullptr) {
      if (nodesAreEqual(p, *bucket)) {
        // Match found
        if (&p != bucket) {
          // put node pointed to by p on available chain
          memoryManager->returnEntry(p);
        }
        return bucket;
      }
      bucket = bucket->next();
    }

    // Node not found in bucket
    return Node::getTerminal();
  }
};

} // namespace dd
