/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/CachedEdge.hpp"
#include "dd/ComplexNumbers.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Export.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

using llvm::createStringError;
using llvm::Expected;
using llvm::StringRef;

namespace dd {

namespace {
// Visit each node after its children, in edge order. An explicit stack
// keeps the call stack independent of the number of qubits.
template <class Node, class Result, class Visit>
Result postorder(const Node* root, Result terminal, Visit visit) {
  if (root == nullptr) {
    return terminal;
  }
  struct Frame {
    const Node* node;
    size_t next = 0;
  };
  llvm::SmallDenseMap<const Node*, Result> results;
  results.try_emplace(nullptr, terminal);
  llvm::SmallVector<Frame> pending;
  pending.push_back({root});
  while (!pending.empty()) {
    auto& [node, next] = pending.back();
    if (next < node->e.size()) {
      const auto* child = node->e[next++].p;
      if (!results.contains(child)) {
        pending.push_back({child});
      }
    } else {
      results.try_emplace(node, visit(*node, results));
      pending.pop_back();
    }
  }
  return results.lookup(root);
}

template <class Node>
void serializeDD(const Edge<Node>& root, llvm::raw_ostream& os) {
  const auto write = [&os](const auto& value) {
    os.write(reinterpret_cast<const char*>(&value), sizeof(value));
  };
  write(SERIALIZATION_VERSION);
  root.w.writeBinary(os);

  // Nodes are numbered in the order written, so every edge refers to an
  // earlier record and the root comes last.
  int64_t nextIndex = 0;
  postorder(root.p, int64_t{-1}, [&](const Node& node, const auto& indices) {
    const auto index = nextIndex++;
    write(index);
    write(node.v);
    for (const auto& edge : node.e) {
      write(indices.lookup(edge.p));
      edge.w.writeBinary(os);
    }
    return index;
  });
}
} // namespace

void serialize(const vEdge& basic, llvm::raw_ostream& os) {
  serializeDD(basic, os);
}

void serialize(const mEdge& basic, llvm::raw_ostream& os) {
  serializeDD(basic, os);
}

template <class Node, class Edge, size_t N>
Expected<Edge> Package::deserialize(StringRef data) {
  const auto invalid = [] {
    return createStringError(std::errc::state_not_recoverable,
                             "Invalid or truncated serialized DD.");
  };
  const auto read = [&data]<class T>(T& value) {
    if (data.size() < sizeof(T)) {
      return false;
    }
    const auto bytes = data.take_front(sizeof(T));
    std::memcpy(&value, bytes.data(), bytes.size());
    data = data.drop_front(sizeof(T));
    return true;
  };
  std::remove_const_t<decltype(SERIALIZATION_VERSION)> version{};
  ComplexValue rootWeight{};
  if (!read(version) || version != SERIALIZATION_VERSION ||
      !read(rootWeight.r) || !read(rootWeight.i) ||
      !std::isfinite(rootWeight.r) || !std::isfinite(rootWeight.i)) {
    return invalid();
  }

  // Normalization can move weight onto the incoming edge or remove an
  // identity level. Validate links against the levels in the input.
  struct Record {
    Qubit level;
    CachedEdge<Node> edge;
  };
  constexpr auto recordSize = sizeof(int64_t) + sizeof(Qubit) +
                              (N * (sizeof(int64_t) + (2 * sizeof(fp))));
  // The record index is its position, so a vector replaces an index map.
  std::vector<Record> nodes;
  nodes.reserve(data.size() / recordSize);
  auto result = CachedEdge<Node>::one();
  while (!data.empty()) {
    int64_t index{};
    Qubit level{};
    if (!read(index) || !read(level)) {
      return invalid();
    }
    if (std::cmp_not_equal(index, nodes.size()) || level >= qubits()) {
      return createStringError(std::errc::state_not_recoverable,
                               "Invalid serialized DD node index or qubit.");
    }
    std::array<CachedEdge<Node>, N> edges{};
    for (auto& edge : edges) {
      int64_t childIndex{};
      ComplexValue weight{};
      if (!read(childIndex) || !read(weight.r) || !read(weight.i)) {
        return invalid();
      }
      size_t childWidth = 0;
      auto child = CachedEdge<Node>::one();
      if (childIndex != -1) {
        if (childIndex < 0 ||
            std::cmp_greater_equal(childIndex, nodes.size()) ||
            nodes[static_cast<size_t>(childIndex)].level >= level) {
          return createStringError(std::errc::state_not_recoverable,
                                   "Serialized DD edges must refer to "
                                   "preceding nodes on lower qubits.");
        }
        const auto& record = nodes[static_cast<size_t>(childIndex)];
        childWidth = static_cast<size_t>(record.level) + 1;
        child = record.edge;
      }
      if constexpr (IsVector<Node>) {
        if (!weight.exactlyZero() && childWidth != level) {
          return createStringError(std::errc::state_not_recoverable,
                                   "Serialized vector DD edges must follow "
                                   "consecutive qubit levels.");
        }
      }
      if (!child.w.exactlyOne()) {
        weight = weight * child.w;
      }
      if (!std::isfinite(weight.r) || !std::isfinite(weight.i)) {
        return createStringError(std::errc::state_not_recoverable,
                                 "Serialized DD weights must be finite.");
      }
      edge = {child.p, weight};
    }
    // Restoring child scales can produce finite vector components whose
    // squares overflow. Normalize at a common power-of-two scale in that case.
    const auto scale = [&edges] {
      if constexpr (IsVector<Node>) {
        const auto largest = std::max({
            std::abs(edges[0].w.r),
            std::abs(edges[0].w.i),
            std::abs(edges[1].w.r),
            std::abs(edges[1].w.i),
        });
        if (largest >= std::sqrt(std::numeric_limits<fp>::max()) / 2.) {
          return std::scalbn(1., std::ilogb(largest));
        }
      }
      return 1.;
    }();
    if (scale != 1.) {
      for (auto& edge : edges) {
        edge.w = edge.w / scale;
      }
    }
    result = makeDDNode(level, edges);
    result.w *= scale;
    if (!std::isfinite(result.w.r) || !std::isfinite(result.w.i)) {
      return createStringError(std::errc::state_not_recoverable,
                               "Serialized DD node weight overflow.");
    }
    nodes.push_back({.level = level, .edge = result});
  }
  result.w = result.w * rootWeight;
  if (!std::isfinite(result.w.r) || !std::isfinite(result.w.i)) {
    return invalid();
  }
  return cn.lookup(result);
}

template <class Node, class Edge>
Expected<Edge> Package::deserializeFile(StringRef inputFilename) {
  auto input = llvm::MemoryBuffer::getFile(inputFilename);
  if (!input) {
    return createStringError(
        std::errc::io_error, "Cannot open serialized file: %s: %s",
        inputFilename.str().c_str(), input.getError().message().c_str());
  }
  return deserialize<Node>((*input)->getBuffer());
}

template Expected<vEdge> Package::deserialize<vNode>(StringRef);
template Expected<mEdge> Package::deserialize<mNode>(StringRef);
template Expected<vEdge> Package::deserializeFile<vNode>(StringRef);
template Expected<mEdge> Package::deserializeFile<mNode>(StringRef);

} // namespace dd
