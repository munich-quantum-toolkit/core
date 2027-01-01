/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/Edge.hpp"

#include "dd/CachedEdge.hpp"
#include "dd/Complex.hpp"
#include "dd/ComplexNumbers.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Node.hpp"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <bit>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>

using llvm::createStringError;
using llvm::Error;
using llvm::Expected;

namespace dd {
namespace {

constexpr auto MAX_DENSE_QUBITS =
    static_cast<size_t>(std::bit_width(CVec{}.max_size()) - 1);

// Select the predicate once so unfiltered traversals skip the per-edge checks.
void traverseRoot(const auto& edge, const fp threshold, auto visit) {
  const auto amp = static_cast<std::complex<fp>>(edge.w);
  if (threshold > 0.) {
    const auto prune = [threshold](const std::complex<fp> value) {
      // Either component can rule out pruning before we compute the magnitude.
      return std::abs(value.real()) < threshold &&
             std::abs(value.imag()) < threshold && std::abs(value) < threshold;
    };
    if (!prune(amp)) {
      visit(amp, prune);
    }
  } else {
    visit(amp, [](const auto) { return false; });
  }
}

void forEachChild(const auto& node, const std::complex<fp> amp, auto prune,
                  auto visit) {
  for (const auto& [k, child] : llvm::enumerate(node.e)) {
    if (child.w.exactlyZero()) {
      continue;
    }
    const auto value = amp * static_cast<std::complex<fp>>(child.w);
    if (prune(value)) {
      continue;
    }
    visit(k, child, value);
  }
}

void traverseVectorChildren(const vNode& node, const std::complex<fp> amp,
                            const size_t i, auto f, auto prune) {
  forEachChild(node, amp, prune,
               [&](const size_t bit, const vEdge& child, const auto value) {
                 const auto index = i | (bit << node.v);
                 if (child.isTerminal()) {
                   f(index, value);
                 } else {
                   traverseVectorChildren(*child.p, value, index, f, prune);
                 }
               });
}

void traverseVectorImpl(const vEdge& edge, auto f, const fp threshold) {
  traverseRoot(edge, threshold, [&](const auto amp, auto prune) {
    if (edge.isTerminal()) {
      f(0, amp);
    } else {
      traverseVectorChildren(*edge.p, amp, 0, f, prune);
    }
  });
}

void traverseMatrixChildren(const mNode* node, const std::complex<fp> amp,
                            const size_t i, const size_t j, auto f,
                            const size_t level, auto prune) {
  // A terminal represents a scaled identity on all remaining levels.
  // At the index-width limit, split once before computing the dimension.
  if (mNode::isTerminal(node) && level < std::numeric_limits<size_t>::digits) {
    const auto dim = size_t{1} << level;
    for (size_t k = 0; k < dim; ++k) {
      f(i | k, j | k, amp);
    }
    return;
  }

  const auto nextLevel = static_cast<Qubit>(level - 1U);
  if (mNode::isTerminal(node) || node->v < nextLevel) {
    const auto stride = size_t{1} << nextLevel;
    traverseMatrixChildren(node, amp, i, j, f, nextLevel, prune);
    traverseMatrixChildren(node, amp, i | stride, j | stride, f, nextLevel,
                           prune);
    return;
  }

  forEachChild(*node, amp, prune,
               [&](const size_t k, const mEdge& child, const auto value) {
                 // A product of nonzero weights can still underflow.
                 if (value == 0.) {
                   return;
                 }
                 const auto row = i | ((k / RADIX) << nextLevel);
                 const auto col = j | ((k % RADIX) << nextLevel);
                 if (nextLevel == 0U) {
                   f(row, col, value);
                 } else {
                   traverseMatrixChildren(child.p, value, row, col, f,
                                          nextLevel, prune);
                 }
               });
}

void traverseMatrixImpl(const mEdge& edge, auto f, const size_t level,
                        const fp threshold) {
  traverseRoot(edge, threshold, [&](const auto amp, auto prune) {
    if (amp != 0.) {
      traverseMatrixChildren(edge.p, amp, 0, 0, f, level, prune);
    }
  });
}

/// Multiply the weights along one path from the root down to the terminal.
///
/// @p successor selects a child at each level. Skipped levels represent
/// identity wires for matrices and zero bits for vectors.
template <class Node, class Successor>
std::complex<fp> valueAlongPath(const Edge<Node>& edge, const size_t numQubits,
                                const Successor& successor) {
  auto current = edge;
  auto amplitude = static_cast<std::complex<fp>>(current.w);
  for (auto level = numQubits; level > 0; --level) {
    const auto q = level - 1;
    const size_t index = successor(q);
    if (current.isTerminal() || current.p->v != q) {
      if (current.isZeroTerminal() || index == 1U || index == 2U) {
        return 0.;
      }
      continue;
    }
    current = current.p->e[index];
    amplitude *= static_cast<std::complex<fp>>(current.w);
  }
  return amplitude;
}

/// Read bit @p q of an index; indices have no bits beyond their width.
size_t indexBit(const size_t index, const size_t q) {
  return q < std::numeric_limits<size_t>::digits ? (index >> q) & 1U : 0U;
}

} // namespace

//-----------------------------------------------------------------------------
//                      \n General purpose methods \n
//-----------------------------------------------------------------------------

template <class Node> Error Edge<Node>::checkWidth(const size_t width) const {
  if (width < minWidth()) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Width does not cover the DD.");
  }
  return Error::success();
}

template <class Node>
Expected<std::complex<fp>>
Edge<Node>::getValueByPath(const std::size_t numQubits,
                           const std::string& decisions) const {
  if (auto error = checkWidth(numQubits)) {
    return error;
  }
  if (decisions.size() < numQubits) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "Decision path is shorter than the number of qubits.");
  }
  const auto path = std::string_view(decisions).substr(0, numQubits);
  if (path.find_first_not_of(IsVector<Node> ? "01" : "0123") !=
      std::string_view::npos) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Decision path contains an invalid digit.");
  }
  return valueAlongPath(*this, numQubits, [&path](const size_t q) {
    return static_cast<size_t>(path[q] - '0');
  });
}

template <class Node> std::size_t Edge<Node>::size() const {
  if (isTerminal()) {
    return 1U;
  }
  llvm::SmallPtrSet<const Node*, 32> visited;
  llvm::SmallVector<const Node*> pending{p};
  while (!pending.empty()) {
    const auto* node = pending.pop_back_val();
    if (!visited.insert(node).second) {
      continue;
    }
    for (const auto& edge : node->e) {
      if (!edge.isTerminal()) {
        pending.push_back(edge.p);
      }
    }
  }
  return visited.size() + 1; // Include the shared terminal.
}

template <class Node> void Edge<Node>::mark() const noexcept {
  w.mark();
  if (isTerminal() || p->isMarked()) {
    return;
  }
  p->mark();
  for (const Edge<Node>& e : p->e) {
    e.mark();
  }
}

//-----------------------------------------------------------------------------
//                      \n Methods for vector DDs \n
//-----------------------------------------------------------------------------

Expected<std::complex<fp>> getValueByIndex(const vEdge& edge, const size_t i) {
  const auto numQubits = edge.minWidth();
  if (numQubits < std::numeric_limits<size_t>::digits &&
      (i >> numQubits) != 0U) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "Vector index is out of range.");
  }
  return valueAlongPath(edge, numQubits,
                        [i](const size_t q) { return indexBit(i, q); });
}

Expected<CVec> getVector(const vEdge& edge, const fp threshold) {
  if (edge.isTerminal()) {
    return CVec{static_cast<std::complex<fp>>(edge.w)};
  }
  if (edge.minWidth() > MAX_DENSE_QUBITS) {
    return createStringError(
        std::make_error_code(std::errc::not_enough_memory),
        "dense statevector dimensions exceed addressable memory");
  }

  CVec vec(size_t{1} << edge.minWidth());
  traverseVectorImpl(
      edge,
      [&vec](const size_t i, const std::complex<fp>& c) { vec.at(i) = c; },
      threshold);
  return vec;
}

Error traverseVector(const vEdge& edge, AmplitudeFunc f, const fp threshold) {
  if (!edge.isTerminal() && edge.p->v >= std::numeric_limits<size_t>::digits) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "Vector basis indices do not fit in size_t.");
  }
  traverseVectorImpl(edge, f, threshold);
  return Error::success();
}

//-----------------------------------------------------------------------------
//                      \n Methods for matrix DDs \n
//-----------------------------------------------------------------------------
bool isIdentity(const mCachedEdge& edge, bool upToGlobalPhase) {
  if (!edge.isTerminal() || edge.w.exactlyZero()) {
    return false;
  }
  return upToGlobalPhase ? ComplexNumbers::approximatelyEquals(edge.w.mag(), 1.)
                         : edge.w.exactlyOne();
}

bool isIdentity(const mEdge& edge, bool upToGlobalPhase) {
  return isIdentity(mCachedEdge{edge.p, edge.w}, upToGlobalPhase);
}

Expected<std::complex<fp>> getValueByIndex(const mEdge& edge,
                                           const size_t numQubits,
                                           const size_t i, const size_t j) {
  if (auto error = edge.checkWidth(numQubits)) {
    return error;
  }
  if (numQubits < std::numeric_limits<size_t>::digits &&
      ((i >> numQubits) != 0U || (j >> numQubits) != 0U)) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "Matrix index is out of range.");
  }
  // The row and column must agree on every leading identity level.
  const auto width = edge.minWidth();
  if (width < std::numeric_limits<size_t>::digits &&
      (i >> width) != (j >> width)) {
    return 0.;
  }
  return valueAlongPath(edge, width, [i, j](const size_t q) {
    return (2 * indexBit(i, q)) + indexBit(j, q);
  });
}

Expected<CVec> getMatrixEntries(const mEdge& edge, const size_t numQubits,
                                const fp threshold) {
  if (auto error = edge.checkWidth(numQubits)) {
    return error;
  }
  if (numQubits > MAX_DENSE_QUBITS / 2) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "dense unitary dimensions exceed addressable memory");
  }
  if (numQubits == 0U) {
    return CVec{static_cast<std::complex<fp>>(edge.w)};
  }
  const size_t dim = size_t{1} << numQubits;
  CVec mat(dim * dim);
  traverseMatrixImpl(
      edge,
      [&mat, dim](size_t i, size_t j, const std::complex<fp>& c) {
        mat[(i * dim) + j] = c;
      },
      numQubits, threshold);
  return mat;
}

Error traverseMatrix(const mEdge& edge, const size_t numQubits,
                     MatrixEntryFunc f, const fp threshold) {
  if (numQubits > std::numeric_limits<size_t>::digits) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "Matrix basis indices do not fit in size_t.");
  }
  if (auto error = edge.checkWidth(numQubits)) {
    return error;
  }
  traverseMatrixImpl(edge, f, numQubits, threshold);
  return Error::success();
}

//-----------------------------------------------------------------------------
//                      \n Explicit instantiations \n
//-----------------------------------------------------------------------------

template struct Edge<vNode>;
template struct Edge<mNode>;

} // namespace dd

//-----------------------------------------------------------------------------
//                         \n Hash related code \n
//-----------------------------------------------------------------------------

template <class Node>
std::size_t
std::hash<dd::Edge<Node>>::operator()(const dd::Edge<Node>& e) const noexcept {
  const auto h1 = dd::murmur64(e.p == nullptr ? 0U : e.p->id);
  const auto h2 = std::hash<dd::Complex>{}(e.w);
  return dd::combineHash(h1, h2);
}

// NOLINTNEXTLINE(bugprone-std-namespace-modification)
template struct std::hash<dd::Edge<dd::vNode>>;
// NOLINTNEXTLINE(bugprone-std-namespace-modification)
template struct std::hash<dd::Edge<dd::mNode>>;
