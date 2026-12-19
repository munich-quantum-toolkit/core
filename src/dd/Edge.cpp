/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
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

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

using llvm::createStringError;
using llvm::Error;
using llvm::Expected;

namespace dd {
namespace {

void traverseVectorImpl(const vEdge& edge, const std::complex<fp>& amp,
                        const size_t i, AmplitudeFunc f, const fp threshold) {
  const auto c = amp * static_cast<std::complex<fp>>(edge.w);

  if (threshold > 0. && std::abs(c) < threshold) {
    return;
  }

  if (edge.isTerminal()) {
    f(i, c);
    return;
  }

  // recursive case
  if (const auto& e = edge.p->e[0]; !e.w.exactlyZero()) {
    traverseVectorImpl(e, c, i, f, threshold);
  }
  if (const auto& e = edge.p->e[1]; !e.w.exactlyZero()) {
    traverseVectorImpl(e, c, i | (size_t{1} << edge.p->v), f, threshold);
  }
}

void traverseMatrixImpl(const mEdge& edge, const std::complex<fp>& amp,
                        const size_t i, const size_t j, MatrixEntryFunc f,
                        const size_t level, const fp threshold) {
  const auto c = amp * static_cast<std::complex<fp>>(edge.w);

  if (c == 0. || (threshold > 0. && std::abs(c) < threshold)) {
    return;
  }

  // A terminal represents a scaled identity on all remaining levels.
  // At the index-width limit, split once before computing the dimension.
  if (edge.isTerminal() && level < std::numeric_limits<size_t>::digits) {
    const auto dim = size_t{1} << level;
    for (size_t k = 0; k < dim; ++k) {
      f(i | k, j | k, c);
    }
    return;
  }

  const auto nextLevel = static_cast<Qubit>(level - 1U);
  const size_t x = i | (1ULL << nextLevel);
  const size_t y = j | (1ULL << nextLevel);
  if (edge.isTerminal() || edge.p->v < nextLevel) {
    traverseMatrixImpl(edge, amp, i, j, f, nextLevel, threshold);
    traverseMatrixImpl(edge, amp, x, y, f, nextLevel, threshold);
    return;
  }

  const auto coords = {std::pair{i, j}, {i, y}, {x, j}, {x, y}};
  size_t k = 0U;
  for (const auto& [a, b] : coords) {
    if (auto const& e = edge.p->e[k++]; !e.w.exactlyZero()) {
      traverseMatrixImpl(e, c, a, b, f, nextLevel, threshold);
    }
  }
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
  if (edge.p->v >= std::numeric_limits<size_t>::digits - 1U) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "Vector dimension does not fit in size_t.");
  }

  const size_t dim = size_t{1} << (edge.p->v + 1U);
  auto vec = CVec(dim, 0.);
  traverseVectorImpl(
      edge, 1., 0,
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
  traverseVectorImpl(edge, 1., 0, f, threshold);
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

Expected<CMat> getMatrix(const mEdge& edge, const size_t numQubits,
                         const fp threshold) {
  if (auto error = edge.checkWidth(numQubits)) {
    return error;
  }
  if (numQubits >= std::numeric_limits<size_t>::digits) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "Matrix dimension does not fit in size_t.");
  }
  if (numQubits == 0U) {
    return CMat{1, {static_cast<std::complex<fp>>(edge.w)}};
  }

  const size_t dim = size_t{1} << numQubits;
  auto mat = CMat(dim, CVec(dim, 0.));
  if (auto error = traverseMatrix(
          edge, 1, 0ULL, 0ULL,
          [&mat](const size_t i, const size_t j, const std::complex<fp>& c) {
            mat.at(i).at(j) = c;
          },
          numQubits, threshold)) {
    return error;
  }
  return mat;
}

Error traverseMatrix(const mEdge& edge, const std::complex<fp>& amp,
                     const size_t i, const size_t j, MatrixEntryFunc f,
                     const size_t level, const fp threshold) {
  if (level > std::numeric_limits<size_t>::digits) {
    return createStringError(
        std::make_error_code(std::errc::result_out_of_range),
        "Matrix basis indices do not fit in size_t.");
  }
  if (auto error = edge.checkWidth(level)) {
    return error;
  }
  traverseMatrixImpl(edge, amp, i, j, f, level, threshold);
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
