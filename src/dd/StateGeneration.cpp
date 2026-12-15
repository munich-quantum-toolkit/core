/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/StateGeneration.hpp"

#include "dd/CachedEdge.hpp"
#include "dd/ComplexNumbers.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"

#include "llvm/Support/Error.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <system_error>
#include <vector>

using llvm::createStringError;
using llvm::Error;
using llvm::Expected;

namespace dd {
namespace {
/// Validate that @p n qubits starting at @p start fit in the package.
///
/// @returns An error if the qubit interval exceeds the capacity.
Error suitablePackage(const size_t n, const Package& dd,
                      const size_t start = 0) {
  const std::size_t nqubits = dd.qubits();
  if (start > nqubits || n > nqubits - start) {
    return createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "Requested state with " + std::to_string(n) + " qubits starting at " +
            std::to_string(start) +
            ", but current package configuration only supports up to " +
            std::to_string(nqubits) +
            " qubits. Please allocate a larger package instance.");
  }
  return Error::success();
}

template <class BasisEntry>
Expected<VectorDD> buildBasisState(const size_t n, const size_t available,
                                   const BasisEntry& entry, Package& dd,
                                   const size_t start) {
  if (auto error = suitablePackage(n, dd, start)) {
    return error;
  }
  if (available < n) {
    return createStringError(std::make_error_code(std::errc::invalid_argument),
                             "Insufficient qubit states provided. Requested " +
                                 std::to_string(n) + ", but received " +
                                 std::to_string(available));
  }

  if (n == 0) {
    return vEdge::one();
  }

  // Every nonzero vector path must visit consecutive levels down to qubit 0.
  vCachedEdge f = vCachedEdge::one();
  for (std::size_t p = 0; p < start + n; ++p) {
    std::array<vCachedEdge, RADIX> edges{};

    switch (p < start ? BasisStates::zero : entry(p - start)) {
    case BasisStates::zero:
      edges = {f, vCachedEdge::zero()};
      break;
    case BasisStates::one:
      edges = {vCachedEdge::zero(), f};
      break;
    case BasisStates::plus:
      edges = {{{f.p, dd::SQRT2_2}, {f.p, dd::SQRT2_2}}};
      break;
    case BasisStates::minus:
      edges = {{{f.p, dd::SQRT2_2}, {f.p, -dd::SQRT2_2}}};
      break;
    case BasisStates::right:
      edges = {{{f.p, dd::SQRT2_2}, {f.p, {0, dd::SQRT2_2}}}};
      break;
    case BasisStates::left:
      edges = {{{f.p, dd::SQRT2_2}, {f.p, {0, -dd::SQRT2_2}}}};
      break;
    }
    f = dd.makeDDNode(static_cast<Qubit>(p), edges);
  }
  const vEdge e{.p = f.p, .w = dd.cn.lookup(f.w)};
  dd.incRef(e);
  return e;
}

} // namespace

Expected<VectorDD> makeZeroState(const size_t n, Package& dd,
                                 const size_t start) {
  return buildBasisState(
      n, n, [](size_t) { return BasisStates::zero; }, dd, start);
}

Expected<VectorDD> makeBasisState(const size_t n,
                                  const std::vector<bool>& state, Package& dd,
                                  const size_t start) {
  return buildBasisState(
      n, state.size(),
      [&state](const size_t i) {
        return state[i] ? BasisStates::one : BasisStates::zero;
      },
      dd, start);
}

Expected<VectorDD> makeBasisState(const size_t n,
                                  const std::vector<BasisStates>& state,
                                  Package& dd, const size_t start) {
  return buildBasisState(
      n, state.size(), [&state](const size_t i) { return state[i]; }, dd,
      start);
}

Expected<VectorDD> makeGHZState(const std::size_t n, Package& dd) {
  if (auto error = suitablePackage(n, dd)) {
    return error;
  }

  if (n == 0U) {
    return vEdge::one();
  }

  auto left = vCachedEdge::one();
  auto right = vCachedEdge::one();
  for (size_t p = 0; p < n - 1; ++p) {
    const auto level = static_cast<Qubit>(p);
    left = dd.makeDDNode(level, std::array{left, vCachedEdge::zero()});
    right = dd.makeDDNode(level, std::array{vCachedEdge::zero(), right});
  }
  left.w = right.w = SQRT2_2;
  const auto e = dd.cn.lookup(
      dd.makeDDNode(static_cast<Qubit>(n - 1), std::array{left, right}));
  dd.incRef(e);
  return e;
}

Expected<VectorDD> makeWState(const std::size_t n, Package& dd) {
  if (auto error = suitablePackage(n, dd)) {
    return error;
  }

  if (n == 0U) {
    return vEdge::one();
  }

  const auto amplitude = 1. / std::sqrt(static_cast<fp>(n));
  if (ComplexNumbers::approximatelyZero(amplitude)) {
    return createStringError(std::errc::invalid_argument,
                             "W state amplitude is within the DD tolerance.");
  }

  auto left = vCachedEdge::zero();
  auto right = vCachedEdge::terminal(ComplexValue{amplitude});
  for (size_t p = 0; p < n; ++p) {
    const auto level = static_cast<Qubit>(p);
    left = dd.makeDDNode(level, std::array{left, right});
    if (p != n - 1U) {
      right = dd.makeDDNode(level, std::array{right, vCachedEdge::zero()});
    }
  }
  const auto state = dd.cn.lookup(left);
  dd.incRef(state);
  return state;
}

Expected<VectorDD> makeStateFromVector(const CVec& vec, Package& dd) {
  return makeStateFromVector(
      vec.size(), [&vec](const size_t index) { return vec[index]; }, dd);
}
} // namespace dd
