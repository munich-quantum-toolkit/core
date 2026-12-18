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

#include "dd/Complex.hpp"
#include "dd/ComplexNumbers.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/MemoryManager.hpp"
#include "dd/Node.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>

namespace dd {

auto normalize(vNode* p, const std::array<CachedEdge<vNode>, RADIX>& e,
               MemoryManager& mm, ComplexNumbers& cn) -> CachedEdge<vNode> {
  assert(p != nullptr && "Node pointer passed to normalize is null.");
  const auto zero =
      std::array{e[0].w.approximatelyZero(), e[1].w.approximatelyZero()};

  if (zero[0]) {
    if (zero[1]) {
      mm.returnEntry(*p);
      return vCachedEdge::zero();
    }
    p->e = {vEdge::zero(), {.p = e[1].p, .w = Complex::one()}};
    return {p, e[1].w};
  }

  if (zero[1]) {
    p->e = {vEdge{.p = e[0].p, .w = Complex::one()}, vEdge::zero()};
    return {p, e[0].w};
  }

  // Project nearly equal or opposite coefficients before normalization can
  // amplify their difference. For unit-norm children, the local Euclidean
  // error is at most the tolerance before roundoff.
  for (const fp sign : {1., -1.}) {
    const auto other = e[1].w * sign;
    if (e[0].w.approximatelyEquals(other)) {
      const auto half = cn.lookup(SQRT2_2);
      p->e[0] = {.p = e[0].p, .w = half};
      p->e[1] = {
          .p = e[1].p,
          .w = sign > 0. ? half : ComplexNumbers::neg(half),
      };
      // Average first so the sum of two large finite weights cannot overflow.
      const auto mean = e[0].w * 0.5 + other * 0.5;
      return {p, mean * (2 * SQRT2_2)};
    }
  }

  auto weights = std::array{e[0].w, e[1].w};
  fp scale = 1.;
  auto mag2 = std::array{weights[0].mag2(), weights[1].mag2()};
  // A finite norm can still lose the smaller ratio when complex division
  // forms products at the requested tolerance. Scale only at the extremes.
  const auto sum = mag2[0] + mag2[1];
  if (!std::isnormal(sum * ComplexNumbers::tolerance())) [[unlikely]] {
    const auto largest = std::max({
        std::abs(weights[0].r),
        std::abs(weights[0].i),
        std::abs(weights[1].r),
        std::abs(weights[1].i),
    });
    scale = std::scalbn(1., std::ilogb(largest));
    for (size_t i = 0; i < RADIX; ++i) {
      weights[i] = weights[i] / scale;
      mag2[i] = weights[i].mag2();
    }
  }

  // Keep the dominant phase independent of the incoming scale.
  const auto argMax = mag2[1] - mag2[0] > ComplexNumbers::tolerance() *
                                              std::max(mag2[0], mag2[1])
                          ? 1U
                          : 0U;
  const auto argMin = 1U - argMax;
  const auto norm = std::sqrt(mag2[0] + mag2[1]);
  const auto maxWeight = cn.lookup(std::sqrt(mag2[argMax]) / norm);
  assert(!maxWeight.exactlyZero() && "Max edge weight should not be zero.");
  p->e[argMax] = {.p = e[argMax].p, .w = maxWeight};
  // Compensate for rounding of the interned dominant coefficient.
  const auto topWeight = weights[argMax] / maxWeight.real();
  const auto minW = cn.lookup(weights[argMin] / topWeight);
  if (minW.exactlyZero()) {
    assert(p->e[argMax].w.exactlyOne() &&
           "Edge weight should be one when minWeight is zero.");
    p->e[argMin] = vEdge::zero();
  } else {
    p->e[argMin] = {.p = e[argMin].p, .w = minW};
  }

  return {p, topWeight * scale};
}

vEdge normalize(vNode* p, const std::array<vEdge, RADIX>& edges,
                MemoryManager& mm, ComplexNumbers& cn) {
  return cn.lookup(normalize(p,
                             {
                                 vCachedEdge{edges[0].p, edges[0].w},
                                 vCachedEdge{edges[1].p, edges[1].w},
                             },
                             mm, cn));
}

namespace {
template <class E>
E normalizeMatrix(mNode* p, const std::array<E, NEDGE>& edges,
                  MemoryManager& mm, ComplexNumbers& cn) {
  std::array<ComplexValue, NEDGE> weights{};
  fp maxComponent = 0.;
  for (size_t i = 0; i < NEDGE; ++i) {
    const auto w = static_cast<ComplexValue>(edges[i].w);
    if constexpr (std::is_same_v<E, mCachedEdge>) {
      // Discard local roundoff before scaling. Interned roots have already
      // been canonicalized and can carry an arbitrarily small common factor.
      if (!cn.exactMatrixWeights() && w.approximatelyZero()) {
        continue;
      }
    }
    weights[i] = w;
    maxComponent = std::max({maxComponent, std::abs(w.r), std::abs(w.i)});
  }
  if (maxComponent == 0.) {
    mm.returnEntry(*p);
    return E::zero();
  }

  // Remove a common binary scale before squaring or dividing.
  if (maxComponent < 1. || maxComponent >= 2.) {
    const auto scale = std::scalbn(1., std::ilogb(maxComponent));
    for (auto& w : weights) {
      w = w / scale;
    }
  }

  size_t dominant = 0;
  fp maxMag2 = 0.;
  for (size_t i = 0; i < NEDGE; ++i) {
    const auto mag2 = weights[i].mag2();
    if (mag2 > maxMag2 &&
        (maxMag2 == 0. ||
         mag2 - maxMag2 > ComplexNumbers::tolerance() * mag2)) {
      dominant = i;
      maxMag2 = mag2;
    }
  }
  for (size_t i = 0; i < NEDGE; ++i) {
    if (weights[i].exactlyZero()) {
      p->e[i] = mEdge::zero();
      continue;
    }
    const auto w = i == dominant
                       ? Complex::one()
                       : cn.lookupMatrixWeight(weights[i] / weights[dominant]);
    p->e[i] = w.exactlyZero() ? mEdge::zero() : mEdge{edges[i].p, w};
  }
  return {p, edges[dominant].w};
}
} // namespace

mCachedEdge normalize(mNode* p, const std::array<mCachedEdge, NEDGE>& edges,
                      MemoryManager& mm, ComplexNumbers& cn) {
  return normalizeMatrix(p, edges, mm, cn);
}

mEdge normalize(mNode* p, const std::array<mEdge, NEDGE>& edges,
                MemoryManager& mm, ComplexNumbers& cn) {
  return normalizeMatrix(p, edges, mm, cn);
}

} // namespace dd

template <class Node>
auto std::hash<dd::CachedEdge<Node>>::operator()(
    const dd::CachedEdge<Node>& e) const noexcept -> std::size_t {
  const auto h1 = dd::murmur64(e.p == nullptr ? 0U : e.p->id);
  const auto hashPart = [](dd::fp scalar) -> size_t {
    return scalar == 0. ? 0U : dd::murmur64(std::bit_cast<uint64_t>(scalar));
  };
  const auto h2 = dd::combineHash(hashPart(e.w.r), hashPart(e.w.i));
  return dd::combineHash(h1, h2);
}

// NOLINTNEXTLINE(bugprone-std-namespace-modification)
template struct std::hash<dd::CachedEdge<dd::vNode>>;
// NOLINTNEXTLINE(bugprone-std-namespace-modification)
template struct std::hash<dd::CachedEdge<dd::mNode>>;
