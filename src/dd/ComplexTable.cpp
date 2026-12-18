/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/ComplexTable.hpp"

#include "dd/Complex.hpp"
#include "dd/ComplexNumbers.hpp"
#include "dd/DDDefinitions.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace dd {

ComplexTable::ComplexTable(const size_t initialGCLim)
    : initialGCLimit(initialGCLim) {}

fp ComplexTable::cell(const fp val) const noexcept {
  assert(val >= 0.);
  // If the quotient overflows, adjacent values are already farther apart
  // than the cell width, so the value is its own lower endpoint.
  return std::min(val, std::floor(val * inverseWidth) * cellWidth);
}

template <bool RootWeight>
Complex ComplexTable::lookupImpl(const fp re, const fp im, const fp eps) {
  assert(!std::isnan(re) && !std::isnan(im));
  // Static entries have one base-three digit per part. Matrix roots retain
  // nonzero magnitudes below tolerance.
  static constexpr unsigned DYNAMIC = 3U;
  const auto zeroThreshold = RootWeight ? 0. : eps;
  const auto snap = [eps, zeroThreshold](fp& part) {
    if (part <= zeroThreshold) {
      part = 0.;
      return 0U;
    }
    if (std::abs(part - 1.) <= eps) {
      part = 1.;
      return 2U;
    }
    if (std::abs(part - SQRT2_2) <= eps) {
      part = SQRT2_2;
      return 1U;
    }
    return DYNAMIC;
  };

  auto absRe = std::abs(re);
  auto absIm = std::abs(im);
  const auto classRe = snap(absRe);
  const auto classIm = snap(absIm);
  const auto tags = (re < -zeroThreshold ? Complex::NEG_RE : 0U) |
                    (im < -zeroThreshold ? Complex::NEG_IM : 0U);
  if (classRe != DYNAMIC && classIm != DYNAMIC) {
    return Complex::tagged(&constants::staticEntries[(3U * classRe) + classIm],
                           tags);
  }
  if constexpr (RootWeight) {
    if (!roots) {
      roots.emplace(true);
      stats.numBuckets += roots->buckets.size();
    }
    const auto key = cellHash(absRe, absIm);
    for (auto* entry = roots->first(key); entry != nullptr;
         entry = entry->next()) {
      if (entry->re == absRe && entry->im == absIm) {
        return Complex::tagged(entry, tags);
      }
    }
    return Complex::tagged(insert(*roots, absRe, absIm, key), tags);
  }
  return Complex::tagged(
      findOrInsert(absRe, absIm, classRe != DYNAMIC, classIm != DYNAMIC), tags);
}

Complex ComplexTable::lookup(const fp re, const fp im) {
  return lookupImpl<false>(re, im, ComplexNumbers::tolerance());
}

Complex ComplexTable::lookupRoot(const fp re, const fp im,
                                 const bool roundConstants) {
  return lookupImpl<true>(re, im,
                          roundConstants ? ComplexNumbers::tolerance() : 0.);
}

ComplexEntry* ComplexTable::findOrInsert(const fp re, const fp im,
                                         const bool exactRe,
                                         const bool exactIm) {
  assert(re >= 0. && im >= 0.);
  if (indexedTolerance != ComplexNumbers::tolerance()) {
    updateTolerance();
  }
  const auto eps = ComplexNumbers::tolerance();
  auto& index = *cells;
  const auto tolRe = exactRe ? 0. : eps;
  const auto tolIm = exactIm ? 0. : eps;
  ComplexEntry* best = nullptr;
  fp distance = eps;
  // An entry within tolerance lies in a scanned cell and is in the bucket of
  // that cell, so a bucket without the cell's fingerprint can be skipped.
  const auto scan = [&](const std::uint64_t hash) {
    for (auto* entry = index.first(hash); entry != nullptr;
         entry = entry->next()) {
      const auto dRe = entry->re == re ? 0. : std::abs(entry->re - re);
      const auto dIm = entry->im == im ? 0. : std::abs(entry->im - im);
      if (dRe > tolRe || dIm > tolIm) {
        continue;
      }
      const auto difference = std::max(dRe, dIm);
      if (best == nullptr || difference < distance ||
          (difference == distance &&
           std::pair{entry->re, entry->im} < std::pair{best->re, best->im})) {
        best = entry;
        distance = difference;
        if (difference == 0.) {
          return;
        }
      }
    }
  };
  const auto reCell = cell(re);
  const auto imCell = cell(im);
  const auto hash = cellHash(reCell, imCell);
  scan(hash);
  if (distance != 0.) {
    // The tolerance interval can reach only one neighboring cell per axis.
    const auto adjacent = [&](const fp value, const fp lower) {
      if (value - eps < lower) {
        return lower - cellWidth;
      }
      const auto upper = lower + cellWidth;
      return value + eps >= upper ? upper : lower;
    };
    const auto reOther = exactRe ? reCell : adjacent(re, reCell);
    const auto imOther = exactIm ? imCell : adjacent(im, imCell);
    if (reOther != reCell) {
      scan(cellHash(reOther, imCell));
    }
    if (imOther != imCell) {
      scan(cellHash(reCell, imOther));
      if (reOther != reCell) {
        scan(cellHash(reOther, imOther));
      }
    }
  }
  if (best != nullptr) {
    return best;
  }
  return insert(index, re, im, hash);
}

void ComplexTable::rehash(Index& index, const size_t size) {
  std::vector<Bucket> next(size);
  stats.numBuckets += size - index.buckets.size();
  index.buckets.swap(next);
  for (const auto& head : next) {
    for (auto* p = head.head(); p != nullptr;) {
      auto* saved = p->next();
      const auto key = entryHash(*p, index.exact);
      // Keep the mark, which growth must preserve.
      p->setNext(index.bucket(key).push(p, Bucket::filterBit(key)));
      p = saved;
    }
  }
}

void ComplexTable::updateTolerance() {
  assert(std::isnormal(ComplexNumbers::tolerance()) &&
         ComplexNumbers::tolerance() > 0.);
  // Use 32 to 64 tolerances per cell to limit neighbor probes. Cap the
  // width at the largest finite power of two for extreme tolerances.
  const auto exponent = std::ilogb(ComplexNumbers::tolerance()) + 6;
  const auto width = std::ldexp(
      1., std::min(exponent, std::numeric_limits<fp>::max_exponent - 1));
  inverseWidth = 1. / width;
  if (std::exchange(cellWidth, width) != width && cells &&
      cells->memory.getStats().numUsed != 0U) {
    rehash(*cells, cells->buckets.size());
  } else if (!cells) {
    cells.emplace(false);
    stats.numBuckets += NBUCKET;
  }
  indexedTolerance = ComplexNumbers::tolerance();
}

bool ComplexTable::possiblyNeedsCollection() const noexcept {
  return stats.numEntries >= gcLimit;
}

std::size_t ComplexTable::garbageCollect(const bool force) noexcept {
  if ((!force && !possiblyNeedsCollection()) || stats.numEntries == 0) {
    return 0;
  }

  const auto before = stats.numEntries;
  // Rebuild both indexes in storage order instead of unlinking dead entries.
  const auto sweep = [this](Index& index) {
    if (index.memory.getStats().numUsed == 0U) {
      return std::size_t{0};
    }
    std::ranges::fill(index.buckets, Bucket{});
    index.memory.sweep<ComplexEntry>([&](ComplexEntry& entry) {
      if (!ComplexEntry::isMarked(&entry)) {
        return false;
      }
      index.link(entry, entryHash(entry, index.exact));
      return true;
    });
    return index.memory.getStats().numUsed;
  };
  stats.numEntries =
      (cells ? sweep(*cells) : 0U) + (roots ? sweep(*roots) : 0U);

  // Leave room for a quarter of the surviving weights to amortize the
  // next sweep. Small diagrams get at least the initial allowance.
  gcLimit = stats.numEntries + std::max(initialGCLimit, stats.numEntries / 4U);
  return before - stats.numEntries;
}

void ComplexTable::clear() noexcept {
  const auto reset = [](auto& index) {
    if (index) {
      index->memory.reset();
      std::ranges::fill(index->buckets, Bucket{});
    }
  };
  reset(cells);
  reset(roots);
  gcLimit = initialGCLimit;
  stats.numEntries = 0U;
}

} // namespace dd
