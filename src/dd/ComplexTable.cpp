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
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace dd {

ComplexTable::ComplexTable(const size_t initialGCLim)
    : initialGCLimit(initialGCLim) {
  stats.numBuckets = NBUCKET + exactRoots.bucket_count();
}

fp ComplexTable::cell(const fp val) const noexcept {
  assert(val >= 0.);
  static_assert(std::numeric_limits<fp>::is_iec559 &&
                std::numeric_limits<fp>::digits == 53 &&
                std::numeric_limits<fp>::max_exponent == 1024);
  // Mask mantissa bits instead of converting val / cellWidth to an integer:
  // that quotient can overflow for large finite values or tiny tolerances.
  const auto bits = std::bit_cast<std::uint64_t>(val);
  const auto exponent = static_cast<int>((bits >> 52U) & 2047U);
  const auto shift = cellExponent + 1075 - std::max(1, exponent);
  if (shift > 52) {
    return 0;
  }
  if (shift > 0) {
    return std::bit_cast<fp>(
        bits & (~std::uint64_t{0} << static_cast<unsigned>(shift)));
  }
  return val;
}

template <bool RootWeight>
Complex ComplexTable::lookupImpl(const fp re, const fp im) {
  assert(!std::isnan(re) && !std::isnan(im));
  const auto eps = ComplexNumbers::tolerance();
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
    const auto [it, inserted] = exactRoots.insert(Root{{absRe, absIm}});
    if (inserted) {
      ++stats.numEntries;
      stats.numBuckets = table.size() + exactRoots.bucket_count();
    }
    return Complex::tagged(&it->entry, tags);
  }
  return Complex::tagged(
      findOrInsert(absRe, absIm, classRe != DYNAMIC, classIm != DYNAMIC), tags);
}

Complex ComplexTable::lookup(const fp re, const fp im) {
  return lookupImpl<false>(re, im);
}

Complex ComplexTable::lookupRoot(const fp re, const fp im) {
  return lookupImpl<true>(re, im);
}

ComplexEntry* ComplexTable::findOrInsert(const fp re, const fp im,
                                         const bool exactRe,
                                         const bool exactIm) {
  assert(re >= 0. && im >= 0.);
  if (indexedTolerance != ComplexNumbers::tolerance()) {
    updateTolerance();
  }
  const auto eps = ComplexNumbers::tolerance();
  const auto tolRe = exactRe ? 0. : eps;
  const auto tolIm = exactIm ? 0. : eps;
  ComplexEntry* best = nullptr;
  fp distance = eps;
  // An entry within tolerance lies in a scanned cell and is in the bucket of
  // that cell, so a bucket without the cell's fingerprint can be skipped.
  const auto scan = [&](const std::uint64_t hash) {
    const auto& head = bucket(hash);
    if (!head.mayContain(Bucket::filterBit(hash))) {
      return;
    }
    for (auto* entry = head.head(); entry != nullptr; entry = entry->next()) {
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
  // Real and imaginary numbers are common; zero is always in cell zero.
  const auto reCell = re == 0. ? 0. : cell(re);
  const auto imCell = im == 0. ? 0. : cell(im);
  const auto hash = ComplexEntry::hashOf(reCell, imCell);
  scan(hash);
  if (distance != 0.) {
    // A cell spans at least eight tolerances, so the tolerance square reaches
    // at most one adjacent cell per axis. Cell bounds are multiples of the
    // cell width, so their bits identify their cells.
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
      scan(ComplexEntry::hashOf(reOther, imCell));
    }
    if (imOther != imCell) {
      scan(ComplexEntry::hashOf(reCell, imOther));
      if (reOther != reCell) {
        scan(ComplexEntry::hashOf(reOther, imOther));
      }
    }
  }
  if (best != nullptr) {
    return best;
  }
  if (stats.numEntries - exactRoots.size() >= Bucket::MAX_LOAD * table.size() &&
      table.size() < MAX_BUCKETS) {
    rehash(2 * table.size());
  }
  auto* entry = memoryManager.get<ComplexEntry>();
  *entry = ComplexEntry{re, im};
  ++stats.numEntries;
  link(*entry, hash);
  return entry;
}

void ComplexTable::rehash(const std::size_t size) {
  Table next(size);
  table.swap(next);
  for (const auto& head : next) {
    for (auto* p = head.head(); p != nullptr;) {
      auto* saved = p->next();
      const auto hash = cellHash(*p);
      // Keep the mark, which growth must preserve.
      p->setNext(bucket(hash).push(p, Bucket::filterBit(hash)));
      p = saved;
    }
  }
  stats.numBuckets = table.size() + exactRoots.bucket_count();
}

void ComplexTable::updateTolerance() {
  assert(std::isnormal(ComplexNumbers::tolerance()) &&
         ComplexNumbers::tolerance() > 0.);
  // Eight to sixteen tolerances per cell keeps clustered chains short.
  const auto exponent = std::ilogb(ComplexNumbers::tolerance()) + 4;
  cellWidth = std::ldexp(1., exponent);
  if (std::exchange(cellExponent, exponent) != exponent &&
      memoryManager.getStats().numUsed != 0U) {
    rehash(table.size());
  }
  indexedTolerance = ComplexNumbers::tolerance();
}

bool ComplexTable::possiblyNeedsCollection() const noexcept {
  return stats.numEntries >= gcLimit;
}

std::size_t ComplexTable::garbageCollect(const bool force) noexcept {
  // nothing to be done if garbage collection is not forced, and the limit has
  // not been reached, or the current count is minimal.
  if ((!force && !possiblyNeedsCollection()) || stats.numEntries == 0) {
    return 0;
  }

  const auto reachedLimit = possiblyNeedsCollection();
  const auto before = stats.numEntries;
  std::erase_if(exactRoots, [](const Root& root) {
    if (!ComplexEntry::isMarked(&root.entry)) {
      return true;
    }
    ComplexEntry::unmark(&root.entry);
    return false;
  });
  // Survivors are few after most collections, so rebuilding the buckets from a
  // linear walk over memory beats unlinking dead entries chain by chain.
  std::ranges::fill(table, Bucket{});
  memoryManager.sweep<ComplexEntry>([&](ComplexEntry& entry) {
    if (!ComplexEntry::isMarked(&entry)) {
      return false;
    }
    link(entry, cellHash(entry));
    return true;
  });
  stats.numEntries = memoryManager.getStats().numUsed + exactRoots.size();

  // Adapt the threshold to live entries so a mostly full table does not
  // trigger a complete scan on every subsequent collection request.
  if (stats.numEntries > gcLimit / 10 * 9) {
    gcLimit = stats.numEntries + initialGCLimit;
  } else if (reachedLimit && stats.numEntries < gcLimit / 128) {
    // Only a sweep that this limit triggered says that the limit is too high.
    gcLimit /= 2;
  }
  return before - stats.numEntries;
}

void ComplexTable::clear() noexcept {
  memoryManager.reset();
  exactRoots.clear();
  std::ranges::fill(table, Bucket{});
  gcLimit = initialGCLimit;
  stats.numEntries = 0U;
}

} // namespace dd
