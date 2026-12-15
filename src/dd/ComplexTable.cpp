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
#include "dd/LinkedListBase.hpp"
#include "dd/MemoryManager.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace dd {

namespace {
/// Class of a part that is not within tolerance of a static value.
constexpr unsigned NOT_STATIC = 3U;
/// The static part of each class; the class is the static entry index digit.
constexpr std::array<fp, 3> STATIC_PARTS{0., SQRT2_2, 1.};

/// Classify the magnitude of a part for ordinary lookup.
unsigned classify(const fp value, const fp eps) noexcept {
  if (value <= eps) {
    return 0U;
  }
  if (std::abs(value - 1.) <= eps) {
    return 2U;
  }
  if (std::abs(value - SQRT2_2) <= eps) {
    return 1U;
  }
  return NOT_STATIC;
}

/// Classify the magnitude of a matrix root part, which keeps tiny values.
unsigned classifyRoot(const fp value, const fp eps) noexcept {
  if (value == 0.) {
    return 0U;
  }
  if (std::abs(value - 1.) <= eps) {
    return 2U;
  }
  if (std::abs(value - SQRT2_2) <= eps) {
    return 1U;
  }
  return NOT_STATIC;
}
} // namespace

ComplexTable::ComplexTable(MemoryManager& manager,
                           const std::size_t initialGCLim)
    : memoryManager(&manager), initialGCLimit(initialGCLim) {
  stats.numBuckets = NBUCKET + exactRoots.bucket_count();
}

std::uint64_t ComplexTable::cell(const fp val) const noexcept {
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
    return bits & (~std::uint64_t{0} << static_cast<unsigned>(shift));
  }
  return bits;
}

std::uint64_t ComplexTable::cellHash(const std::uint64_t reCell,
                                     const std::uint64_t imCell) noexcept {
  return murmur64(reCell ^ (imCell * 0x9e3779b97f4a7c15ULL));
}

std::uint64_t ComplexTable::cellHash(const ComplexEntry& entry) const noexcept {
  return cellHash(entry.re == 0. ? 0U : cell(entry.re),
                  entry.im == 0. ? 0U : cell(entry.im));
}

Complex ComplexTable::lookup(const fp re, const fp im) {
  assert(!std::isnan(re) && !std::isnan(im));
  const auto eps = ComplexNumbers::tolerance();
  auto absRe = std::abs(re);
  auto absIm = std::abs(im);
  const auto classRe = classify(absRe, eps);
  const auto classIm = classify(absIm, eps);
  const auto tags =
      Complex::tagsFor(classRe != 0U && std::signbit(re),
                       classIm != 0U && std::signbit(im), classIm != 0U);
  if (classRe != NOT_STATIC && classIm != NOT_STATIC) {
    return Complex::tagged(&constants::staticEntries[(3U * classRe) + classIm],
                           tags);
  }
  if (classRe != NOT_STATIC) {
    absRe = STATIC_PARTS[classRe];
  }
  if (classIm != NOT_STATIC) {
    absIm = STATIC_PARTS[classIm];
  }
  return Complex::tagged(
      findOrInsert(absRe, absIm, classRe != NOT_STATIC, classIm != NOT_STATIC),
      tags);
}

Complex ComplexTable::lookupRoot(const fp re, const fp im) {
  assert(!std::isnan(re) && !std::isnan(im));
  const auto eps = ComplexNumbers::tolerance();
  auto absRe = std::abs(re);
  auto absIm = std::abs(im);
  const auto classRe = classifyRoot(absRe, eps);
  const auto classIm = classifyRoot(absIm, eps);
  const auto tags =
      Complex::tagsFor(classRe != 0U && std::signbit(re),
                       classIm != 0U && std::signbit(im), classIm != 0U);
  if (classRe != NOT_STATIC && classIm != NOT_STATIC) {
    return Complex::tagged(&constants::staticEntries[(3U * classRe) + classIm],
                           tags);
  }
  if (classRe != NOT_STATIC) {
    absRe = STATIC_PARTS[classRe];
  }
  if (classIm != NOT_STATIC) {
    absIm = STATIC_PARTS[classIm];
  }
  // Roots live outside the memory manager, so its sweep sees bucket entries
  // only. Map values keep their addresses across rehashing.
  auto [it, inserted] = exactRoots.try_emplace({absRe, absIm});
  if (inserted) {
    it->second.re = absRe;
    it->second.im = absIm;
    it->second.hash = ComplexEntry::hashOf(absRe, absIm);
    ++stats.numEntries;
    stats.numBuckets = table.size() + exactRoots.bucket_count();
  }
  return Complex::tagged(&it->second, tags);
}

ComplexEntry* ComplexTable::newEntry(const fp re, const fp im) {
  auto* entry = memoryManager->get<ComplexEntry>();
  entry->re = re;
  entry->im = im;
  entry->hash = ComplexEntry::hashOf(re, im);
  entry->LLBase::setNext(nullptr);
  ++stats.numEntries;
  return entry;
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
  fp distance = 0.;
  // An entry within tolerance lies in a scanned cell and is in the bucket of
  // that cell, so a bucket without the cell's fingerprint can be skipped.
  const auto scan = [&](const std::uint64_t hash) {
    const auto& head = bucket(hash);
    if (!head.mayContain(Bucket::filterBit(hash))) {
      return;
    }
    for (auto* entry = head.head(); entry != nullptr; entry = entry->next()) {
      const auto dRe = std::abs(entry->re - re);
      const auto dIm = std::abs(entry->im - im);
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
  const auto reCell = re == 0. ? 0U : cell(re);
  const auto imCell = im == 0. ? 0U : cell(im);
  const auto hash = cellHash(reCell, imCell);
  scan(hash);
  if (best == nullptr || distance != 0.) {
    // A cell spans at least eight tolerances, so the tolerance square reaches
    // at most one adjacent cell per axis. Cell bounds are multiples of the
    // cell width, so their bits identify their cells.
    const auto adjacent = [&](const fp value, const std::uint64_t center) {
      const auto lower = std::bit_cast<fp>(center);
      if (value - eps < lower) {
        return std::bit_cast<std::uint64_t>(lower - cellWidth);
      }
      if (const auto upper = lower + cellWidth; value + eps >= upper) {
        return std::bit_cast<std::uint64_t>(upper);
      }
      return center;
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
  if (stats.numEntries - exactRoots.size() >= Bucket::MAX_LOAD * table.size() &&
      table.size() < MAX_BUCKETS) {
    rehash(2 * table.size());
  }
  auto* entry = newEntry(re, im);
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
  if (exponent != cellExponent && stats.numEntries != 0U) {
    cellExponent = exponent;
    rehash(table.size());
  }
  cellExponent = exponent;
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
  std::erase_if(exactRoots, [&](auto& item) {
    auto* entry = &item.second;
    if (ComplexEntry::isMarked(entry)) {
      ComplexEntry::unmark(entry);
      return false;
    }
    --stats.numEntries;
    return true;
  });
  // Survivors are few after most collections, so rebuilding the buckets from a
  // linear walk over memory beats unlinking dead entries chain by chain.
  std::ranges::fill(table, Bucket{});
  std::size_t live = 0U;
  memoryManager->sweep<ComplexEntry>([&](ComplexEntry& entry) {
    if (!ComplexEntry::isMarked(&entry)) {
      return false;
    }
    link(entry, cellHash(entry));
    ++live;
    return true;
  });
  stats.numEntries = live + exactRoots.size();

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
  exactRoots.clear();
  std::ranges::fill(table, Bucket{});
  gcLimit = initialGCLimit;
  stats.numEntries = 0U;
}

} // namespace dd
