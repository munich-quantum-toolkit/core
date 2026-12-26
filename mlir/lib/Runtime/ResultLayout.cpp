/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/ResultLayout.h"

#include "Readout.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace mlir {

static bool isBinary(llvm::StringRef sample) {
  return llvm::all_of(sample,
                      [](char bit) { return bit == '0' || bit == '1'; });
}

bool ResultLayout::isIdentity() const noexcept {
  return bits.size() == rawWidth &&
         llvm::all_of(llvm::enumerate(bits), [](auto entry) {
           return entry.value() == entry.index();
         });
}

llvm::Expected<std::string>
ResultLayout::decodeBits(llvm::StringRef raw, Endianness endianness) const {
  if (raw.size() != rawWidth || !isBinary(raw)) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "raw sample has an invalid width or digit");
  }
  std::string result(bits.size(), '0');
  for (auto [index, slot] : llvm::enumerate(bits)) {
    if (slot) {
      if (*slot >= rawWidth) {
        return llvm::createStringError(
            std::errc::invalid_argument,
            "result layout selects an invalid raw bit");
      }
      const auto position =
          endianness == Endianness::LSB ? index : bits.size() - index - 1;
      result[position] = raw[rawWidth - *slot - 1];
    }
  }
  return result;
}

static llvm::Error validateSample(llvm::StringRef bits,
                                  std::optional<size_t>& width) {
  if (!width) {
    width = bits.size();
  }
  if (bits.size() != *width || !isBinary(bits)) {
    return llvm::createStringError("Invalid QDMI sample width or binary digit");
  }
  return llvm::Error::success();
}

static llvm::Expected<std::string>
decodeSample(std::string raw, std::optional<size_t>& width,
             const std::optional<ResultLayout>& layout, Endianness endianness) {
  std::erase(raw, ' ');
  if (layout) {
    if (width && *width != layout->bits.size()) {
      return llvm::createStringError(
          "Invalid QDMI sample width or binary digit");
    }
    return layout->decodeBits(raw, endianness);
  }
  if (auto error = validateSample(raw, width)) {
    return error;
  }
  if (endianness == Endianness::LSB) {
    std::ranges::reverse(raw);
  }
  return raw;
}

llvm::Expected<std::map<std::string, size_t>>
decodeCounts(std::map<std::string, size_t> counts, std::optional<size_t> width,
             size_t shots, const std::optional<ResultLayout>& layout) {
  // Keep the provider's ordered nodes when every key is already logical.
  const bool rekey = layout || llvm::any_of(counts, [](const auto& entry) {
                       return entry.first.find(' ') != std::string::npos;
                     });
  std::map<std::string, size_t> result;
  size_t total = 0;
  for (auto it = counts.begin(); it != counts.end();) {
    const auto current = it++;
    const auto count = current->second;
    if (count > shots - total) {
      return llvm::createStringError("Invalid QDMI histogram: too many shots");
    }
    total += count;
    if (!rekey) {
      if (auto error = validateSample(current->first, width)) {
        return error;
      }
      if (count == 0) {
        counts.erase(current);
      }
      continue;
    }
    auto entry = counts.extract(current);
    auto decoded =
        decodeSample(std::move(entry.key()), width, layout, Endianness::MSB);
    if (!decoded) {
      return decoded.takeError();
    }
    if (count != 0) {
      entry.key() = std::move(*decoded);
      auto inserted = result.insert(result.end(), std::move(entry));
      // NOLINTNEXTLINE(bugprone-use-after-move): Duplicates retain the node.
      if (!entry.empty()) {
        inserted->second += count;
      }
    }
  }
  if (total != shots) {
    return llvm::createStringError(
        "Invalid QDMI histogram: incorrect shot total");
  }
  return rekey ? std::move(result) : std::move(counts);
}

llvm::Expected<std::vector<std::string>>
decodeShots(std::vector<std::string> samples, std::optional<size_t> width,
            size_t shots, const std::optional<ResultLayout>& layout) {
  if (samples.size() != shots) {
    return llvm::createStringError(
        "Invalid QDMI SHOTS result: incorrect shot total");
  }
  llvm::BumpPtrAllocator keys;
  llvm::SmallMapVector<llvm::StringRef, size_t, 8> first;
  for (auto [i, bits] : llvm::enumerate(samples)) {
    if (auto* const it = first.find(bits); it != first.end()) {
      const auto& decoded = samples[it->second];
      // Without a layout only removing register spaces can change a shot.
      if (layout || bits.size() != decoded.size()) {
        bits = decoded;
      }
      continue;
    }
    // Keep the raw key when decoding replaces the first sample in place.
    first.insert({llvm::StringRef(bits).copy(keys), i});
    auto decoded =
        decodeSample(std::move(bits), width, layout, Endianness::MSB);
    if (!decoded) {
      return decoded.takeError();
    }
    bits = std::move(*decoded);
  }
  return samples;
}

} // namespace mlir

namespace mqt::runtime {

llvm::Expected<Readout>
decodePackedReadout(const llvm::iterator_range<llvm::SplittingIterator>& rows,
                    size_t rowCount, std::optional<size_t> width, size_t shots,
                    const std::optional<mlir::ResultLayout>& layout,
                    mlir::Endianness endianness, bool retainOrder) {
  if (rowCount != shots) {
    return llvm::createStringError(
        "Invalid QDMI SHOTS result: incorrect shot total");
  }
  Readout result;
  if (retainOrder) {
    result.order.reserve(shots);
  }
  llvm::DenseMap<llvm::StringRef, size_t> rawIndices;
  llvm::StringMap<size_t, llvm::BumpPtrAllocator> logicalIndices;
  bool merge = layout.has_value();
  for (const auto bits : rows) {
    auto [raw, inserted] = rawIndices.try_emplace(bits, result.outcomes.size());
    if (inserted) {
      auto decoded = mlir::decodeSample(bits.str(), width, layout, endianness);
      if (!decoded) {
        return decoded.takeError();
      }
      // Projection and register spaces can merge distinct raw outcomes.
      // Delay indexing until the first space when there is no projection.
      if (!merge && decoded->size() != bits.size()) {
        for (auto [i, outcome] : llvm::enumerate(result.outcomes)) {
          logicalIndices.try_emplace(outcome.first, i);
        }
        merge = true;
      }
      if (merge) {
        raw->second =
            logicalIndices.try_emplace(*decoded, raw->second).first->second;
      }
      if (raw->second == result.outcomes.size()) {
        result.outcomes.emplace_back(std::move(*decoded), 0);
      }
    }
    ++result.outcomes[raw->second].second;
    if (retainOrder) {
      result.order.push_back(raw->second);
    }
  }
  return result;
}

} // namespace mqt::runtime
