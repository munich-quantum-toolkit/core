/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "Bitstring.h"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstddef>
#include <cstdint>
#include <ranges>
#include <string_view>

namespace mqt::bench::detail {

using namespace mlir;

Bitstring::Bitstring(qc::QCProgramBuilder& builder, std::string_view bits,
                     bool zeroExtend)
    : builder_(builder) {
  SmallVector<bool> values;
  values.reserve(bits.size() + static_cast<size_t>(zeroExtend));
  for (const char bit : bits | std::views::reverse) {
    values.push_back(bit == '1');
  }
  if (zeroExtend) {
    values.push_back(false);
  }
  const auto type = RankedTensorType::get({static_cast<int64_t>(values.size())},
                                          builder.getI1Type());
  auto value = DenseElementsAttr::get(type, ArrayRef<bool>(values));
  bits_ = arith::ConstantOp::create(builder, value).getResult();
}

Value Bitstring::operator[](Value index) const {
  return tensor::ExtractOp::create(builder_, bits_, ValueRange{index})
      .getResult();
}

void prepareRegister(qc::QCProgramBuilder& builder, Value reg,
                     std::string_view bits) {
  // Skip long zero gaps with separate loops for each run. For dense binary
  // inputs, one loop over a constant mask keeps the program compact.
  if (bits.find('+') == std::string_view::npos) {
    const auto runs = llvm::StringRef(bits).count("01") +
                      static_cast<size_t>(bits.starts_with('1'));
    if (runs > 2 && runs >= bits.size() / 64) {
      const Bitstring mask(builder, bits);
      builder.scfFor(0, static_cast<int64_t>(bits.size()), 1, [&](Value index) {
        builder.scfIf(mask[index],
                      [&] { builder.x(builder.loadQubit(reg, index)); });
      });
      return;
    }
  }

  for (size_t first = 0; first < bits.size();) {
    auto last = bits.find_first_not_of(bits[first], first);
    if (last == std::string_view::npos) {
      last = bits.size();
    }
    if (bits[first] != '0') {
      builder.scfFor(static_cast<int64_t>(bits.size() - last),
                     static_cast<int64_t>(bits.size() - first), 1,
                     [&](Value index) {
                       auto qubit = builder.loadQubit(reg, index);
                       if (bits[first] == '+') {
                         builder.h(qubit);
                       } else {
                         builder.x(qubit);
                       }
                     });
    }
    first = last;
  }
}

} // namespace mqt::bench::detail
