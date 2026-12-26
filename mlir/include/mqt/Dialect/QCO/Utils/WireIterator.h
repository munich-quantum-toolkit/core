/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"

#include <cstddef>
#include <cstdint>
#include <iterator>

namespace mlir::qco {

/// Traverse a linear QCO qubit or qubit tensor in either direction.
///
/// QTensor extraction and insertion continue the tensor chain and start or
/// end a scalar wire. Splits, joins and generic calls end their input chains
/// and start new output chains. Unitary calls continue the wire.
class [[nodiscard]] WireIterator {
public:
  using iterator_category = std::bidirectional_iterator_tag;
  using difference_type = std::ptrdiff_t;
  using value_type = Operation*;

  WireIterator() = default;

  /// Start at the defining operation, or null for a block argument.
  explicit WireIterator(Value value)
      : op_(value.getDefiningOp()), value_(value), pos_(Position::Live) {}

  /// Return the operation the iterator points to.
  [[nodiscard]] Operation* operation() const;

  /// Return the quantum value at this position.
  ///
  /// Terminal operations retain their input value. Sentinel access reports a
  /// fatal internal error.
  [[nodiscard]] Value value() const;

  /// Return the operation the iterator points to.
  [[nodiscard]] Operation* operator*() const { return operation(); }

  WireIterator& operator++() {
    forward();
    return *this;
  }

  WireIterator operator++(int) {
    auto tmp = *this;
    operator++();
    return tmp;
  }

  WireIterator& operator--() {
    backward();
    return *this;
  }

  WireIterator operator--(int) {
    auto tmp = *this;
    operator--();
    return tmp;
  }

  bool operator==(const WireIterator&) const = default;

  bool operator==([[maybe_unused]] std::default_sentinel_t s) const {
    return pos_ == Position::PastTail || pos_ == Position::BeforeHead;
  }

private:
  enum class Position : uint8_t { BeforeHead, Live, Tail, PastTail };

  void forward();
  void backward();

  Operation* op_ = nullptr;
  Value value_;
  Position pos_ = Position::PastTail;
};

/// Categorizes the current traversal direction.
enum class WireDirection : uint8_t { Forward, Backward };

/// A range over the def-use chain of a quantum wire.
struct WireRange {
  explicit WireRange(Value value) : begin_(value) {}

  [[nodiscard]] WireIterator begin() const { return begin_; }
  [[nodiscard]] static std::default_sentinel_t end() {
    return std::default_sentinel;
  }

private:
  WireIterator begin_;
};
} // namespace mlir::qco
