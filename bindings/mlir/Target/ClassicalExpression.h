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

#include "llvm/ADT/StringRef.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace mqt::bindings {

inline constexpr size_t MAX_EXPRESSION_NODES = 16384U;

enum class BinaryOperation : uint8_t {
  BitAnd,
  BitOr,
  BitXor,
  LogicAnd,
  LogicOr,
  Equal,
  NotEqual,
  Less,
  LessEqual,
  Greater,
  GreaterEqual,
  ShiftLeft,
  ShiftRight,
  Add,
  Subtract,
  Multiply,
  Divide,
};

// Qiskit names each operator enum after the uppercase expression function.
inline constexpr auto BINARY_FUNCTIONS =
    std::to_array<std::pair<BinaryOperation, llvm::StringLiteral>>({
        {BinaryOperation::BitAnd, "bit_and"},
        {BinaryOperation::BitOr, "bit_or"},
        {BinaryOperation::BitXor, "bit_xor"},
        {BinaryOperation::LogicAnd, "logic_and"},
        {BinaryOperation::LogicOr, "logic_or"},
        {BinaryOperation::Equal, "equal"},
        {BinaryOperation::NotEqual, "not_equal"},
        {BinaryOperation::Less, "less"},
        {BinaryOperation::LessEqual, "less_equal"},
        {BinaryOperation::Greater, "greater"},
        {BinaryOperation::GreaterEqual, "greater_equal"},
        {BinaryOperation::ShiftLeft, "shift_left"},
        {BinaryOperation::ShiftRight, "shift_right"},
        {BinaryOperation::Add, "add"},
        {BinaryOperation::Subtract, "sub"},
        {BinaryOperation::Multiply, "mul"},
        {BinaryOperation::Divide, "div"},
    });

} // namespace mqt::bindings
