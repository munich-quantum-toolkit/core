/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QiskitTranslation.h"

#include "mqt/Compiler/TargetEnvironment.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/JSON.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mqt::bindings::qiskit {

// Qiskit names each operator enum after the uppercase expression function.
static constexpr auto BINARY_FUNCTIONS =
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

static constexpr auto UNARY_FUNCTIONS =
    std::to_array<std::pair<UnaryOperation, llvm::StringLiteral>>({
        {UnaryOperation::BitNot, "bit_not"},
        {UnaryOperation::LogicNot, "logic_not"},
        {UnaryOperation::Negate, "negate"},
    });

static auto pythonOperation(const auto& functions, llvm::StringRef name,
                            const char* error) {
  for (const auto& [op, function] : functions) {
    if (std::ranges::equal(name, function, {}, {}, llvm::toUpper)) {
      return op;
    }
  }
  throw std::runtime_error(error);
}

static const char* expressionFunction(const auto& functions, auto op,
                                      const char* error) {
  for (const auto& [candidate, function] : functions) {
    if (candidate == op) {
      return function.data();
    }
  }
  throw std::runtime_error(error);
}

BinaryOperation pythonBinaryOperation(llvm::StringRef name) {
  return pythonOperation(
      BINARY_FUNCTIONS, name,
      "Qiskit expression has an unknown Python binary operation");
}

const char* expressionFunction(BinaryOperation op) {
  return expressionFunction(
      BINARY_FUNCTIONS, op,
      "Qiskit expression has an unknown binary operation");
}

UnaryOperation pythonUnaryOperation(llvm::StringRef name) {
  return pythonOperation(
      UNARY_FUNCTIONS, name,
      "Qiskit expression has an unknown Python unary operation");
}

const char* expressionFunction(UnaryOperation op) {
  return expressionFunction(UNARY_FUNCTIONS, op,
                            "Qiskit expression has an unknown unary operation");
}

uint64_t closedControlState(const uint64_t controls) {
  if (controls == 0U || controls > std::numeric_limits<uint64_t>::digits) {
    throw std::runtime_error(
        "Qiskit control modifiers require between 1 and 64 controls");
  }
  return std::numeric_limits<uint64_t>::max() >>
         (std::numeric_limits<uint64_t>::digits - controls);
}

llvm::StringRef controlFlowCapability(ControlFlowKind kind) {
  using Capability = mlir::ProgramCapability;
  switch (kind) {
  case ControlFlowKind::IfElse:
    return Capability::FORWARD_BRANCHING;
  case ControlFlowKind::For:
    return Capability::COUNTED_ITERATION;
  case ControlFlowKind::While:
    return Capability::CONDITIONAL_LOOP;
  case ControlFlowKind::Switch:
    return Capability::MULTIWAY_BRANCHING;
  case ControlFlowKind::Box:
  case ControlFlowKind::Break:
  case ControlFlowKind::Continue:
    return {};
  }
  llvm_unreachable("unknown Qiskit control-flow kind");
}

void ParameterGroupRegistry::add(const ParameterGroup& group) {
  const auto [known, inserted] = groups.try_emplace(group.identity, group);
  if (inserted) {
    if (group.size > MAX_PARAMETER_GROUP_SIZE - totalSize) {
      throw std::runtime_error(
          "Qiskit circuit translation supports at most " +
          std::to_string(MAX_PARAMETER_GROUP_SIZE) +
          " elements across all distinct parameter vectors");
    }
    totalSize += group.size;
    return;
  }
  if (known->second.name != group.name || known->second.size != group.size) {
    throw std::runtime_error(
        "one Qiskit parameter group has conflicting metadata");
  }
}

void validateRegisterName(const llvm::StringRef name, llvm::StringSet<>& names,
                          const std::string_view kind) {
  if (name.contains('\0') || !llvm::json::isUTF8(name)) {
    throw std::runtime_error(
        "Qiskit register names must be UTF-8 without null characters");
  }
  if (name.empty() || !names.insert(name).second) {
    throw std::runtime_error("Qiskit requires unique, non-empty " +
                             std::string(kind) + " register names");
  }
}

std::optional<uint32_t>
validateRegisterLayout(const std::vector<Register>& registers,
                       const uint32_t total, const std::string_view kind) {
  llvm::StringSet<> names;
  uint32_t loose = total;
  uint64_t expected = total;
  bool canonical = true;
  for (const auto& reg : registers) {
    validateRegisterName(reg.name, names, kind);
    if (reg.bits.empty()) {
      throw std::runtime_error("MQT Core does not support empty " +
                               std::string(kind) + " registers");
    }
    if (loose == total) {
      loose = reg.bits.front();
      expected = loose;
    }
    for (const auto bit : reg.bits) {
      if (bit >= total) {
        throw std::runtime_error("Qiskit register bit is out of bounds");
      }
      canonical &= bit == expected;
      ++expected;
    }
  }
  return canonical && expected == total ? std::optional(loose) : std::nullopt;
}

} // namespace mqt::bindings::qiskit
