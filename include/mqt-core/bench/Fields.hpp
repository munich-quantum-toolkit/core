/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

/// @file Fields.hpp
/// Field tables for benchmark options.
///
/// Each flat options struct lists its parameters in a static `FIELDS`
/// tuple. JSON reading and writing, the JSON schema, the single-field
/// validation of `create()`, and the Python options class derive from this
/// table. Cross-field rules stay in each benchmark's `create()`.

#pragma once

#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>

namespace mqt::bench {

/// One JSON spelling of an option value.
///
/// The Python enum member name is the upper-case spelling.
template <class T> struct Spelling {
  std::string_view name;
  T value;
};

/// Whether a parameter must be given or falls back to its default.
enum class Presence : uint8_t { Required, Optional };

/// One benchmark parameter.
///
/// Integers check `[minimum, maximum]`; strings check their width against the
/// same bounds and declare `pattern` in the schema. Fields with spellings
/// accept only those values. Optional fields take their default from a
/// value-initialized options struct; `std::optional` members have none.
template <class Options, class T, size_t N = 0> struct Field {
  using Type = T;
  std::string_view name;
  T Options::* member;
  Presence presence = Presence::Required;
  uint64_t minimum = 0;
  uint64_t maximum = 0;
  std::string_view pattern = "^[01]+$";
  std::array<Spelling<T>, N> spellings{};
};

/// Describe an unsigned integer in `[minimum, maximum]`.
template <class Options, class T>
[[nodiscard]] constexpr Field<Options, T>
integer(std::string_view name, T Options::* member, uint64_t minimum,
        uint64_t maximum, Presence presence = Presence::Required) {
  return {name, member, presence, minimum, maximum};
}

/// Describe a required string whose width is in `[minimum, maximum]`.
template <class Options>
[[nodiscard]] constexpr Field<Options, std::string>
bitstring(std::string_view name, std::string Options::* member,
          uint64_t minimum, uint64_t maximum,
          std::string_view pattern = "^[01]+$") {
  return {name, member, Presence::Required, minimum, maximum, pattern};
}

/// Describe an optional Boolean.
template <class Options>
[[nodiscard]] constexpr Field<Options, bool> flag(std::string_view name,
                                                  bool Options::* member) {
  return {.name = name, .member = member, .presence = Presence::Optional};
}

/// Describe an optional value that accepts only `spellings`.
template <class Options, class T, size_t N>
[[nodiscard]] constexpr Field<Options, T, N>
choice(std::string_view name, T Options::* member,
       const std::array<Spelling<T>, N>& spellings) {
  return {name, member, Presence::Optional, 0, 0, {}, spellings};
}

/// Check every field of `options` against its bounds and spellings.
///
/// Diagnostics name the field after `label`, with underscores as spaces.
template <class Options>
[[nodiscard]] llvm::Error validateFields(const Options& options,
                                         std::string_view label) {
  std::string message;
  const auto invalid =
      [&]<class T, size_t N>(const Field<Options, T, N>& field) {
        auto name = std::string(field.name);
        std::ranges::replace(name, '_', ' ');
        const auto& value = options.*field.member;
        if constexpr (N != 0) {
          if (std::ranges::none_of(field.spellings, [&](const auto& spelling) {
                return spelling.value == value;
              })) {
            message = llvm::formatv("unknown {0} {1}", label, name);
          }
        } else if constexpr (std::is_same_v<T, std::string>) {
          if (value.size() < field.minimum || value.size() > field.maximum) {
            message = llvm::formatv("{0} {1} width must be between {2} and {3}",
                                    label, name, field.minimum, field.maximum);
          }
        } else if constexpr (!std::is_same_v<T, bool>) {
          const std::optional<uint64_t> number(value);
          if (number && (*number < field.minimum || *number > field.maximum)) {
            message = llvm::formatv("{0} {1} must be between {2} and {3}",
                                    label, name, field.minimum, field.maximum);
          }
        }
        return !message.empty();
      };
  std::apply([&](const auto&... field) { (invalid(field) || ...); },
             Options::FIELDS);
  if (message.empty()) {
    return llvm::Error::success();
  }
  return llvm::createStringError(
      std::make_error_code(std::errc::invalid_argument), message);
}

} // namespace mqt::bench
