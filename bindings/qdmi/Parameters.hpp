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

#include "qdmi/QDMI.hpp"
#include "qdmi/common/Common.hpp"

#include "nanobind/nanobind.h"
#include "qdmi/client.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace mqt::bindings {
using PythonCustomJobParameter =
    std::variant<std::string, bool, int, double, nanobind::bytes>;
using SessionParameterMap = std::map<QDMI_Session_Parameter, std::string>;
using JobParameterMap = std::map<QDMI_Job_Parameter, PythonCustomJobParameter>;

/// Open only the selected device and apply the Python session overrides.
[[nodiscard]] qdmi::Device
openBuiltinDevice(std::string_view deviceId,
                  const std::optional<nanobind::dict>& session);

[[nodiscard]] inline qdmi::CustomJobParameter
toCustomJobParameter(const PythonCustomJobParameter& parameter) {
  return std::visit(
      [](const auto& value) -> qdmi::CustomJobParameter {
        if constexpr (std::is_same_v<std::decay_t<decltype(value)>,
                                     nanobind::bytes>) {
          return std::as_bytes(std::span(value.c_str(), value.size()));
        } else {
          return value;
        }
      },
      parameter);
}

/// Byte spans borrow the Python objects in the converted mapping.
[[nodiscard]] inline qdmi::JobParameters
toJobParameters(const std::optional<JobParameterMap>& parameters,
                std::optional<std::string> reservationId,
                std::optional<size_t> shots = std::nullopt,
                std::optional<uint32_t> seed = std::nullopt) {
  qdmi::JobParameters result{
      .shots = shots,
      .seed = seed,
      .reservationId = std::move(reservationId),
  };
  if (parameters) {
    for (const auto& [slot, value] : *parameters) {
      result.custom.at(slot - QDMI_JOB_PARAMETER_CUSTOM1) =
          toCustomJobParameter(value);
    }
  }
  return result;
}

} // namespace mqt::bindings
