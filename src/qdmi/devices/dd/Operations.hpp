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

#include "qdmi/constants.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>

namespace qdmi::dd {
inline constexpr std::array PROGRAM_FORMATS = {
    QDMI_PROGRAM_FORMAT_QASM2,
    QDMI_PROGRAM_FORMAT_QASM3,
    QDMI_PROGRAM_FORMAT_QIRBASESTRING,
    QDMI_PROGRAM_FORMAT_QIRBASEMODULE,
    QDMI_PROGRAM_FORMAT_QIRADAPTIVESTRING,
    QDMI_PROGRAM_FORMAT_QIRADAPTIVEMODULE,
};

struct OperationInfo {
  const char* name{};
  std::size_t numSites{};
  std::size_t numParams{};
  bool isVariadic = false;
  bool supportsArbitraryPositiveControls = false;
};

namespace gate {
// DDSIM uses the builder names except for the identity.
#define MQT_PROGRAM_GATE(TARGETS, PARAMS, OP, METHOD, ...)                     \
  inline constexpr OperationInfo METHOD{                                       \
      .name = std::string_view(#METHOD) == "id" ? "i" : #METHOD,               \
      .numSites = TARGETS,                                                     \
      .numParams = PARAMS,                                                     \
      .supportsArbitraryPositiveControls = true,                               \
  };
#include "mqt/Conversion/GateTable.def"
} // namespace gate

constexpr OperationInfo fixedAlias(const char* name, OperationInfo base,
                                   size_t controls) {
  return {
      .name = name,
      .numSites = base.numSites + controls,
      .numParams = base.numParams,
  };
}

// Keep the device's enumeration order and explicit aliases.
inline constexpr std::array OPERATIONS{
    OperationInfo{
        .name = "gphase",
        .numParams = 1,
        .supportsArbitraryPositiveControls = true,
    },
    gate::id,
    gate::x,
    fixedAlias("cx", gate::x, 1),
    fixedAlias("ccx", gate::x, 2),
    OperationInfo{.name = "mcx", .isVariadic = true},
    gate::y,
    fixedAlias("cy", gate::y, 1),
    gate::z,
    fixedAlias("cz", gate::z, 1),
    fixedAlias("ccz", gate::z, 2),
    gate::h,
    fixedAlias("ch", gate::h, 1),
    gate::s,
    fixedAlias("cs", gate::s, 1),
    gate::sdg,
    fixedAlias("csdg", gate::sdg, 1),
    gate::t,
    gate::tdg,
    gate::sx,
    fixedAlias("csx", gate::sx, 1),
    gate::sxdg,
    OperationInfo{.name = "gpi", .numSites = 1, .numParams = 1},
    OperationInfo{.name = "gpi2", .numSites = 1, .numParams = 1},
    gate::r,
    gate::rx,
    fixedAlias("crx", gate::rx, 1),
    gate::ry,
    fixedAlias("cry", gate::ry, 1),
    gate::rz,
    fixedAlias("crz", gate::rz, 1),
    gate::p,
    fixedAlias("cp", gate::p, 1),
    OperationInfo{
        .name = "mcp",
        .numParams = gate::p.numParams,
        .isVariadic = true,
    },
    fixedAlias("u1", gate::p, 0),
    fixedAlias("cu1", gate::p, 1),
    gate::u2,
    gate::u,
    fixedAlias("u3", gate::u, 0),
    fixedAlias("cu3", gate::u, 1),
    gate::swap,
    fixedAlias("cswap", gate::swap, 1),
    gate::iswap,
    OperationInfo{.name = "sqrt_iswap", .numSites = 2},
    gate::dcx,
    gate::ecr,
    gate::rxx,
    gate::ryy,
    gate::rzz,
    gate::rzx,
    gate::xx_minus_yy,
    gate::xx_plus_yy,
    gate::rccx,
    OperationInfo{.name = "measure", .numSites = 1},
    OperationInfo{.name = "reset", .numSites = 1},
    OperationInfo{.name = "barrier", .isVariadic = true},
    OperationInfo{.name = "if_else", .isVariadic = true},
    OperationInfo{.name = "for_loop", .isVariadic = true},
    OperationInfo{.name = "while_loop", .isVariadic = true},
    OperationInfo{.name = "switch_case", .isVariadic = true},
    OperationInfo{.name = "break_loop", .isVariadic = true},
    OperationInfo{.name = "store"},
    OperationInfo{.name = "continue_loop", .isVariadic = true},
};

[[nodiscard]] inline bool supportsFixedOperation(std::string_view name,
                                                 std::size_t parameters,
                                                 std::size_t sites) {
  return std::ranges::any_of(OPERATIONS, [&](const auto& operation) {
    return !operation.isVariadic && name == operation.name &&
           parameters == operation.numParams && sites == operation.numSites;
  });
}
} // namespace qdmi::dd
