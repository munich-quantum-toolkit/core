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
#include <cstdint>
#include <string_view>

namespace qir {

inline constexpr std::string_view ENTRY_POINT_ATTR = "entry_point";
inline constexpr std::string_view OUTPUT_LABELING_SCHEMA_ATTR =
    "output_labeling_schema";
inline constexpr std::string_view QIR_PROFILES_ATTR = "qir_profiles";
inline constexpr std::string_view IRREVERSIBLE_ATTR = "irreversible";

inline constexpr std::string_view BASE_PROFILE = "base_profile";
inline constexpr std::string_view ADAPTIVE_PROFILE = "adaptive_profile";
inline constexpr std::string_view LABELED_SCHEMA = "labeled";
inline constexpr std::string_view ORDERED_SCHEMA = "ordered";

/// A QIR module flag that MQT Core emits.
struct ModuleFlag {
  llvm::StringLiteral key;
  /// Width of the integer value in LLVM IR; zero for type-list flags.
  uint32_t bitWidth;
  /// Payload capability that a present, nonzero value requires; empty if none
  /// or if the value needs individual interpretation.
  llvm::StringLiteral capability;
};

/// All QIR module flags. Besides the listed capabilities, programs with
/// backward branches require the counted-iteration or conditional-loop
/// capability that `backwards_branching` encodes.
inline constexpr std::array MODULE_FLAGS{
    ModuleFlag{"qir_major_version", 32, ""},
    ModuleFlag{"qir_minor_version", 32, ""},
    ModuleFlag{"dynamic_qubit_management", 1, "qir.dynamic-qubit-management"},
    ModuleFlag{"dynamic_result_management", 1, "qir.dynamic-result-management"},
    ModuleFlag{"writable_results", 1, "qir.writable-results"},
    ModuleFlag{"arrays", 1, "qir.arrays"},
    ModuleFlag{"ir_functions", 1, "qir.ir-functions"},
    ModuleFlag{"multiple_return_points", 1, "qir.multiple-return-points"},
    ModuleFlag{"int_computations", 0, "qir.int-computations"},
    ModuleFlag{"float_computations", 0, "qir.float-computations"},
    ModuleFlag{"multiple_target_branching", 1, "multiway-branching"},
    // Bit 0 requires counted iteration and bit 1 conditional loops.
    ModuleFlag{"backwards_branching", 2, ""},
};

} // namespace qir
