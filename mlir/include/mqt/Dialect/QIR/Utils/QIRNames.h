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

#include "mqt/Dialect/QC/Translation/StandardGate.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace mlir::qir {

// Shared by LLVM IR consumers and MLIR lowering.
inline constexpr char QIR_QIS_PREFIX[] = "__quantum__qis__";
inline constexpr char QIR_CNOT[] = "__quantum__qis__cnot__body";
inline constexpr char QIR_TUPLE_RECORD_OUTPUT[] =
    "__quantum__rt__tuple_record_output";

inline constexpr char QIR_QUBIT_ARRAY_ALLOC[] =
    "__quantum__rt__qubit_array_allocate";
inline constexpr char QIR_QUBIT_ARRAY_RELEASE[] =
    "__quantum__rt__qubit_array_release";

inline constexpr char QIR_QUBIT_ALLOC[] = "__quantum__rt__qubit_allocate";
inline constexpr char QIR_QUBIT_RELEASE[] = "__quantum__rt__qubit_release";

inline constexpr char QIR_RESULT_ARRAY_ALLOC[] =
    "__quantum__rt__result_array_allocate";
inline constexpr char QIR_RESULT_ARRAY_RECORD_OUTPUT[] =
    "__quantum__rt__result_array_record_output";
inline constexpr char QIR_RESULT_ARRAY_RELEASE[] =
    "__quantum__rt__result_array_release";

inline constexpr char QIR_RESULT_ALLOC[] = "__quantum__rt__result_allocate";
inline constexpr char QIR_RESULT_RELEASE[] = "__quantum__rt__result_release";

inline constexpr char QIR_INITIALIZE[] = "__quantum__rt__initialize";
inline constexpr char QIR_MEASURE[] = "__quantum__qis__mz__body";
inline constexpr char QIR_READ_RESULT[] = "__quantum__rt__read_result";
// The QIR 1.0 name, accepted on import only.
inline constexpr char QIR_READ_RESULT_BODY[] =
    "__quantum__qis__read_result__body";
inline constexpr char QIR_WRITE_RESULT[] = "__quantum__rt__write_result";
inline constexpr char QIR_RECORD_OUTPUT[] =
    "__quantum__rt__result_record_output";
inline constexpr char QIR_BOOL_RECORD_OUTPUT[] =
    "__quantum__rt__bool_record_output";
inline constexpr char QIR_INT_RECORD_OUTPUT[] =
    "__quantum__rt__int_record_output";
inline constexpr char QIR_ARRAY_RECORD_OUTPUT[] =
    "__quantum__rt__array_record_output";
inline constexpr char QIR_DOUBLE_RECORD_OUTPUT[] =
    "__quantum__rt__double_record_output";
inline constexpr char QIR_RESET[] = "__quantum__qis__reset__body";
// Accepted on import only; QIR export emits neither.
inline constexpr char QIR_MEASURE_RESET[] = "__quantum__qis__mresetz__body";
inline constexpr char QIR_BARRIER[] = "__quantum__qis__barrier__body";

inline constexpr char QIR_ARRAY_CREATE[] = "__quantum__rt__array_create_1d";
inline constexpr char QIR_ARRAY_ELEMENT[] =
    "__quantum__rt__array_get_element_ptr_1d";
inline constexpr char QIR_ARRAY_RELEASE[] =
    "__quantum__rt__array_update_reference_count";
inline constexpr char QIR_TUPLE_CREATE[] = "__quantum__rt__tuple_create";
inline constexpr char QIR_TUPLE_RELEASE[] =
    "__quantum__rt__tuple_update_reference_count";

#define MQT_QIS_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX,   \
                     ...)                                                      \
  inline constexpr char QIR_##GETTER[] =                                       \
      "__quantum__qis__" #NAME "__" #SUFFIX;                                   \
  inline constexpr char QIR_C##GETTER[] =                                      \
      "__quantum__qis__c" #NAME "__" #SUFFIX;                                  \
  inline constexpr char QIR_CC##GETTER[] =                                     \
      "__quantum__qis__cc" #NAME "__" #SUFFIX;                                 \
  inline constexpr char QIR_##GETTER##_CTL[] =                                 \
      "__quantum__qis__" #NAME "__" #CTL_SUFFIX;                               \
  inline llvm::StringRef getFnName##GETTER(size_t numControls) {               \
    static constexpr std::array<llvm::StringRef, 4> NAMES{                     \
        QIR_##GETTER, QIR_C##GETTER, QIR_CC##GETTER, QIR_##GETTER##_CTL};      \
    return NAMES[std::min(numControls, NAMES.size() - 1)];                     \
  }
#include "mqt/Conversion/GateTable.def"

/// Return the QIS symbol for a canonical operation or a QIR spelling.
/// An empty result leaves the name to the receiver.
[[nodiscard]] inline llvm::StringRef
canonicalQISName(llvm::StringRef name, llvm::StringRef suffix = "body") {
  if (suffix == "body") {
    const auto special = llvm::StringSwitch<llvm::StringRef>(name)
                             .Cases({"m", "measure", "mz"}, QIR_MEASURE)
                             .Case("reset", QIR_RESET)
                             .Case("barrier", QIR_BARRIER)
                             .Case("mresetz", QIR_MEASURE_RESET)
                             .Case("toffoli", QIR_CCX)
                             .Default({});
    if (!special.empty()) {
      return special;
    }
  }
  const bool packed = suffix == "ctl" || suffix == "ctladj";
  size_t controls = packed ? 3 : 0;
  // CU has a fourth parameter. A controlled U uses cu3.
  if (!packed && name != "cu" && name.consume_front("c")) {
    controls = name.consume_front("c") ? 2 : 1;
  }
  name = llvm::StringSwitch<llvm::StringRef>(name)
             .Case("r1", "p")
             .Case("phased_rx", "r")
             .Default(name);
#define MQT_QIS_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX,   \
                     METHOD, ...)                                              \
  if ((name == #METHOD && suffix == (packed ? "ctl" : "body")) ||              \
      (name == #NAME && suffix == (packed ? #CTL_SUFFIX : #SUFFIX))) {         \
    return getFnName##GETTER(controls);                                        \
  }
#include "mqt/Conversion/GateTable.def"
  return {};
}

/// Runtime output calls that take a value or container size and a label.
/// The three-argument Result array call also accesses a buffer.
[[nodiscard]] inline bool isOutputRecord(llvm::StringRef name) {
  return name == QIR_RECORD_OUTPUT || name == QIR_BOOL_RECORD_OUTPUT ||
         name == QIR_INT_RECORD_OUTPUT || name == QIR_DOUBLE_RECORD_OUTPUT ||
         name == QIR_TUPLE_RECORD_OUTPUT || name == QIR_ARRAY_RECORD_OUTPUT;
}

/// A standard QIS gate and the layout of its operands.
struct QISGate {
  qc::StandardGate gate;
  uint8_t parameters;
  uint8_t targets;
  uint8_t controls = 0;
  bool packed = false;

  /// A generic controlled call passes one unparameterized target directly.
  [[nodiscard]] bool usesTuple() const {
    return packed && (parameters != 0 || targets != 1);
  }
};

[[nodiscard]] inline std::optional<QISGate>
lookupQISGate(llvm::StringRef name) {
  using Gate = qc::StandardGate;
  return llvm::StringSwitch<std::optional<QISGate>>(name)
#define MQT_QIS_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, ...)                  \
  .Case(QIR_##GETTER, QISGate{Gate::KEY, PARAMS, TARGETS})                     \
      .Case(QIR_C##GETTER, QISGate{Gate::KEY, PARAMS, TARGETS, 1})             \
      .Case(QIR_CC##GETTER, QISGate{Gate::KEY, PARAMS, TARGETS, 2})            \
      .Case(QIR_##GETTER##_CTL, QISGate{Gate::KEY, PARAMS, TARGETS, 0, true})
#include "mqt/Conversion/GateTable.def"
      .Case(QIR_CNOT, QISGate{Gate::X, 0, 1, 1})
      .Default(std::nullopt);
}

} // namespace mlir::qir
