/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QIR/Execution/Runtime/QIR.h"

#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QIR/Execution/Runtime/Runtime.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

struct alignas(std::max_align_t) TupleHeader {
  int32_t referenceCount = 1;
  int64_t size = 0;
};

} // namespace

[[noreturn]] static void fail(const char* message) noexcept {
  std::fputs("QIR runtime failure: ", stderr);
  std::fputs(message, stderr);
  std::fputc('\n', stderr);
  std::abort();
}

// QIR cannot return native C++ errors across generated frames.
static void requireSuccess(llvm::Error error) noexcept {
  if (error) {
    fail(llvm::toString(std::move(error)).c_str());
  }
}

template <typename T> static T requireValue(llvm::Expected<T> value) noexcept {
  if (!value) {
    fail(llvm::toString(value.takeError()).c_str());
  }
  return std::move(*value);
}

static auto getTupleHeader(Tuple* tuple) -> TupleHeader* {
  return reinterpret_cast<TupleHeader*>(tuple) - 1;
}

static auto controlsFromArray(Array* array) -> llvm::SmallVector<Qubit*> {
  if (array == nullptr) {
    fail("QIR control array must not be null");
  }
  if (std::cmp_not_equal(array->elementSize, sizeof(Qubit*))) {
    fail("QIR control array elements must contain qubit pointers");
  }
  const auto size = __quantum__rt__array_get_size_1d(array);
  llvm::SmallVector<Qubit*> controls(static_cast<std::size_t>(size));
  if (!controls.empty()) {
    std::memcpy(static_cast<void*>(controls.data()), array->data.data(),
                array->data.size());
  }
  return controls;
}

template <typename GateOp, size_t NumParams>
static auto applyGateMatrix(const std::array<double, NumParams>& parameters,
                            std::span<Qubit* const> controls,
                            std::span<Qubit* const> targets) -> void {
  auto& runtime = qir::Runtime::getInstance();
  if constexpr (std::is_same_v<GateOp, mlir::qco::SWAPOp>) {
    if (controls.empty() && targets.size() == 2) {
      requireSuccess(runtime.swap(targets[0], targets[1]));
      return;
    }
  }
  requireSuccess(runtime.apply(
      mlir::qco::getStandardGateMatrix<GateOp>(parameters).entries(), controls,
      targets));
}

template <typename GateOp, size_t NumTargets, typename... Args>
static auto applyGate(Args... args) -> void {
  auto parameters = qir::packOfType<double>(args...);
  auto qubits = qir::packOfType<Qubit*>(args...);
  static_assert(parameters.size() + qubits.size() == sizeof...(Args),
                "Parameters must precede the gate's qubits");
  static_assert(qubits.size() >= NumTargets,
                "Not enough qubits provided for the gate");
  const auto numControls = qubits.size() - NumTargets;
  applyGateMatrix<GateOp>(
      parameters, std::span<Qubit* const>{qubits.data(), numControls},
      std::span<Qubit* const>{qubits.data() + numControls, NumTargets});
}

template <typename GateOp>
static auto applyControlled(Array* controlArray, Qubit* target) -> void {
  const auto controls = controlsFromArray(controlArray);
  const std::array targets{target};
  applyGateMatrix<GateOp>(std::array<double, 0>{}, controls, targets);
}

template <typename GateOp, size_t NumParams, size_t NumTargets>
static auto applyControlledTuple(Array* controls, Tuple* tuple) -> void {
  if (tuple == nullptr) {
    fail("QIR generic controlled argument tuple must not be null");
  }
  const auto validateSize = [&](const std::size_t expected) {
    if (std::cmp_not_equal(getTupleHeader(tuple)->size, expected)) {
      fail("QIR generic controlled argument tuple has an invalid size");
    }
  };

  if constexpr (NumParams == 0) {
    struct Args {
      std::array<Qubit*, NumTargets> targets{};
    };
    static_assert(std::is_standard_layout_v<Args>);
    validateSize(sizeof(Args));
    Args args;
    std::memcpy(&args, tuple, sizeof(Args));
    const auto controlList = controlsFromArray(controls);
    applyGateMatrix<GateOp>(std::array<double, 0>{}, controlList, args.targets);
  } else {
    struct Args {
      std::array<double, NumParams> parameters{};
      std::array<Qubit*, NumTargets> targets{};
    };
    static_assert(std::is_standard_layout_v<Args>);
    validateSize(sizeof(Args));
    Args args;
    std::memcpy(&args, tuple, sizeof(Args));
    const auto controlList = controlsFromArray(controls);
    applyGateMatrix<GateOp>(args.parameters, controlList, args.targets);
  }
}

/// Generic controlled specializations pass a single target directly and
/// otherwise a Tuple of parameters and targets.
template <size_t NumTargets, size_t NumParams>
using ControlledArguments =
    std::conditional_t<NumTargets == 1 && NumParams == 0, Qubit*, Tuple*>;

template <typename GateOp, size_t NumParams, size_t NumTargets>
static auto applyControlledGate(Array* controls,
                                ControlledArguments<NumTargets, NumParams> args)
    -> void {
  if constexpr (NumTargets == 1 && NumParams == 0) {
    applyControlled<GateOp>(controls, args);
  } else {
    applyControlledTuple<GateOp, NumParams, NumTargets>(controls, args);
  }
}

// Only explicit resource errors leave the runtime reusable.
template <typename Resource>
static Resource* allocate(bool* outError) noexcept {
  if (outError != nullptr) {
    *outError = false;
  }
  auto& runtime = qir::Runtime::getInstance();
  auto resource = [&]() -> llvm::Expected<Resource*> {
    if constexpr (std::is_same_v<Resource, Qubit>) {
      return runtime.qAlloc();
    } else {
      return runtime.rAlloc();
    }
  }();
  if (resource) {
    return *resource;
  }
  if (outError == nullptr) {
    fail(llvm::toString(resource.takeError()).c_str());
  }
  llvm::consumeError(resource.takeError());
  *outError = true;
  return nullptr;
}

template <typename Resource>
static void releaseArray(int64_t size, Resource** array) noexcept {
  if (size < 0 || (size > 0 && array == nullptr)) {
    fail("Invalid QIR resource array release");
  }
  auto& runtime = qir::Runtime::getInstance();
  for (auto* resource : std::span(array, static_cast<size_t>(size))) {
    if constexpr (std::is_same_v<Resource, Qubit>) {
      requireSuccess(runtime.qFree(resource));
    } else {
      requireSuccess(runtime.rFree(resource));
    }
  }
}

template <typename Resource>
static void allocateArray(int64_t size, Resource** array,
                          bool* outError) noexcept {
  if (outError != nullptr) {
    *outError = false;
  }
  if (size < 0 || (size > 0 && array == nullptr)) {
    if (outError == nullptr) {
      fail("Invalid QIR resource array allocation");
    }
    *outError = true;
    return;
  }
  for (int64_t i = 0; i < size; ++i) {
    array[i] = allocate<Resource>(outError);
    if (outError != nullptr && *outError) {
      releaseArray(i, array);
      std::fill_n(array, i, nullptr);
      return;
    }
  }
}

extern "C" {

// *** ARRAYS ***
Array* __quantum__rt__array_create_1d(const int32_t size,
                                      const int64_t n) noexcept {
  if (size <= 0 || n < 0) {
    fail("QIR array element size must be positive and length nonnegative");
  }
  const auto elementSize = static_cast<std::size_t>(size);
  const auto length = static_cast<std::size_t>(n);
  constexpr auto maxObjectSize =
      static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
  if (length > maxObjectSize / elementSize) {
    fail("QIR array allocation size overflow");
  }
  auto array = std::make_unique<Array>();
  array->refcount = 1;
  array->data = std::vector(length * elementSize, static_cast<int8_t>(0));
  array->elementSize = size;
  return array.release();
}

int64_t __quantum__rt__array_get_size_1d(const Array* array) noexcept {
  return static_cast<int64_t>(array->data.size()) / array->elementSize;
}

int8_t* __quantum__rt__array_get_element_ptr_1d(Array* array,
                                                const int64_t i) noexcept {
  if (array == nullptr || i < 0 ||
      i >= __quantum__rt__array_get_size_1d(array)) {
    return nullptr;
  }
  return &array->data[static_cast<size_t>(array->elementSize * i)];
}

void __quantum__rt__array_update_reference_count(Array* array,
                                                 const int32_t k) noexcept {
  if (array != nullptr) {
    array->refcount += k;
    if (array->refcount == 0) {
      delete array;
    }
  }
}

Tuple* __quantum__rt__tuple_create(const int64_t size) noexcept {
  if (size < 0) {
    fail("QIR tuple size must not be negative");
  }
  const auto payloadSize = static_cast<std::size_t>(size);
  constexpr auto maxObjectSize =
      static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
  if (payloadSize > maxObjectSize - sizeof(TupleHeader)) {
    fail("QIR tuple allocation size overflow");
  }
  const auto bytes = sizeof(TupleHeader) + payloadSize;
  auto* storage = static_cast<std::byte*>(
      ::operator new(bytes, std::align_val_t{alignof(TupleHeader)}));
  auto* header = std::construct_at(reinterpret_cast<TupleHeader*>(storage));
  header->size = size;
  auto* payload =
      std::next(storage, static_cast<std::ptrdiff_t>(sizeof(TupleHeader)));
  std::ranges::fill_n(payload, size, std::byte{0});
  return reinterpret_cast<Tuple*>(payload);
}

void __quantum__rt__tuple_update_reference_count(Tuple* tuple,
                                                 const int32_t k) noexcept {
  if (tuple == nullptr) {
    return;
  }
  auto* header = getTupleHeader(tuple);
  header->referenceCount += k;
  if (header->referenceCount == 0) {
    std::destroy_at(header);
    ::operator delete(header, std::align_val_t{alignof(TupleHeader)});
  }
}

// *** QUANTUM INSTRUCTION SET AND RUNTIME ***
Qubit* __quantum__rt__qubit_allocate(bool* outError) noexcept {
  return allocate<Qubit>(outError);
}

void __quantum__rt__qubit_array_allocate(const int64_t size, Qubit** array,
                                         bool* outError) noexcept {
  allocateArray(size, array, outError);
}

void __quantum__rt__qubit_array_release(const int64_t size,
                                        Qubit** array) noexcept {
  releaseArray(size, array);
}

Result* __quantum__rt__result_allocate(bool* outError) noexcept {
  return allocate<Result>(outError);
}

void __quantum__rt__result_release(Result* result) noexcept {
  requireSuccess(qir::Runtime::getInstance().rFree(result));
}

void __quantum__rt__result_array_allocate(const int64_t size, Result** array,
                                          bool* outError) noexcept {
  allocateArray(size, array, outError);
}

void __quantum__rt__result_array_release(const int64_t size,
                                         Result** array) noexcept {
  releaseArray(size, array);
}

void __quantum__rt__qubit_release(Qubit* qubit) noexcept {
  requireSuccess(qir::Runtime::getInstance().qFree(qubit));
}

// QUANTUM INSTRUCTION SET
#define MQT_QIR_PARAMS_0
#define MQT_QIR_PARAMS_1 double p0,
#define MQT_QIR_PARAMS_2 double p0, double p1,
#define MQT_QIR_PARAMS_3 double p0, double p1, double p2,
#define MQT_QIR_PARAM_NAMES_0
#define MQT_QIR_PARAM_NAMES_1 p0,
#define MQT_QIR_PARAM_NAMES_2 p0, p1,
#define MQT_QIR_PARAM_NAMES_3 p0, p1, p2,
#define MQT_QIR_TARGETS_1 Qubit* t0
#define MQT_QIR_TARGETS_2 Qubit *t0, Qubit *t1
#define MQT_QIR_TARGETS_3 Qubit *t0, Qubit *t1, Qubit *t2
#define MQT_QIR_TARGET_NAMES_1 t0
#define MQT_QIR_TARGET_NAMES_2 t0, t1
#define MQT_QIR_TARGET_NAMES_3 t0, t1, t2
#define MQT_QIR_DEFINE(OP, NAME, SUFFIX, CTL_SUFFIX, TARGETS, PARAMS,          \
                       PARAM_DECLS, PARAM_NAMES, TARGET_DECLS, TARGET_NAMES)   \
  void __quantum__qis__##NAME##__##SUFFIX(PARAM_DECLS TARGET_DECLS) noexcept { \
    applyGate<OP, TARGETS>(PARAM_NAMES TARGET_NAMES);                          \
  }                                                                            \
  void __quantum__qis__c##NAME##__##SUFFIX(PARAM_DECLS Qubit* c0,              \
                                           TARGET_DECLS) noexcept {            \
    applyGate<OP, TARGETS>(PARAM_NAMES c0, TARGET_NAMES);                      \
  }                                                                            \
  void __quantum__qis__cc##NAME##__##SUFFIX(PARAM_DECLS Qubit* c0, Qubit* c1,  \
                                            TARGET_DECLS) noexcept {           \
    applyGate<OP, TARGETS>(PARAM_NAMES c0, c1, TARGET_NAMES);                  \
  }                                                                            \
  void __quantum__qis__##NAME##__##CTL_SUFFIX(                                 \
      Array* controls, ControlledArguments<TARGETS, PARAMS> args) noexcept {   \
    applyControlledGate<OP, PARAMS, TARGETS>(controls, args);                  \
  }

#define MQT_GATE(KEY, NAME, GETTER, TARGETS, PARAMS, SUFFIX, CTL_SUFFIX)       \
  MQT_QIR_DEFINE(mlir::qco::KEY##Op, NAME, SUFFIX, CTL_SUFFIX, TARGETS,        \
                 PARAMS, MQT_QIR_PARAMS_##PARAMS,                              \
                 MQT_QIR_PARAM_NAMES_##PARAMS, MQT_QIR_TARGETS_##TARGETS,      \
                 MQT_QIR_TARGET_NAMES_##TARGETS)
#include "mqt/Conversion/GateTable.def"

#undef MQT_QIR_DEFINE
#undef MQT_QIR_PARAMS_0
#undef MQT_QIR_PARAMS_1
#undef MQT_QIR_PARAMS_2
#undef MQT_QIR_PARAMS_3
#undef MQT_QIR_PARAM_NAMES_0
#undef MQT_QIR_PARAM_NAMES_1
#undef MQT_QIR_PARAM_NAMES_2
#undef MQT_QIR_PARAM_NAMES_3
#undef MQT_QIR_TARGETS_1
#undef MQT_QIR_TARGETS_2
#undef MQT_QIR_TARGETS_3
#undef MQT_QIR_TARGET_NAMES_1
#undef MQT_QIR_TARGET_NAMES_2
#undef MQT_QIR_TARGET_NAMES_3

void __quantum__qis__gphase__body(const double phase) noexcept {
  qir::Runtime::getInstance().applyGlobalPhase(phase);
}

void __quantum__qis__cnot__body(Qubit* control, Qubit* target) noexcept {
  __quantum__qis__cx__body(control, target);
}

void __quantum__qis__mz__body(Qubit* qubit, Result* result) noexcept {
  requireSuccess(qir::Runtime::getInstance().measure(qubit, result));
}

void __quantum__qis__reset__body(Qubit* qubit) noexcept {
  requireSuccess(qir::Runtime::getInstance().reset(std::array{qubit}));
}

void __quantum__rt__initialize(char* /*unused*/) noexcept {
  qir::Runtime::getInstance().reset();
}

bool __quantum__rt__read_result(Result* result) noexcept {
  return requireValue(qir::Runtime::getInstance().deref(result))->r;
}

void __quantum__rt__write_result(bool value, Result* result) noexcept {
  *requireValue(qir::Runtime::getInstance().deref(result)) = {.r = value};
}

void __quantum__rt__result_record_output(Result* result,
                                         const char* label) noexcept {
  auto& runtime = qir::Runtime::getInstance();
  const auto* value = requireValue(runtime.deref(result));
  runtime.outputResult(value->r, label);
  runtime.appendMeasurementBit(value->r, value->deferredWire);
}

void __quantum__rt__bool_record_output(bool value, const char* label) noexcept {
  auto& runtime = qir::Runtime::getInstance();
  runtime.outputBool(value, label);
  runtime.appendMeasurementBit(value);
}

void __quantum__rt__int_record_output(int64_t value,
                                      const char* label) noexcept {
  qir::Runtime::getInstance().outputInt(value, label);
}

void __quantum__rt__double_record_output(double value,
                                         const char* label) noexcept {
  qir::Runtime::getInstance().outputFloat(value, label);
}

void __quantum__rt__tuple_record_output(int64_t elementCount,
                                        const char* label) noexcept {
  qir::Runtime::getInstance().outputTuple(elementCount, label);
}

void __quantum__rt__array_record_output(int64_t size,
                                        const char* label) noexcept {
  qir::Runtime::getInstance().outputArray(size, label);
}

void __quantum__rt__result_array_record_output(const int64_t size,
                                               Result** results,
                                               const char* label) noexcept {
  if (size < 0 || (size > 0 && results == nullptr)) {
    fail("Invalid QIR result array output");
  }
  auto& runtime = qir::Runtime::getInstance();
  std::string values;
  if (runtime.hasOutput()) {
    values.reserve(static_cast<std::size_t>(size));
  }
  for (Result* result : std::span(results, static_cast<std::size_t>(size))) {
    const auto* value = requireValue(runtime.deref(result));
    if (runtime.hasOutput()) {
      values.push_back(value->r ? '1' : '0');
    }
    runtime.appendMeasurementBit(value->r, value->deferredWire);
  }
  runtime.outputResultArray(values, label);
}

} // extern "C"
