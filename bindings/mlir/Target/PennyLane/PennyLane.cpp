/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "PennyLane.h"

#include "mqt/Compiler/CompilationOptions.h"
#include "mqt/Compiler/QDMIAdapter.h"
#include "mqt/Compiler/ResultLayout.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Support/IntegerExpressions.h"
#include "qdmi/Parameters.hpp"
#include "qdmi/QDMI.hpp"

#include "Array.hpp"
#include "CircuitRecorder.h"
#include "QDMIContext.h"
#include "QDMIDevice.h"
#include "QDMIReadout.h"
#include "Result.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"
#include "nanobind/stl/map.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/pair.h"
#include "nanobind/stl/shared_ptr.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/tuple.h"
#include "nanobind/stl/variant.h"
#include "nanobind/stl/vector.h"
#include "qdmi/client.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Value.h"
#include "mlir/Target/ClassicalExpression.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::bindings::pennylane {
namespace nb = nanobind;
using namespace nb::literals;

using Samples =
    nb::ndarray<nb::numpy, int8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

using Expression = std::tuple<std::string, size_t, size_t>;
using Instruction = std::variant<std::string, int64_t, Expression>;

static mlir::Value predicate(mlir::qc::QCProgramBuilder& builder,
                             mlir::Value value) {
  if (value.getType().isInteger(1)) {
    return value;
  }
  return builder.createOrFold<mlir::arith::CmpIOp>(
      mlir::arith::CmpIPredicate::ne, value, builder.intConstant(0));
}

static mlir::Value evaluate(mlir::qc::QCProgramBuilder& builder,
                            llvm::StringRef op, mlir::Value lhs,
                            mlir::Value rhs) {
  using namespace mlir::arith;
  if (op == "logical_not") {
    return builder.createOrFold<XOrIOp>(predicate(builder, lhs),
                                        builder.boolConstant(true));
  }
  // Logical operators test truthiness. Arithmetic widens a measured bit
  // as 0 or 1, even for signed comparisons.
  if (op == "logical_and" || op == "logical_or" || op == "logical_xor") {
    lhs = predicate(builder, lhs);
    rhs = predicate(builder, rhs);
    op = op == "logical_and"  ? "bit_and"
         : op == "logical_or" ? "bit_or"
                              : "bit_xor";
  } else if (op != "bit_xor" || lhs.getType() != rhs.getType()) {
    const auto integer = [&](mlir::Value value) {
      return value.getType().isInteger(1)
                 ? builder.createOrFold<ExtUIOp>(builder.getI64Type(), value)
                 : value;
    };
    lhs = integer(lhs);
    rhs = integer(rhs);
  }
  for (const auto& [kind, name] : BINARY_FUNCTIONS) {
    if (name != op) {
      continue;
    }
    if (auto result = mlir::mqt::buildScalarBinary(
            builder, builder.getLoc(), kind, lhs, rhs, /*isUnsigned=*/false)) {
      return result;
    }
    if (auto result = mlir::mqt::buildComparison(
            builder, builder.getLoc(), kind, lhs, rhs, /*isUnsigned=*/false)) {
      return result;
    }
    break;
  }
  throw nb::value_error(
      ("Unsupported measurement operation " + op).str().c_str());
}

static std::pair<mlir::Value, bool>
condition(mlir::qc::QCProgramBuilder& builder, const nb::object& value,
          const llvm::StringMap<mlir::Value>& measured) {
  const auto lookup = [&](llvm::StringRef id) {
    auto bit = measured.lookup(id);
    if (!bit) {
      throw nb::value_error(
          "A conditional gate requires a preceding measurement");
    }
    return bit;
  };
  if (!nb::cast<bool>(value.attr("has_processing"))) {
    const nb::object inputs = value.attr("measurements");
    if (nb::len(inputs) != 1) {
      throw nb::value_error("Expected one unprocessed measurement");
    }
    return {lookup(nb::cast<std::string>(inputs[0].attr("meas_uid"))), true};
  }
  const auto trace =
      nb::module_::import_("mqt.core._pennylane_condition").attr("trace");
  const auto [ops, onOne] = nb::cast<std::pair<std::vector<Instruction>, bool>>(
      trace(value, MAX_EXPRESSION_NODES));
  std::vector<mlir::Value> values;
  values.reserve(ops.size());
  for (const auto& instruction : ops) {
    if (const auto* id = std::get_if<std::string>(&instruction)) {
      values.push_back(lookup(*id));
    } else if (const auto* literal = std::get_if<int64_t>(&instruction)) {
      values.push_back(builder.intConstant(*literal));
    } else {
      const auto& [op, lhs, rhs] = std::get<Expression>(instruction);
      values.push_back(evaluate(builder, op, values.at(lhs), values.at(rhs)));
    }
  }
  if (values.empty()) {
    throw nb::value_error("Missing measurement predicate");
  }
  return {predicate(builder, values.back()), onOne};
}

/// Record the tape's gates on freshly allocated recorder wires.
static void recordCircuit(mqt::pennylane::CircuitRecorder& recorder,
                          const nb::object& tape, const nb::object& wires) {
  const auto declared = wires.is_none() ? tape.attr("wires") : wires;
  // Import pennylane2 directly once we drop PennyLane Classic (#3618).
  const auto modules = nb::borrow<nb::dict>(PyImport_GetModuleDict());
  const auto sdk = nb::module_::import_(
      modules.contains("pennylane2") ? "pennylane2" : "pennylane");
  const auto dynamicWire = sdk.attr("wires").attr("DynamicWire");
  nb::dict wireMap;
  size_t width = 0;
  for (const auto wire : nb::borrow<nb::iterable>(declared)) {
    if (nb::isinstance(wire, dynamicWire)) {
      continue;
    }
    if (wireMap.contains(wire)) {
      throw nb::value_error("PennyLane wire labels must be unique");
    }
    wireMap[wire] = nb::int_(width++);
  }
  // The recorder needs an active register, even without static wires.
  const auto registerSize = std::max<size_t>(width, 1);
  // Recorder IDs continue across allocations; labels map to offsets.
  const auto first = recorder.allocate(registerSize).front();
  const auto indices = [&wireMap, first](const nb::object& wireLabels) {
    std::vector<QubitIdType> result;
    for (const auto wire : nb::borrow<nb::iterable>(wireLabels)) {
      result.push_back(first + nb::cast<QubitIdType>(wireMap[wire]));
    }
    return result;
  };
  const auto modifiers = sdk.attr("ops").attr("op_math");
  const auto midMeasure = sdk.attr("ops").attr("MidMeasure");
  const auto conditional = modifiers.attr("Conditional");
  llvm::StringMap<mlir::Value> measured;
  nb::object previous;
  mlir::Value bit;
  bool onOne = true;
  const auto adjoint = modifiers.attr("Adjoint");
  const auto controlled = modifiers.attr("Controlled");
  for (const auto handle : nb::borrow<nb::iterable>(tape.attr("operations"))) {
    auto operation = nb::borrow<nb::object>(handle);
    // PennyLane gives every gate in a conditional block the same predicate.
    if (nb::isinstance(operation, conditional)) {
      nb::object value = operation.attr("meas_val");
      if (!value.is(previous)) {
        std::tie(bit, onOne) = condition(recorder.builder(), value, measured);
        previous = std::move(value);
      }
      operation = operation.attr("base");
    } else {
      previous = {};
      bit = {};
    }
    if (nb::isinstance(operation, midMeasure)) {
      const auto sites = indices(operation.attr("wires"));
      if (bit || sites.size() != 1 || !operation.attr("postselect").is_none() ||
          nb::cast<bool>(operation.attr("reset"))) {
        throw nb::value_error(
            "Defer reset and postselected measurements before import");
      }
      const auto id = nb::cast<std::string>(operation.attr("meas_uid"));
      if (!measured.try_emplace(id, recorder.measure(sites.front())).second) {
        throw nb::value_error("Duplicate PennyLane measurement ID");
      }
      continue;
    }
    bool inverse = false;
    std::vector<QubitIdType> controls;
    std::vector<bool> controlValues;
    while (true) {
      if (nb::isinstance(operation, adjoint)) {
        inverse = !inverse;
      } else if (nb::isinstance(operation, controlled)) {
        const auto outer = indices(operation.attr("control_wires"));
        controls.insert(controls.end(), outer.begin(), outer.end());
        for (const auto value :
             nb::borrow<nb::iterable>(operation.attr("control_values"))) {
          const auto truth = PyObject_IsTrue(value.ptr());
          if (truth < 0) {
            throw nb::python_error();
          }
          controlValues.push_back(truth != 0);
        }
      } else {
        break;
      }
      operation = operation.attr("base");
    }
    const auto name = nb::cast<std::string>(operation.attr("name"));
    if (name == "Allocate" || name == "Deallocate") {
      const nb::object labels = operation.attr("wires");
      const bool allocate = name == "Allocate";
      if (bit || inverse || !controls.empty()) {
        throw nb::value_error("Cannot control or invert a wire lifetime");
      }
      for (auto wire : nb::borrow<nb::iterable>(labels)) {
        if (!nb::isinstance(wire, dynamicWire) ||
            wireMap.contains(wire) == allocate) {
          throw nb::value_error("Invalid dynamic wire lifetime");
        }
      }
      if (allocate) {
        const auto ids = recorder.allocate(nb::len(labels));
        size_t index = 0;
        for (auto wire : nb::borrow<nb::iterable>(labels)) {
          wireMap[wire] = nb::int_(ids[index++] - first);
        }
      } else {
        recorder.release(indices(labels));
        for (auto wire : nb::borrow<nb::iterable>(labels)) {
          nb::del(wireMap[wire]);
        }
      }
      continue;
    }
    auto operands = indices(operation.attr("wires"));
    if (name == "BasisState") {
      if (bit || inverse || !controls.empty()) {
        throw nb::value_error("BasisState cannot be controlled or inverted");
      }
      llvm::SmallVector<int8_t> bits;
      for (const auto bit :
           nb::borrow<nb::iterable>(operation.attr("parameters")[0])) {
        const auto value = PyFloat_AsDouble(bit.ptr());
        if (PyErr_Occurred() != nullptr) {
          throw nb::python_error();
        }
        if (value != 0 && value != 1) {
          throw nb::value_error("BasisState entries must be zero or one");
        }
        bits.push_back(static_cast<int8_t>(value));
      }
      recorder.setBasisState(bits, operands);
      continue;
    }
    const auto emit = [&](auto gate) {
      if (!bit) {
        gate();
      } else {
        recorder.conditional(bit, onOne, gate);
      }
    };
    if (name == "QubitUnitary") {
      // JAX cannot cast to complex128 when 64-bit mode is disabled.
      const auto values = nb::module_::import_("numpy").attr(
          "ascontiguousarray")(operation.attr("parameters")[0], "complex128");
      const auto matrix =
          nb::cast<nb::ndarray<const std::complex<double>, nb::ndim<2>,
                               nb::c_contig, nb::device::cpu>>(values);
      if (matrix.shape(0) != matrix.shape(1)) {
        throw nb::value_error("QubitUnitary matrix must be square");
      }
      emit([&] {
        recorder.matrixOperation({matrix.data(), matrix.data() + matrix.size()},
                                 operands, inverse, controls, controlValues);
      });
      continue;
    }
    std::vector<double> parameters;
    for (const auto parameter :
         nb::borrow<nb::iterable>(operation.attr("parameters"))) {
      const auto value = PyFloat_AsDouble(parameter.ptr());
      if (PyErr_Occurred() != nullptr) {
        throw nb::python_error();
      }
      parameters.push_back(value);
    }
    emit([&] {
      recorder.namedOperation(name, parameters, operands, inverse, controls,
                              controlValues);
    });
  }
  if (recorder.wires().size() != registerSize) {
    throw nb::value_error("Dynamic wires must be released before readout");
  }
}

mlir::QCProgram importCircuit(const nb::object& tape, const nb::object& wires) {
  mqt::pennylane::CircuitRecorder recorder;
  recordCircuit(recorder, tape, wires);
  const nb::gil_scoped_release release;
  return recorder.takeProgram();
}

/// Compile a tape for the context's target, or return nothing if no wire is
/// touched and the readout is known.
static std::optional<mlir::CompiledProgram>
compileCircuit(const catalyst::Context& context, const nb::object& tape,
               const nb::object& wires) {
  // A fresh dialect context costs more than recording a small tape. The IR
  // never leaves this thread, so its recorder can reuse one. The recorder is
  // not re-entrant; operator attributes must not compile another tape.
  thread_local mqt::pennylane::CircuitRecorder recorder;
  if (!recorder.wires().empty()) {
    throw nb::value_error("Cannot record a nested PennyLane tape");
  }
  // Release the wires after every tape, including a rejected one.
  const auto release = llvm::scope_exit([] {
    if (!recorder.wires().empty()) {
      recorder.release(recorder.wires());
    }
  });
  recordCircuit(recorder, tape, wires);
  if (!recorder.hasTouchedWires()) {
    return std::nullopt;
  }
  const nb::gil_scoped_release unlocked;
  return unwrap(mlir::CompiledProgram::compile(
      recorder.takeProgram(), context.environment(), context.options()));
}

void registerBindings(nb::module_& m) {
  auto pennylane = m.def_submodule(
      "_pennylane", "Runtime support for the PennyLane QDMI device.");
  nb::class_<catalyst::Context, runtime::Context>(
      pennylane, "Context", nb::sig("class Context(_ExecutionContext)"),
      "Retain a QDMI device, target snapshot, and job parameters.")
      .def(nb::new_([](const qdmi::Device& device,
                       std::optional<std::string> reservationId,
                       const std::optional<JobParameterMap>& customParameters,
                       std::optional<QDMI_Program_Format> programFormat,
                       const std::optional<mlir::CompilationOptions>& options,
                       std::optional<uint32_t> seed) {
             auto parameters =
                 toJobParameters(customParameters, std::move(reservationId),
                                 std::nullopt, seed);
             const nb::gil_scoped_release release;
             return catalyst::Context::create(
                 device, std::move(parameters), programFormat,
                 options.value_or(mlir::CompilationOptions{}));
           }),
           "device"_a, nb::kw_only(), "reservation_id"_a = nb::none(),
           "custom_parameters"_a.noconvert() = nb::none(),
           "program_format"_a = nb::none(), "options"_a = nb::none(),
           "seed"_a = nb::none(),
           R"doc(Create a context for native compilation and submission.

Args:
    device: Open QDMI device retained for the context lifetime.
    custom_parameters: Provider-specific parameters keyed by slot.
    program_format: Preferred program format, or automatic selection.
    options: Compiler controls for each recorded program, or the defaults.
    seed: Optional base seed for the device stream.
    reservation_id: Provider reservation to use for all submitted jobs.

Byte parameters are copied so later submissions do not borrow Python storage.
)doc")
      .def_prop_ro("options", &catalyst::Context::options,
                   "Compiler options of this device.")
      .def("compile", &compileCircuit, "tape"_a, "wires"_a,
           nb::sig("def compile(self, tape: pennylane.tape.QuantumScript | "
                   "pennylane2.core.qscript.QuantumScript, "
                   "wires: collections.abc.Sequence[collections.abc.Hashable]"
                   ") -> mqt.core.mlir.CompiledProgram | None"),
           R"doc(Compile a preprocessed tape for this context's target.

Args:
    tape: Tape with supported gates and measurement conditions.
    wires: Program wires in output order; touched wires are measured.

Returns:
    The compiled program, or None if no operation touches a wire.
)doc")
      .def(
          "tape_batch",
          [](catalyst::Context& context, const nb::iterable& copies,
             size_t retries) {
            llvm::SmallVector<const mlir::CompiledProgram*> programs;
            llvm::SmallVector<size_t> shots;
            nb::list owners;
            for (const auto copy : copies) {
              const auto [program, count] =
                  nb::cast<std::pair<nb::object, size_t>>(copy);
              if (program.is_none()) {
                programs.push_back(nullptr);
              } else {
                programs.push_back(
                    &nb::cast<const mlir::CompiledProgram&>(program));
                owners.append(program);
              }
              shots.push_back(count);
            }
            const auto seed = context.reserveSeeds(programs.size());
            auto batch = nb::cast([&] {
              const nb::gil_scoped_release release;
              return unwrap(context.batch(programs, shots, seed, retries));
            }());
            nb::keep_alive_obj(batch, owners);
            return batch;
          },
          "copies"_a, nb::kw_only(), "max_retries"_a = 0,
          nb::keep_alive<0, 1>(),
          nb::sig("def tape_batch(self, copies: collections.abc.Iterable["
                  "tuple[mqt.core.mlir.CompiledProgram | None, int]], *, "
                  "max_retries: int = 0) -> mqt.core.qdmi.Batch"),
          R"doc(Prepare one batch in tape and shot-vector order.

Args:
    copies: Program and shot count for each copy. Use None when the
        measurement is known locally. Such copies retain their result
        positions and seed offsets without occupying a device job.
    max_retries: Maximum automatic replacements per failed copy.
)doc")
      .def_prop_ro(
          "id", &catalyst::Context::id,
          "Identifier used by Catalyst to retrieve this retained context.");

  pennylane.def(
      "samples",
      [](const qdmi::Job& job, size_t numWires, size_t shots,
         size_t programIndex, const std::optional<mlir::ResultLayout>& layout) {
        auto samples = [&] {
          const nb::gil_scoped_release release;
          return runtime::decodeSamples(job, numWires, shots, programIndex,
                                        layout);
        }();
        auto* const data = samples.data();
        return ownedArray<Samples>(std::move(samples), data, {shots, numWires});
      },
      "job"_a, "num_wires"_a, "shots"_a, "program_index"_a = 0,
      "result_layout"_a = nb::none(),
      R"doc(Return a shot-by-wire NumPy array in program wire order.

Args:
    job: Completed provider job whose results are read.
    num_wires: Number of logical output columns after layout projection.
    shots: Positive expected number of rows.
    program_index: Program within a multi-program job.
    result_layout: Projection from provider output to program wires.

Returns:
    A contiguous int8 array that owns its storage independently of the job.
    Ordered SHOTS are preferred; unavailable or empty shots fall back to
    histogram expansion, which preserves frequencies but has no shot order.
    Malformed results fail validation without fallback.
)doc");
}
} // namespace mqt::bindings::pennylane

// Catalyst loads its device factory from the existing Python extension.
extern "C" NB_EXPORT Catalyst::Runtime::QuantumDevice*
MQTQDMIFactory(const char* kwargs) { // NOLINT(readability-identifier-naming)
  return mqt::catalyst::createDevice(kwargs);
}
