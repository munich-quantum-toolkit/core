/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "QDMIRuntime.h"

#include "qdmi/Parameters.hpp"

#include "Array.hpp"
#include "QDMIContext.h"
#include "QDMIReadout.h"
#include "Result.hpp"

#include "nanobind/stl/map.h"
#include "nanobind/stl/optional.h"
#include "nanobind/stl/shared_ptr.h"
#include "nanobind/stl/string.h"
#include "nanobind/stl/string_view.h"
#include "nanobind/stl/variant.h"
#include "nanobind/stl/vector.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::bindings {
namespace nb = nanobind;

void registerQDMIRuntime(nb::module_& module) {
  using namespace nb::literals;
  auto runtimeModule =
      module.def_submodule("_qdmi", "Shared native QDMI execution support.");
  nb::class_<runtime::Readout>(
      runtimeModule, "Readout",
      "Logical outcomes of a completed QDMI job, with bit zero on the left.")
      .def(nb::new_([](const qdmi::Job& job, size_t width, size_t shots,
                       size_t programIndex,
                       const std::optional<mlir::ResultLayout>& layout) {
             const nb::gil_scoped_release release;
             return runtime::readout(job, width, shots, programIndex, layout,
                                     false);
           }),
           "job"_a, "result_width"_a, "shots"_a, "program_index"_a = 0,
           "result_layout"_a = nb::none())
      .def(
          "counts",
          [](const runtime::Readout& result) {
            return std::map<std::string_view, size_t>(result.outcomes.begin(),
                                                      result.outcomes.end());
          },
          nb::call_guard<nb::gil_scoped_release>(),
          "Return counts for all output bits.")
      .def(
          "counts",
          [](const runtime::Readout& result, const std::vector<size_t>& bits) {
            const nb::gil_scoped_release release;
            return runtime::marginalCounts(result, bits);
          },
          "bits"_a, "Return counts in the requested bit order.")
      .def(
          "probabilities",
          [](const runtime::Readout& result, const std::vector<size_t>& bits) {
            return ownedArray([&] {
              const nb::gil_scoped_release release;
              return runtime::marginalProbabilities(result, bits);
            }());
          },
          "bits"_a, "Return probabilities in the requested bit order.");
  nb::class_<runtime::Context>(runtimeModule, "Context",
                               "Retain a QDMI device and target snapshot.")
      .def(nb::new_([](qdmi::Device device,
                       std::optional<QDMI_Program_Format> programFormat,
                       std::optional<std::string> reservationId,
                       const std::optional<JobParameterMap>& customParameters) {
             auto parameters =
                 toJobParameters(customParameters, std::move(reservationId));
             const nb::gil_scoped_release release;
             auto environment = unwrap(
                 mlir::targetEnvironmentFromDevice(device, programFormat));
             return std::make_shared<runtime::Context>(std::move(device),
                                                       std::move(environment),
                                                       std::move(parameters));
           }),
           "device"_a, nb::kw_only(), "program_format"_a = nb::none(),
           "reservation_id"_a = nb::none(),
           "custom_parameters"_a.noconvert() = nb::none(),
           "Create an execution context from an open device with optional "
           "default job parameters.")
      .def(
          "with_parameters",
          [](const runtime::Context& context,
             const std::optional<JobParameterMap>& parameters,
             std::optional<std::string> reservationId) {
            return std::make_shared<runtime::Context>(
                context, toJobParameters(parameters, std::move(reservationId)));
          },
          "custom_parameters"_a.noconvert(), nb::kw_only(),
          "reservation_id"_a = nb::none(),
          "Reuse the device and target snapshot with new job parameters.")
      .def_prop_ro(
          "environment", &runtime::Context::environment,
          "Target environment used to compile programs for this context.")
      .def("suggest_batch_size",
           bindResult(&runtime::Context::suggestBatchSize), "limit"_a,
           "shots"_a, nb::kw_only(), "seed"_a = nb::none(),
           nb::call_guard<nb::gil_scoped_release>(),
           "Probe a batch size up to limit for this format and shot count "
           "without submitting.")
      .def(
          "batch",
          [](const runtime::Context& context, const nb::tuple& programs,
             const std::variant<size_t, std::vector<size_t>>& shots,
             std::optional<uint32_t> seed, size_t retries) {
            if (const auto* counts = std::get_if<std::vector<size_t>>(&shots);
                counts && counts->size() != programs.size()) {
              throw nb::value_error("Expected one shot count per program");
            }
            llvm::SmallVector<const mlir::CompiledProgram*> inputs;
            inputs.reserve(programs.size());
            for (const auto program : programs) {
              if (!nb::isinstance<mlir::CompiledProgram>(program)) {
                throw nb::type_error("Expected a compiled program");
              }
              inputs.push_back(nb::inst_ptr<mlir::CompiledProgram>(program));
            }
            const nb::gil_scoped_release release;
            return std::visit(
                [&](const auto& counts) {
                  return unwrap(context.batch(
                      inputs, llvm::ArrayRef<size_t>(counts), seed, retries));
                },
                shots);
          },
          "programs"_a, "shots"_a, nb::kw_only(), "seed"_a = nb::none(),
          "max_retries"_a = 0, nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>(),
          nb::sig("def batch(self, programs: "
                  "tuple[mqt.core.mlir.CompiledProgram, ...], "
                  "shots: int | collections.abc.Sequence[int], *, seed: int | "
                  "None = None, max_retries: int = 0) -> mqt.core.qdmi.Batch"),
          R"doc(Prepare an unsubmitted native batch and retain its payloads.

Args:
    programs: Immutable tuple of compiled programs retained for retries.
    shots: A common shot count or one count per input.
    seed: Base seed, offset by the original input index on every submission.
    max_retries: Maximum automatic replacements per failed input.
)doc");
}

} // namespace mqt::bindings
