/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Evaluation.hpp"
#include "bench/JSON.hpp"
#include "mqt/bench/Generate.h"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h" // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"   // NOLINT(misc-include-cleaner)

#include "mlir/Support/LogicalResult.h"

#include "llvm/Support/Error.h"

#include <string_view>

namespace mqt {

namespace nb = nanobind;

void registerRouting(const nb::module_& m);

namespace {

template <class Benchmark>
void registerBenchmarkIO(
    nb::class_<Benchmark> benchmark,
    llvm::Expected<Benchmark> (*fromInstanceSpecification)(std::string_view,
                                                           std::string_view),
    llvm::Expected<Benchmark> (*fromManifest)(std::string_view,
                                              std::string_view)) {
  using namespace nb::literals;

  benchmark
      .def(
          "generate",
          [](const Benchmark& value) {
            auto generated = bench::generate(value);
            if (mlir::failed(generated)) {
              throw nb::builtin_exception(nb::exception_type::runtime_error,
                                          "failed to generate benchmark");
            }
            return std::move(*generated);
          },
          nb::sig("def generate(self) -> mqt.core.mlir.QCProgram"),
          "Generate the benchmark as a QC program.")
      .def_prop_ro("instance_specification_json",
                   nb::overload_cast<const Benchmark&>(
                       &bench::toInstanceSpecificationJSON),
                   "The canonical instance specification JSON.")
      .def_prop_ro("manifest_json",
                   nb::overload_cast<const Benchmark&>(&bench::toManifestJSON),
                   "The canonical manifest JSON.")
      .def_prop_ro("case_id",
                   nb::overload_cast<const Benchmark&>(&bench::caseId),
                   "The stable semantic case ID.")
      .def_static(
          "from_instance_specification_json",
          [fromInstanceSpecification](std::string_view json,
                                      std::string_view source) {
            return unwrapBenchmark(fromInstanceSpecification(json, source));
          },
          "json"_a, nb::kw_only(), "source"_a = "<instance-specification>",
          "Parse a strict benchmark instance specification.")
      .def_static(
          "from_manifest_json",
          [fromManifest](std::string_view json, std::string_view source) {
            return unwrapBenchmark(fromManifest(json, source));
          },
          "json"_a, nb::kw_only(), "source"_a = "<manifest>",
          "Parse a strict benchmark manifest.");
}

} // namespace

// NOLINTNEXTLINE(misc-use-internal-linkage): module entry point.
void registerBench(nb::module_& m) {
  m.doc() = "Typed benchmark instances and references.";

  nb::class_<bench::Output>(m, "Output",
                            "One logical classical output register.")
      .def_ro("name", &bench::Output::name, "The register name.")
      .def_ro("width", &bench::Output::width,
              "The number of big-endian outcome bits.");

  nb::class_<bench::Evaluation>(
      m, "Evaluation", "The result of comparing counts with a reference.")
      .def_ro("shots", &bench::Evaluation::shots,
              "The number of evaluated shots.")
      .def_ro("total_variation_distance",
              &bench::Evaluation::totalVariationDistance,
              "The total variation distance from the ideal distribution.")
      .def_ro("squared_hellinger_fidelity",
              &bench::Evaluation::squaredHellingerFidelity,
              "The squared Hellinger fidelity with the ideal distribution.")
      .def_ro("success_probability", &bench::Evaluation::successProbability,
              "The observed success probability, when defined.");

#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  registerBenchmarkIO(register##TYPE(m),                                       \
                      &bench::STEM##FromInstanceSpecificationJSON,             \
                      &bench::STEM##FromManifestJSON);
#include "bench/BenchmarkFamilies.inc"

  registerRouting(
      m.def_submodule("routing", "Routing benchmarks and reference routes."));
}

} // namespace mqt
