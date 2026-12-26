/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/CostEvaluation.hpp"
#include "bench/Evaluation.hpp"
#include "bench/JSON.hpp"
#include "mqt/bench/Generate.h"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h" // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"   // NOLINT(misc-include-cleaner)
#include "nanobind/stl/variant.h"  // NOLINT(misc-include-cleaner)

#include "mlir/Support/LogicalResult.h"

#include <string_view>

namespace mqt {

namespace nb = nanobind;

void registerHopping(const nb::module_& m);
void registerMaxCut(const nb::module_& m);
void registerRouting(const nb::module_& m);

namespace {

template <class Benchmark>
void registerBenchmarkIO(nb::class_<Benchmark> benchmark) {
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
      .def_prop_ro(
          "instance_specification_json",
          [](const Benchmark& value) {
            return bench::toInstanceSpecificationJSON(value);
          },
          "The canonical instance specification JSON.")
      .def_prop_ro(
          "manifest_json",
          [](const Benchmark& value) { return bench::toManifestJSON(value); },
          "The canonical manifest JSON.")
      .def_prop_ro(
          "case_id",
          [](const Benchmark& value) { return bench::caseId(value); },
          "The stable semantic case ID.");
}

} // namespace

// NOLINTNEXTLINE(misc-use-internal-linkage): module entry point.
void registerBench(nb::module_& m) {
  using namespace nb::literals;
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

  nb::enum_<bench::CostMetric>(
      m, "CostMetric", "The objective minimized by a compiler benchmark.")
      .value("INSERTED_SWAPS", bench::CostMetric::InsertedSwaps)
      .value("NATIVE_CX", bench::CostMetric::NativeCXCount);
  nb::class_<bench::CostReference>(
      m, "CostReference", "An exact minimum under the benchmark's cost model.")
      .def_ro("metric", &bench::CostReference::metric,
              "The cost being minimized.")
      .def_ro("minimum", &bench::CostReference::minimum,
              "The minimum achievable cost.");
  nb::class_<bench::CostEvaluation>(
      m, "CostEvaluation", "A comparison with an exact cost reference.")
      .def_ro("excess", &bench::CostEvaluation::excess,
              "The observed cost minus the minimum.")
      .def_ro("fraction_closed", &bench::CostEvaluation::fractionClosed,
              R"pb(The fraction of the baseline gap closed.

Negative values indicate regressions. The fraction is None if the baseline
is absent or already optimal.)pb");

#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  registerBenchmarkIO(register##TYPE(m));
#include "bench/BenchmarkFamilies.inc"

  m.def(
      "from_instance_specification_json",
      [](std::string_view json, std::string_view source) {
        return unwrapBenchmark(
                   bench::parseInstanceSpecificationJSON(json, source))
            .instance;
      },
      "json"_a, nb::kw_only(), "source"_a = "<instance-specification>",
      "Parse a strict benchmark instance specification.");
  m.def(
      "from_manifest_json",
      [](std::string_view json, std::string_view source) {
        return unwrapBenchmark(bench::parseManifestJSON(json, source)).instance;
      },
      "json"_a, nb::kw_only(), "source"_a = "<manifest>",
      "Parse a strict benchmark manifest.");

  registerHopping(
      m.def_submodule("hopping", "Jordan-Wigner hopping benchmarks."));
  registerMaxCut(m.def_submodule(
      "maxcut", "Compilation benchmarks for MaxCut on a tree."));
  registerRouting(
      m.def_submodule("routing", "Routing benchmarks and reference routes."));
}

} // namespace mqt
