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
#include "mqt/Compiler/Target.h"
#include "mqt/bench/Generate.h"
#include "mqt/bench/Hopping.h"
#include "mqt/bench/MaxCut.h"
#include "mqt/bench/Routing.h"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h" // NOLINT(misc-include-cleaner)
#include "nanobind/stl/pair.h"     // NOLINT(misc-include-cleaner)
#include "nanobind/stl/tuple.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/vector.h"   // NOLINT(misc-include-cleaner)

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

namespace {

template <class Benchmark>
void registerCompilerBenchmarkAPI(nb::class_<Benchmark> benchmark) {
  registerBenchmarkGeneration(
      benchmark, "Return a fresh input program without measurements.");
  benchmark
      .def_prop_ro("reference", &Benchmark::reference,
                   "The objective and its exact minimum.")
      .def(
          "evaluate",
          [](const Benchmark& instance, size_t cost,
             std::optional<size_t> baseline) {
            return unwrapBenchmark(
                instance.reference().evaluate(cost, baseline));
          },
          "cost"_a, nb::kw_only(), "baseline"_a = nb::none(),
          R"pb(Score a verified count against the exact minimum.

Pass nonnegative counts for the same instance and metric. Check equivalence
and target legality first.

Raises:
    TypeError: If a count is negative or too large to represent.
    ValueError: If a nonnegative count is below the minimum.
)pb");
}

using Edge = mlir::CompilerTarget::Coupling;

template <class Benchmark, class... Args>
auto benchmarkInitFromEdges(
    llvm::Expected<Benchmark> (*create)(llvm::ArrayRef<Edge>, Args...)) {
  return [init = benchmarkInit(create)](
             Benchmark* self, const std::vector<Edge>& edges, Args... args) {
    init(self, edges, args...);
  };
}

template <class Benchmark>
void registerCXBenchmarkAPI(nb::class_<Benchmark>& benchmark) {
  benchmark
      .def_prop_ro(
          "target", &Benchmark::target,
          "The tree target with local operations and bidirectional CX.")
      .def_prop_ro("seed", &Benchmark::seed, "The generation seed.")
      .def_prop_ro("initial_layout", &Benchmark::initialLayout,
                   "The site of each program qubit in the reference circuit.")
      .def_prop_ro("angle", &Benchmark::angle,
                   "The interaction angle in radians.")
      .def(
          "generate_reference",
          [](const Benchmark& instance) {
            return bench::generateReference(instance);
          },
          nb::sig("def generate_reference(self) -> mqt.core.mlir.QCProgram"),
          "Return an equivalent program attaining the minimum with "
          "``initial_layout``.");
}

nb::class_<bench::Hopping> registerHopping(nb::module_& parent) {
  const auto m =
      parent.def_submodule("hopping", "Jordan-Wigner hopping benchmarks.");
  using Method = bench::HoppingMethod;
  nb::enum_<Method>(m, "Method",
                    "How to implement the two commuting Pauli rotations.")
      .value("GROUPED", Method::Grouped, "Share the parity computation.")
      .value("SEPARATE", Method::Separate,
             "Compute each Pauli rotation independently.");
  auto benchmark = nb::class_<bench::Hopping>(
      m, "Hopping",
      R"pb(A fermionic hopping evolution in the Jordan-Wigner encoding.

Args:
    edges: Undirected tree edges on sites zero through ``len(edges)``.
    seed: Seed for the permutation and hopping angle.
    method: Whether to share the parity computation between Pauli rotations.

Raises:
    ValueError: If the edges do not form a tree on at least two sites.
)pb");
  benchmark
      .def("__init__", benchmarkInitFromEdges(&bench::Hopping::create),
           "edges"_a, nb::kw_only(), "seed"_a = 10,
           "method"_a = Method::Grouped)
      .def_prop_ro(
          "method", &bench::Hopping::method,
          "Whether the two Pauli rotations share their parity computation.");
  registerCXBenchmarkAPI(benchmark);
  return benchmark;
}

nb::class_<bench::MaxCut> registerMaxCut(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "max_cut", "Compilation benchmarks for MaxCut on a tree.");
  auto benchmark = nb::class_<bench::MaxCut>(
      m, "MaxCut",
      R"pb(One QAOA layer for MaxCut on the target tree.

Args:
    edges: Undirected tree edges on sites zero through ``len(edges)``.
    seed: Seed for the permutation, edge order and cost angle.

Raises:
    ValueError: If the edges do not form a tree on at least two sites.
)pb");
  benchmark.def("__init__", benchmarkInitFromEdges(&bench::MaxCut::create),
                "edges"_a, nb::kw_only(), "seed"_a = 10);
  registerCXBenchmarkAPI(benchmark);
  return benchmark;
}

nb::class_<bench::RoutingBenchmark> registerRouting(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "routing", "Routing benchmarks and reference routes.");
  using bench::RoutingBenchmark;
  auto benchmark = nb::class_<RoutingBenchmark>(
      m, "Routing",
      R"pb(A circuit with a known minimum number of inserted SWAPs.

The reference preserves all gates and their order on each wire. Initial and
final layouts are free. Only adjacent SWAPs can change the layout. Synthesis
can change the circuit, so the bound does not apply to the compiled gates.

Args:
    target: Device with a common native synthesis basis and an entangler.
    depth: Positive source depth with unit gate durations.
    seed: Seed for the layout, gates and angles.
    swaps: Minimum number of inserted SWAPs. A positive value requires a
        triangle-free placement graph and at least six layers per SWAP.

Raises:
    ValueError: If the device or parameters cannot realize the requested case.
)pb");
  benchmark
      .def("__init__", benchmarkInit(&bench::generateRoutingBenchmark),
           "target"_a, "depth"_a, nb::kw_only(), "seed"_a = 10, "swaps"_a = 0,
           nb::sig("def __init__(self, target: mqt.core.mlir.CompilerTarget, "
                   "depth: int, *, seed: int = 10, swaps: int = 0) -> None"))
      .def_ro("target", &RoutingBenchmark::target,
              "The device supplied for compilation.")
      .def_ro("depth", &RoutingBenchmark::depth,
              "The unit-gate depth before routing.")
      .def_ro("seed", &RoutingBenchmark::seed, "The generation seed.")
      .def_ro("initial_layout", &RoutingBenchmark::initialLayout,
              "The initial site ID of each program qubit in register order.")
      .def_ro("swaps", &RoutingBenchmark::swaps,
              "Exchanges as (number of preceding source gates, site, site).");
  return benchmark;
}

} // namespace

void registerCompilationBenchmarks(nb::module_& m) {
  nb::enum_<bench::CostMetric>(
      m, "CostMetric", "The objective minimized by a compiler benchmark.")
      .value("INSERTED_SWAPS", bench::CostMetric::InsertedSwaps)
      .value("NATIVE_CX_COUNT", bench::CostMetric::NativeCXCount);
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

Negative values indicate regressions. The fraction is ``None`` if the baseline
is absent or already optimal.)pb");

  registerCompilerBenchmarkAPI(registerHopping(m));
  registerCompilerBenchmarkAPI(registerMaxCut(m));
  registerCompilerBenchmarkAPI(registerRouting(m));
}

} // namespace mqt
