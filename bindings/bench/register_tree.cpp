/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"
#include "mqt/bench/Generate.h"
#include "mqt/bench/Hopping.h"
#include "mqt/bench/MaxCut.h"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/pair.h"   // NOLINT(misc-include-cleaner)
#include "nanobind/stl/vector.h" // NOLINT(misc-include-cleaner)

#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/Error.h"

#include <vector>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

namespace {
using Edge = mlir::CompilerTarget::Coupling;

template <class Benchmark, class... Args>
auto treeInit(llvm::Expected<Benchmark> (*create)(llvm::ArrayRef<Edge>,
                                                  Args...)) {
  return [init = benchmarkInit(create)](
             Benchmark* self, const std::vector<Edge>& edges, Args... args) {
    init(self, edges, args...);
  };
}

template <class Benchmark>
void registerTreePrograms(nb::class_<Benchmark>& benchmark) {
  registerCostEvaluation(benchmark);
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
          "generate",
          [](const Benchmark& instance) { return bench::generate(instance); },
          nb::sig("def generate(self) -> mqt.core.mlir.QCProgram"),
          "Return a fresh unmeasured program without a placement.")
      .def(
          "generate_reference",
          [](const Benchmark& instance) {
            return bench::generateReference(instance);
          },
          nb::sig("def generate_reference(self) -> mqt.core.mlir.QCProgram"),
          "Return an equivalent program attaining the minimum with "
          "initial_layout.");
}
} // namespace

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerHopping(const nb::module_& m) {
  using Method = bench::HoppingMethod;
  nb::enum_<Method>(m, "Method",
                    "How to implement the two commuting Pauli rotations.")
      .value("GROUPED", Method::Grouped, "Share the parity computation.")
      .value("SEPARATE", Method::Separate,
             "Compute each Pauli rotation independently.");
  auto hop = nb::class_<bench::Hopping>(
      m, "Hopping",
      R"pb(A fermionic hopping evolution in the Jordan-Wigner encoding.

Args:
    edges: Undirected tree edges on sites zero through len(edges).
    seed: Seed for the permutation and hopping angle.
    method: Source decomposition of the same unitary.

Raises:
    ValueError: If the edges do not form a tree on at least two sites.
)pb");
  hop.def("__init__", treeInit(&bench::Hopping::create), "edges"_a,
          nb::kw_only(), "seed"_a = 10, "method"_a = Method::Grouped)
      .def_prop_ro("method", &bench::Hopping::method,
                   "The source decomposition.");
  registerTreePrograms(hop);
}

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerMaxCut(const nb::module_& m) {
  auto cut = nb::class_<bench::MaxCut>(
      m, "MaxCut",
      R"pb(One unmeasured QAOA layer for MaxCut on the target tree.

Args:
    edges: Undirected tree edges on sites zero through len(edges).
    seed: Seed for the permutation, edge order and cost angle.

Raises:
    ValueError: If the edges do not form a tree on at least two sites.
)pb");
  cut.def("__init__", treeInit(&bench::MaxCut::create), "edges"_a,
          nb::kw_only(), "seed"_a = 10);
  registerTreePrograms(cut);
}

} // namespace mqt
