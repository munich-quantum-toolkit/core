/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Programs.h"
#include "mqt/bench/Generate.h"
#include "mqt/bench/Routing.h"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/tuple.h"  // NOLINT(misc-include-cleaner)
#include "nanobind/stl/vector.h" // NOLINT(misc-include-cleaner)

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerRouting(const nb::module_& m) {
  using Routing = bench::RoutingBenchmark;
  auto routing = nb::class_<Routing>(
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
  registerCostEvaluation(routing);
  routing
      .def("__init__", benchmarkInit(&bench::generateRoutingBenchmark),
           "target"_a, "depth"_a, nb::kw_only(), "seed"_a = 10, "swaps"_a = 0,
           nb::sig("def __init__(self, target: mqt.core.mlir.CompilerTarget, "
                   "depth: int, *, seed: int = 10, swaps: int = 0) -> None"))
      .def_ro("target", &Routing::target,
              "The device supplied for compilation.")
      .def_ro("depth", &Routing::depth, "The unit-gate depth before routing.")
      .def_ro("seed", &Routing::seed, "The generation seed.")
      .def_ro("initial_layout", &Routing::initialLayout,
              "The initial site ID of each program qubit in register order.")
      .def_ro("swaps", &Routing::swaps,
              "Exchanges as (number of preceding source gates, site, site).")
      .def(
          "generate",
          [](const Routing& instance) { return bench::generate(instance); },
          nb::sig("def generate(self) -> mqt.core.mlir.QCProgram"),
          "Return a fresh unmeasured program without the reference route.");
}

} // namespace mqt
