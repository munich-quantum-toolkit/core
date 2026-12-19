/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/JSON.hpp"
#include "bench/WState.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"

#include <cstddef>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerWState(const nb::module_& m) {
  nb::class_<bench::WStateOptions>(m, "Options",
                                   "Parameters for W-state preparation.")
      .def(nb::init<size_t>(), nb::kw_only(), "qubits"_a)
      .def_ro("qubits", &bench::WStateOptions::qubits, "The number of qubits.");

  auto wState = nb::class_<bench::WState>(
      m, "WState", "A validated W-state preparation benchmark.");
  registerBenchmarkAPI(wState);
  registerBenchmarkIO(wState, &bench::wStateFromInstanceSpecificationJSON,
                      &bench::wStateFromManifestJSON);
}

} // namespace mqt
