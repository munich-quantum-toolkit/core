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
#include "bench/Multiplexer.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"

#include <cstddef>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerMultiplexer(const nb::module_& m) {
  nb::class_<bench::MultiplexerOptions>(
      m, "Options", "Parameters for a quantum multiplexer benchmark.")
      .def(nb::init<size_t>(), nb::kw_only(), "qubits"_a)
      .def_ro("qubits", &bench::MultiplexerOptions::qubits,
              "The total number of control and target qubits.");

  auto multiplexer = nb::class_<bench::Multiplexer>(
      m, "Multiplexer", "A validated quantum multiplexer benchmark.");
  registerBenchmarkAPI(multiplexer);
  registerBenchmarkIO(multiplexer,
                      &bench::multiplexerFromInstanceSpecificationJSON,
                      &bench::multiplexerFromManifestJSON);
}

} // namespace mqt
