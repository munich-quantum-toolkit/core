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
#include "bench/QFT.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"

#include <cstddef>

namespace mqt {

namespace nb = nanobind;
using namespace nb::literals;

// NOLINTNEXTLINE(misc-use-internal-linkage)
void registerQFT(const nb::module_& m) {
  nb::enum_<bench::QFTMethod>(
      m, "Method",
      "Full-register or semiclassical measurement-and-feed-forward method.")
      .value("STANDARD", bench::QFTMethod::Standard)
      .value("SEMICLASSICAL", bench::QFTMethod::Semiclassical);

  nb::class_<bench::QFTOptions>(m, "Options", "Parameters for a QFT benchmark.")
      .def(nb::init<size_t, size_t, bench::QFTMethod>(), nb::kw_only(),
           "qubits"_a, "period_exponent"_a,
           "method"_a = bench::QFTMethod::Standard)
      .def_ro("qubits", &bench::QFTOptions::qubits,
              "The transform width and number of output bits, independent of "
              "qubit reuse.")
      .def_ro("period_exponent", &bench::QFTOptions::periodExponent,
              R"pb(The exponent :math:`k` of the input period :math:`2^k`.)pb")
      .def_ro("method", &bench::QFTOptions::method, "The circuit method.");

  auto qft = nb::class_<bench::QFT>(m, "QFT", R"pb(A validated QFT benchmark.

The semiclassical method uses measurements and classical feedback in place of
controlled gates before readout. For this benchmark's input states, it also
prepares each input bit as needed and reuses one measured and reset qubit.
The standard method uses a full register. Both methods return the same number
of bits; qubit reuse is an implementation choice in addition to the
semiclassical transform.)pb");
  registerBenchmarkAPI(qft);
  registerBenchmarkIO(qft, &bench::qftFromInstanceSpecificationJSON,
                      &bench::qftFromManifestJSON);
}

} // namespace mqt
