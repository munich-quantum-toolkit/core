/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/BV.hpp"
#include "bench/DJ.hpp"
#include "bench/GHZ.hpp"
#include "bench/Grover.hpp"
#include "bench/GroverWeakMeasurement.hpp"
#include "bench/MagicStateDistillation.hpp"
#include "bench/RepeatUntilSuccess.hpp"
#include "bench/Simon.hpp"
#include "bench/Teleportation.hpp"
#include "bench/WState.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/map.h"         // NOLINT(misc-include-cleaner)
#include "nanobind/stl/optional.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"      // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string_view.h" // NOLINT(misc-include-cleaner)

#include <cstddef>
#include <optional>
#include <string>

namespace mqt {
namespace nb = nanobind;
using namespace nb::literals;

nb::class_<bench::BV> registerBV(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "bv", "Bernstein--Vazirani benchmark instances and options.");
  nb::enum_<bench::BVMethod>(
      m, "Method", "Static allocation or dynamic measurement and qubit reuse.")
      .value("STATIC", bench::BVMethod::Static)
      .value("DYNAMIC", bench::BVMethod::Dynamic);

  nb::class_<bench::BVOptions>(
      m, "Options", "Parameters for a Bernstein--Vazirani benchmark.")
      .def(nb::init<std::string, bench::BVMethod>(), nb::kw_only(),
           "hidden_bitstring"_a, "method"_a = bench::BVMethod::Static)
      .def_ro("hidden_bitstring", &bench::BVOptions::hiddenBitstring,
              "The big-endian hidden bitstring.")
      .def_ro("method", &bench::BVOptions::method, "The circuit method.");

  auto bv = nb::class_<bench::BV>(m, "BV",
                                  "A validated Bernstein--Vazirani benchmark.");
  registerBenchmarkAPI(bv);
  return bv;
}

nb::class_<bench::DJ> registerDJ(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "dj", "Deutsch--Jozsa benchmark instances and options.");
  nb::class_<bench::DJOptions>(m, "Options",
                               "Parameters for the Deutsch--Jozsa algorithm.")
      .def(nb::init<std::string, bool>(), nb::kw_only(), "mask"_a,
           "offset"_a = false)
      .def_ro("mask", &bench::DJOptions::mask,
              "The big-endian bit mask selecting which input bits contribute "
              "to parity.")
      .def_ro("offset", &bench::DJOptions::offset,
              "Whether the oracle inverts the parity bit.");

  auto dj = nb::class_<bench::DJ>(
      m, "DJ", R"pb(Run the Deutsch--Jozsa algorithm with an affine oracle.

An all-zero mask gives a constant oracle. Every other mask gives a
balanced oracle. The ideal output is the mask for either offset.)pb");
  registerBenchmarkAPI(dj);
  return dj;
}

nb::class_<bench::GHZ> registerGHZ(nb::module_& parent) {
  const auto m =
      parent.def_submodule("ghz", "GHZ benchmark instances and options.");
  nb::enum_<bench::GHZTopology>(m, "Topology",
                                "Entangling topology for GHZ preparation.")
      .value("LINEAR", bench::GHZTopology::Linear)
      .value("STAR", bench::GHZTopology::Star)
      .value("MEASUREMENT_BASED", bench::GHZTopology::MeasurementBased);
  nb::enum_<bench::GHZBasis>(m, "Basis",
                             "Measurement basis for GHZ verification.")
      .value("Z", bench::GHZBasis::Z)
      .value("X", bench::GHZBasis::X);

  nb::class_<bench::GHZOptions>(m, "Options", "Parameters for a GHZ benchmark.")
      .def(nb::init<size_t, bench::GHZTopology, bench::GHZBasis>(),
           nb::kw_only(), "qubits"_a, "topology"_a = bench::GHZTopology::Linear,
           "basis"_a = bench::GHZBasis::Z)
      .def_ro("qubits", &bench::GHZOptions::qubits, "The number of qubits.")
      .def_ro("topology", &bench::GHZOptions::topology,
              "The entangling topology.")
      .def_ro("basis", &bench::GHZOptions::basis, "The measurement basis.");

  auto ghz = nb::class_<bench::GHZ>(m, "GHZ", "A validated GHZ benchmark.");
  registerBenchmarkAPI(ghz);
  return ghz;
}

nb::class_<bench::Grover> registerGrover(nb::module_& parent) {
  const auto m =
      parent.def_submodule("grover", "Grover benchmark instances and options.");
  nb::class_<bench::GroverOptions>(m, "Options",
                                   "Parameters for a Grover benchmark.")
      .def(nb::init<std::string, std::optional<size_t>>(), nb::kw_only(),
           "marked_bitstring"_a, "iterations"_a = nb::none())
      .def_ro("marked_bitstring", &bench::GroverOptions::markedBitstring,
              "The big-endian marked outcome.")
      .def_ro("iterations", &bench::GroverOptions::iterations,
              "The iteration count, or ``None`` for automatic selection.");

  auto grover = nb::class_<bench::Grover>(
      m, "Grover", "A validated single-solution Grover benchmark.");
  registerBenchmarkAPI(grover);
  grover.def_prop_ro("qubits", &bench::Grover::qubits,
                     "The number of search qubits.");
  return grover;
}

nb::class_<bench::GroverWeakMeasurement>
registerGroverWeakMeasurement(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "grover_weak_measurement",
      "Weak-measurement Grover benchmark instances and options.");
  nb::class_<bench::GroverWeakMeasurementOptions>(
      m, "Options", "Parameters for a weak-measurement Grover benchmark.")
      .def(nb::init<std::string, std::optional<double>>(), nb::kw_only(),
           "marked_bitstring"_a, "measurement_strength"_a = nb::none())
      .def_ro("marked_bitstring",
              &bench::GroverWeakMeasurementOptions::markedBitstring,
              "The big-endian marked outcome with 2 through 2044 bits.")
      .def_ro(
          "measurement_strength",
          &bench::GroverWeakMeasurementOptions::measurementStrength,
          R"pb(The finite strength :math:`0<\kappa\leq 2^{-n/2}`, or ``None`` for the upper bound.)pb");

  auto grover = nb::class_<bench::GroverWeakMeasurement>(
      m, "Grover",
      R"pb(A validated weak-measurement Grover benchmark.

The benchmark prepares a uniform state and applies one Grover iteration before
each :math:`\kappa`-measurement. The measurement computes the predicate with
:math:`O_\chi`, applies the controlled :math:`R_\kappa` rotation, uncomputes
:math:`O_\chi`, and measures the probe. An outcome of :math:`0` continues the
loop; :math:`1` exits with the marked state.

By default, the measurement strength is :math:`\kappa=2^{-n/2}` for :math:`n`
search qubits. The accepted range :math:`0<\kappa\leq 2^{-n/2}` follows the
paper's robustness bound.)pb");
  registerBenchmarkAPI(grover);
  grover.def_prop_ro("qubits", &bench::GroverWeakMeasurement::qubits,
                     "The number of search qubits.");
  return grover;
}

nb::class_<bench::MagicStateDistillation>
registerMagicStateDistillation(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "magic_state_distillation",
      "Magic-state distillation benchmark instances and options.");
  nb::class_<bench::MagicStateDistillationOptions>(
      m, "Options",
      "Parameters for concatenated 15-to-1 magic-state distillation.")
      .def(nb::init<size_t>(), nb::kw_only(), "levels"_a = 1)
      .def_ro("levels", &bench::MagicStateDistillationOptions::levels,
              R"pb(Positive number of concatenated levels.

The qubit count (five per level) must fit signed 64-bit circuit dimensions.)pb");
  auto magicStateDistillation = nb::class_<bench::MagicStateDistillation>(
      m, "MagicStateDistillation",
      R"pb(A concatenated 15-to-1 magic-state distillation benchmark.

Each block uses Litinski's five-qubit 15-to-1 circuit. The first level uses
ideal :math:`\pi/8` Pauli rotations; later levels implement these rotations
with the preceding level's retained :math:`T^\dagger|+\rangle` states.
The circuit uses ``5 * levels`` qubits and executes ``15**levels`` leaf
rotations per shot. Backend and resource limits apply.

Bit 1 flags any rejected block; bit 0 checks the retained root state against
:math:`T^\dagger|+\rangle`. Ideal output is ``00``. All blocks execute once,
regardless of rejection. The benchmark models ideal logical circuits without
input noise, physical error correction, or retries.)pb");
  registerBenchmarkAPI(magicStateDistillation,
                       "options"_a = bench::MagicStateDistillationOptions{});
  return magicStateDistillation;
}

nb::class_<bench::RepeatUntilSuccess>
registerRepeatUntilSuccess(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "repeat_until_success", "Repeat-until-success benchmark instance.");
  nb::class_<bench::RepeatUntilSuccessOptions>(
      m, "Options",
      "Parameters for a Pauli-string repeat-until-success benchmark.")
      .def(nb::init<size_t>(), nb::kw_only(), "data_qubits"_a = 1)
      .def_ro("data_qubits", &bench::RepeatUntilSuccessOptions::dataQubits,
              "The number of data qubits, excluding the ancilla.");
  auto repeatUntilSuccess = nb::class_<bench::RepeatUntilSuccess>(
      m, "RepeatUntilSuccess",
      R"pb(A validated Pauli-string repeat-until-success benchmark.

The circuit applies :math:`(I + i\sqrt{2}X^{\otimes n}) / \sqrt{3}`. Each
attempt measures an ancilla prepared from :math:`|0\rangle` and retries on
failure. After success, return the parity of a
:math:`Y \otimes X^{\otimes(n-1)}` measurement on the data qubits.)pb");
  registerBenchmarkAPI(repeatUntilSuccess,
                       "options"_a = bench::RepeatUntilSuccessOptions{});
  return repeatUntilSuccess;
}

nb::class_<bench::Simon> registerSimon(nb::module_& parent) {
  const auto m =
      parent.def_submodule("simon", "Simon benchmark instances and options.");
  nb::class_<bench::SimonOptions>(m, "Options",
                                  "Parameters for Simon's algorithm.")
      .def(nb::init<std::string>(), nb::kw_only(), "hidden_bitstring"_a)
      .def_ro("hidden_bitstring", &bench::SimonOptions::hiddenBitstring,
              "The nonzero big-endian hidden bitstring.");

  auto simon = nb::class_<bench::Simon>(
      m, "Simon", R"pb(Run Simon's algorithm for a hidden bitstring.

Ideal outcomes are uniform over bitstrings whose dot product with the
hidden bitstring is zero modulo two.)pb");
  registerBenchmarkAPI(simon);
  return simon;
}

nb::class_<bench::Teleportation> registerTeleportation(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "teleportation", "Quantum teleportation benchmark instance.");
  auto teleportation = nb::class_<bench::Teleportation>(
      m, "Teleportation",
      R"pb(A validated quantum teleportation benchmark.

The circuit teleports the fixed :math:`|+\rangle` state and measures Bob's qubit
in the :math:`X` basis. The one-bit result is zero on success; Alice's
measurements stay internal.)pb");
  teleportation.def(nb::init<>())
      .def_prop_ro("output", &bench::Teleportation::output,
                   nb::rv_policy::reference_internal,
                   "The logical output register.")
      .def("probability", benchmarkOutcome(&bench::Teleportation::probability),
           "outcome"_a, "Return the ideal probability of an outcome.")
      .def("evaluate", benchmarkMethod(&bench::Teleportation::evaluate),
           "counts"_a, "Compare sampled counts with the ideal distribution.");
  return teleportation;
}

nb::class_<bench::WState> registerWState(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "w_state", "W-state benchmark instances and options.");
  nb::class_<bench::WStateOptions>(m, "Options",
                                   "Parameters for W-state preparation.")
      .def(nb::init<size_t>(), nb::kw_only(), "qubits"_a)
      .def_ro("qubits", &bench::WStateOptions::qubits, "The number of qubits.");

  auto wState = nb::class_<bench::WState>(
      m, "WState", "A validated W-state preparation benchmark.");
  registerBenchmarkAPI(wState);
  return wState;
}

} // namespace mqt
