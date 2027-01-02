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
#include "bench/BlockEncoding.hpp"
#include "bench/DJ.hpp"
#include "bench/GHZ.hpp"
#include "bench/Grover.hpp"
#include "bench/GroverWeakMeasurement.hpp"
#include "bench/LogicalStatePreparation.hpp"
#include "bench/MBQC.hpp"
#include "bench/MagicStateDistillation.hpp"
#include "bench/RepeatUntilSuccess.hpp"
#include "bench/Simon.hpp"
#include "bench/SyndromeMeasurementAndCorrection.hpp"
#include "bench/Teleportation.hpp"
#include "bench/ToffoliHeavy.hpp"
#include "bench/WState.hpp"
#include "bench/XAS.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/map.h"         // NOLINT(misc-include-cleaner)
#include "nanobind/stl/optional.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"      // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string_view.h" // NOLINT(misc-include-cleaner)

#include <optional>
#include <string>

namespace mqt {
namespace nb = nanobind;
using namespace nb::literals;

nb::class_<bench::BlockEncoding> registerBlockEncoding(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "block_encoding", "Block-encoding benchmark instances and options.");
  registerOptions<bench::BlockEncodingOptions>(
      m, "Parameters for one block-encoding benchmark instance.",
      {
          R"pb(Number of data qubits, excluding the ancilla.

Must be positive and fit a signed 64-bit circuit dimension.)pb",
      });
  auto blockEncoding = nb::class_<bench::BlockEncoding>(
      m, "BlockEncoding",
      R"pb(A validated block-encoding benchmark.

The circuit encodes :math:`(3I + X^{\otimes n}) / 4` with one ancilla.
The first bit is the ancilla outcome. Zero indicates success.
On outcome one, the circuit applies :math:`Z` to the first data qubit.
The second bit gives the :math:`X`-basis parity of the data qubits.)pb");
  registerBenchmarkAPI(blockEncoding,
                       "options"_a = bench::BlockEncodingOptions{});
  return blockEncoding;
}

nb::class_<bench::BV> registerBV(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "bv", "Bernstein--Vazirani benchmark instances and options.");
  registerEnum(m, "Method",
               "Static allocation or dynamic measurement and qubit reuse.",
               bench::BV_METHODS);

  registerOptions<bench::BVOptions>(
      m, "Parameters for a Bernstein--Vazirani benchmark.",
      {
          "The big-endian hidden bitstring.",
          "The circuit method.",
      });

  auto bv = nb::class_<bench::BV>(m, "BV",
                                  "A validated Bernstein--Vazirani benchmark.");
  registerBenchmarkAPI(bv);
  return bv;
}

nb::class_<bench::DJ> registerDJ(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "dj", "Deutsch--Jozsa benchmark instances and options.");
  registerOptions<bench::DJOptions>(
      m, "Parameters for the Deutsch--Jozsa algorithm.",
      {
          "The big-endian bit mask selecting which input bits contribute "
          "to parity.",
          "Whether the oracle inverts the parity bit.",
      });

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
  registerEnum(m, "Topology", "Entangling topology for GHZ preparation.",
               bench::GHZ_TOPOLOGIES);
  registerEnum(m, "Basis", "Measurement basis for GHZ verification.",
               bench::GHZ_BASES);

  registerOptions<bench::GHZOptions>(m, "Parameters for a GHZ benchmark.",
                                     {
                                         "The number of qubits.",
                                         "The entangling topology.",
                                         "The measurement basis.",
                                     });

  auto ghz = nb::class_<bench::GHZ>(m, "GHZ", "A validated GHZ benchmark.");
  registerBenchmarkAPI(ghz);
  return ghz;
}

nb::class_<bench::Grover> registerGrover(nb::module_& parent) {
  const auto m =
      parent.def_submodule("grover", "Grover benchmark instances and options.");
  registerOptions<bench::GroverOptions>(
      m, "Parameters for a Grover benchmark.",
      {
          "The big-endian marked outcome.",
          "The iteration count, or ``None`` for automatic selection.",
      });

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
each probe. Stop on detection or after ``max_probes`` attempts. The leading
result bit records detection and the remaining bits give the search word.
Success requires both detection and the marked word.

By default, the measurement strength is :math:`\kappa=2^{-n/2}` for :math:`n`
search qubits. The accepted range :math:`0<\kappa\leq 2^{-n/2}` follows the
paper's robustness bound.)pb");
  registerBenchmarkAPI(grover);
  grover.def_prop_ro("max_probes", &bench::GroverWeakMeasurement::maxProbes,
                     "The maximum number of probes before reporting a miss.");
  grover.def_prop_ro("qubits", &bench::GroverWeakMeasurement::qubits,
                     "The number of search qubits.");
  return grover;
}

nb::class_<bench::LogicalStatePreparation>
registerLogicalStatePreparation(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "logical_state_preparation",
      "Logical state preparation benchmark instances and options.");
  registerOptions<bench::LogicalStatePreparationOptions>(
      m, "Parameters for one logical state preparation benchmark instance.",
      {
          R"pb(Distance of the planar surface code.

Must be at least two. The data register must fit a signed 64-bit
circuit dimension.)pb",
          R"pb(Number of flagged X and Z verification rounds.

To enable verification, choose a code distance :math:`d \geq 3` and
specify at least :math:`\lfloor(d-1)/2\rfloor` rounds. Omit this option
for ideal preparation.)pb",
      });
  auto logicalStatePreparation = nb::class_<bench::LogicalStatePreparation>(
      m, "LogicalStatePreparation",
      R"pb(A validated logical state preparation benchmark.

The circuit prepares logical zero in a planar surface code. Bit zero
reports a failed check of the decoded state. With verification enabled,
bit one reports rejection before decoding.)pb");
  registerBenchmarkAPI(logicalStatePreparation,
                       "options"_a = bench::LogicalStatePreparationOptions{});
  return logicalStatePreparation;
}

nb::class_<bench::MagicStateDistillation>
registerMagicStateDistillation(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "magic_state_distillation",
      "Magic-state distillation benchmark instances and options.");
  registerOptions<bench::MagicStateDistillationOptions>(
      m, "Parameters for concatenated 15-to-1 magic-state distillation.",
      {
          R"pb(Positive number of concatenated levels.

The qubit count (five per level) must fit signed 64-bit circuit dimensions.)pb",
      });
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

nb::class_<bench::MBQC> registerMBQC(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "mbqc",
      "Measurement-based quantum computation benchmark instances and options.");
  registerOptions<bench::MBQCOptions>(
      m,
      "Parameters for one measurement-based quantum computation benchmark "
      "instance.",
      {
          R"pb(Number of qubits in the linear cluster.

Must be at least five and fit a signed 64-bit circuit dimension.)pb",
      });
  auto mbqc = nb::class_<bench::MBQC>(
      m, "MBQC",
      R"pb(A validated measurement-based quantum computation benchmark.

The first four measurements implement
:math:`R_X(\pi/6)R_Z(\pi/3)R_X(\pi/4)` on :math:`|+i\rangle`.
Each additional cluster qubit adds one :math:`H R_Z(\pi/4)` step.
The circuit corrects the final qubit and checks it against the target state.
The one-bit result is zero on success. Earlier outcomes stay internal.)pb");
  registerBenchmarkAPI(mbqc, "options"_a = bench::MBQCOptions{});
  return mbqc;
}

nb::class_<bench::RepeatUntilSuccess>
registerRepeatUntilSuccess(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "repeat_until_success", "Repeat-until-success benchmark instance.");
  registerOptions<bench::RepeatUntilSuccessOptions>(
      m, "Parameters for a Pauli-string repeat-until-success benchmark.",
      {
          "The number of data qubits, excluding the ancilla.",
      });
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
  registerOptions<bench::SimonOptions>(
      m, "Parameters for Simon's algorithm.",
      {
          "The nonzero big-endian hidden bitstring.",
      });

  auto simon = nb::class_<bench::Simon>(
      m, "Simon", R"pb(Run Simon's algorithm for a hidden bitstring.

Ideal outcomes are uniform over bitstrings whose dot product with the
hidden bitstring is zero modulo two.)pb");
  registerBenchmarkAPI(simon);
  return simon;
}

nb::class_<bench::SyndromeMeasurementAndCorrection>
registerSyndromeMeasurementAndCorrection(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "syndrome_measurement_and_correction",
      "Syndrome measurement and correction benchmark instances and options.");
  registerOptions<bench::SyndromeMeasurementAndCorrectionOptions>(
      m,
      "Parameters for one syndrome measurement and correction benchmark "
      "instance.",
      {
          R"pb(Number of data qubits in the repetition code.

Must be odd and at least three. The total qubit count (three times the
number of data qubits) must fit an unsigned 64-bit integer.)pb",
      });
  auto syndromeMeasurementAndCorrection =
      nb::class_<bench::SyndromeMeasurementAndCorrection>(
          m, "SyndromeMeasurementAndCorrection",
          R"pb(A validated syndrome measurement and correction benchmark.

The circuit encodes half of a Bell pair in a bit-flip repetition code.
It injects up to :math:`(n-1)/2` bit flips on :math:`n` data qubits and corrects
them using ideal measurements of adjacent :math:`ZZ` checks.
The one-bit result is zero if decoding restores the Bell pair and all
remaining data qubits return to zero.)pb");
  registerBenchmarkAPI(syndromeMeasurementAndCorrection,
                       "options"_a =
                           bench::SyndromeMeasurementAndCorrectionOptions{});
  return syndromeMeasurementAndCorrection;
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
  registerBenchmarkAPI(teleportation);
  return teleportation;
}

nb::class_<bench::ToffoliHeavy> registerToffoliHeavy(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "toffoli_heavy", "Toffoli-heavy benchmark instances and options.");
  registerOptions<bench::ToffoliHeavyOptions>(
      m, "Parameters for one Toffoli-heavy benchmark instance.",
      {
          R"pb(Number :math:`n` of disjoint triples of data qubits.

Must be positive. The :math:`3n` data qubits must fit a signed 64-bit circuit
dimension.)pb",
      });
  auto toffoliHeavy =
      nb::class_<bench::ToffoliHeavy>(m, "ToffoliHeavy",
                                      R"pb(A validated Toffoli-heavy benchmark.

The circuit computes the three-party generalized inner product on a uniform
superposition. The one-bit result is the parity of the number of triples in
state :math:`|111\rangle`.)pb");
  registerBenchmarkAPI(toffoliHeavy,
                       "options"_a = bench::ToffoliHeavyOptions{});
  return toffoliHeavy;
}

nb::class_<bench::WState> registerWState(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "w_state", "W-state benchmark instances and options.");
  registerOptions<bench::WStateOptions>(m,
                                        "Parameters for W-state preparation.",
                                        {
                                            "The number of qubits.",
                                        });

  auto wState = nb::class_<bench::WState>(
      m, "WState", "A validated W-state preparation benchmark.");
  registerBenchmarkAPI(wState);
  return wState;
}

nb::class_<bench::XAS> registerXAS(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "xas", "X-ray absorption spectroscopy benchmark instances and options.");
  registerOptions<bench::XASOptions>(
      m, "Parameters for one X-ray absorption spectroscopy benchmark instance.",
      {
          R"pb(Number :math:`n` of sites on the ring.

Must be at least three. The :math:`2(n+1)` program qubits must fit a signed
64-bit circuit dimension.)pb",
          R"pb(Unsigned 32-bit index :math:`j` of the evolution time :math:`t=j\pi/6`.)pb",
      });
  auto xas = nb::class_<bench::XAS>(
      m, "XAS",
      R"pb(A validated X-ray absorption spectroscopy benchmark.

Two independent Hadamard tests measure the normalized dipole correlation
at one time. The first result bit samples the real part and the second
samples the imaginary part.

For each bit, zero contributes :math:`+1` and one contributes :math:`-1`.)pb");
  registerBenchmarkAPI(xas, "options"_a = bench::XASOptions{});
  return xas;
}

} // namespace mqt
