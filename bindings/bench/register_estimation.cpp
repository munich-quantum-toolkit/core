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
#include "bench/QAE.hpp"
#include "bench/QAOA.hpp"
#include "bench/QPE.hpp"
#include "bench/VQE.hpp"
#include "bench/VQEAnsatz.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/map.h"         // NOLINT(misc-include-cleaner)
#include "nanobind/stl/optional.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/pair.h"        // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"      // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string_view.h" // NOLINT(misc-include-cleaner)
#include "nanobind/stl/variant.h"     // NOLINT(misc-include-cleaner)
#include "nanobind/stl/vector.h"      // NOLINT(misc-include-cleaner)

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace mqt {
namespace nb = nanobind;
using namespace nb::literals;

nb::class_<bench::QAE> registerQAE(nb::module_& parent) {
  const auto m =
      parent.def_submodule("qae", "QAE benchmark instances and options.");
  nb::class_<bench::QAEProblem>(
      m, "Problem", "A set of good states and their total probability.")
      .def(nb::init<std::vector<std::string>, double>(), nb::kw_only(),
           "good_states"_a, "amplitude"_a)
      .def_ro("good_states", &bench::QAEProblem::goodStates,
              R"pb(The distinct big-endian bitstrings that identify good states.

Each bitstring has the same width, from 1 through 1023 bits. At least one
basis state must remain outside the good set.)pb")
      .def_ro("amplitude", &bench::QAEProblem::amplitude,
              "The probability of a good outcome before amplification, from 0 "
              "to 1.");

  nb::class_<bench::QAEEvaluation, bench::Evaluation>(
      m, "Evaluation", "Reference scores and an optional probability estimate.")
      .def_ro(
          "estimate", &bench::QAEEvaluation::estimate,
          R"pb(The probability estimate for canonical QAE, otherwise ``None``.

The most frequent pair of opposite phase bins determines the estimate.
Ties favor the lower probability.)pb");

  nb::class_<bench::QAECanonical>(
      m, "Canonical", "Estimate the probability with a phase register.")
      .def(nb::init<size_t>(), "precision"_a)
      .def_ro("precision", &bench::QAECanonical::precision,
              "The number of measured phase bits, from 1 to 31.");
  nb::class_<bench::QAEMaximumLikelihood>(
      m, "MaximumLikelihood",
      "Select one round of the maximum-likelihood schedule.")
      .def(nb::init<size_t>(), "round_index"_a)
      .def_ro("round_index", &bench::QAEMaximumLikelihood::roundIndex,
              R"pb(The round index, from 0 to 31.

Round zero measures the prepared state directly. Round one applies one
Grover iteration. Each subsequent round doubles that count.)pb");
  nb::class_<bench::QAEIterative>(
      m, "Iterative",
      "Select a Grover power for iterative amplitude estimation.")
      .def(nb::init<size_t>(), "iterations"_a = 0)
      .def_ro(
          "iterations", &bench::QAEIterative::iterations,
          R"pb(The number of Grover iterations, from 0 to :math:`2^{31}-1`.)pb");

  nb::class_<bench::QAEOptions>(m, "Options", "Parameters for a QAE benchmark.")
      .def(nb::init<bench::QAEProblem, bench::QAEMethod>(), nb::kw_only(),
           "problem"_a, "method"_a)
      .def_ro("problem", &bench::QAEOptions::problem,
              "The state preparation and good-state set.")
      .def_ro("method", &bench::QAEOptions::method,
              "The selected QAE method and its circuit parameter.");

  auto benchmark =
      nb::class_<bench::QAE>(m, "QAE", R"pb(A validated QAE benchmark.

For canonical QAE, :meth:`evaluate` also returns a probability estimate.)pb");
  registerBenchmarkAPI(benchmark);

  benchmark.def_static(
      "estimate_maximum_likelihood",
      [](const std::vector<std::pair<bench::QAE, bench::Counts>>& batches) {
        auto estimate = [&] {
          const nb::gil_scoped_release release;
          return bench::QAE::estimateMaximumLikelihood(batches);
        }();
        return unwrapBenchmark(std::move(estimate));
      },
      "batches"_a,
      R"pb(Estimate the good-state probability from maximum-likelihood rounds.

All rounds must use :class:`MaximumLikelihood` and the same problem.
Pass ``(round, counts)`` pairs in any order. Include each round once,
starting at zero and leaving no gaps.

The fit returns one of the maximizing probabilities if several tie.
The search cost grows exponentially with the number of rounds.)pb");

  nb::class_<bench::IQAEEstimation>(
      m, "IterativeEstimation",
      R"pb(Choose successive iQAE rounds from measured counts.

Use independent batches of equal size. On success the interval is at most
twice ``epsilon`` wide.)pb")
      .def("__init__", benchmarkInit(&bench::IQAEEstimation::create),
           "problem"_a, nb::kw_only(), "epsilon"_a, "confidence"_a = 0.95,
           "max_batches"_a = 100)
      .def_prop_ro(
          "next_round", &bench::IQAEEstimation::nextRound,
          "The next iQAE circuit, or ``None`` when estimation has ended.")
      .def_prop_ro(
          "interval", &bench::IQAEEstimation::interval,
          "The current confidence interval for the good-state probability.")
      .def(
          "observe",
          [](bench::IQAEEstimation& self, const bench::Counts& counts) {
            return unwrapBenchmark(self.observe(counts));
          },
          "counts"_a,
          R"pb(Update and return the confidence interval for the current iQAE round.

Raises:
    ValueError: The counts are invalid or estimation has already ended.
        Disjoint intervals and batch exhaustion also raise this error and
        end estimation.
    OverflowError: A batch or pooled shot count exceeds the supported range.)pb");
  return benchmark;
}

namespace {

[[nodiscard]] bench::Phase phaseFromPython(const nb::object& value) {
  if (nb::isinstance<bench::Phase>(value)) {
    return nb::cast<const bench::Phase&>(value);
  }

  const auto fraction = nb::module_::import_("fractions").attr("Fraction");
  if (!nb::isinstance(value, fraction)) {
    throw nb::type_error("phase must be a fractions.Fraction or Phase");
  }

  const auto denominator = value.attr("denominator");
  uint64_t denominatorValue = 0;
  try {
    denominatorValue = nb::cast<uint64_t>(denominator);
  } catch (const nb::cast_error&) {
    throw nb::value_error("phase denominator must fit in 64 bits");
  }
  const auto numerator = value.attr("numerator").attr("__mod__")(denominator);
  return unwrapBenchmark(
      bench::Phase::create(nb::cast<uint64_t>(numerator), denominatorValue));
}

[[nodiscard]] nb::object asFraction(const bench::Phase& phase) {
  return nb::module_::import_("fractions")
      .attr("Fraction")(phase.numerator(), phase.denominator());
}

} // namespace

nb::class_<bench::QPE> registerQPE(nb::module_& parent) {
  const auto m =
      parent.def_submodule("qpe", "QPE benchmark instances and options.");
  nb::class_<bench::Phase>(
      m, "Phase",
      R"pb(An exact phase :math:`\phi=p/q` in turns, reduced modulo one turn.)pb")
      .def("__init__", benchmarkInit(&bench::Phase::create), nb::kw_only(),
           "numerator"_a, "denominator"_a)
      .def_prop_ro("numerator", &bench::Phase::numerator,
                   R"pb(The reduced numerator :math:`p`.)pb")
      .def_prop_ro("denominator", &bench::Phase::denominator,
                   R"pb(The reduced denominator :math:`q`.)pb");

  registerEnum(
      m, "Method",
      "Full-register QPE or a reused query qubit with classical feedback.",
      bench::QPE_METHODS);

  nb::class_<bench::QPEOptions>(m, "Options", "Parameters for a QPE benchmark.")
      .def(
          "__init__",
          [](bench::QPEOptions* self, const size_t precision,
             const nb::object& phase, const bench::QPEMethod method) {
            std::construct_at(self, precision, phaseFromPython(phase), method);
          },
          nb::kw_only(), "precision"_a, "phase"_a,
          "method"_a = bench::QPEMethod::Standard,
          nb::sig("def __init__(self, *, precision: int, phase: "
                  "fractions.Fraction | Phase, method: Method = ...) -> "
                  "None"))
      .def_ro("precision", &bench::QPEOptions::precision,
              "The number of measured phase bits.")
      .def_prop_ro(
          "phase",
          [](const bench::QPEOptions& options) {
            return asFraction(options.phase);
          },
          nb::sig("def phase(self) -> fractions.Fraction"),
          "The reduced phase in turns.")
      .def_ro("method", &bench::QPEOptions::method, "The circuit method.");

  auto qpe = nb::class_<bench::QPE>(m, "QPE", "A validated QPE benchmark.");
  registerBenchmarkAPI(qpe);
  return qpe;
}

nb::class_<bench::QAOA> registerQAOA(nb::module_& parent) {
  const auto m =
      parent.def_submodule("qaoa", "QAOA benchmark instances and options.");
  registerOptions<bench::QAOAOptions>(
      m, "Parameters for a QAOA benchmark for MaxCut.",
      {
          "The cycle's number of vertices, at least three and representable "
          "as a signed 64-bit integer.",
          "The number of cost-mixer layers.",
      });

  nb::class_<bench::QAOAEvaluation>(m, "Evaluation",
                                    "The sampled cut quality on a cycle graph.")
      .def_ro("shots", &bench::QAOAEvaluation::shots,
              "The number of evaluated shots.")
      .def_ro("mean_cut", &bench::QAOAEvaluation::meanCut,
              "The shot-weighted mean number of cut edges.")
      .def_ro("approximation_ratio", &bench::QAOAEvaluation::approximationRatio,
              "The mean cut divided by the cycle's maximum cut size.");

  auto qaoa =
      nb::class_<bench::QAOA>(m, "QAOA",
                              R"pb(A validated QAOA benchmark for MaxCut.

The circuit starts in :math:`|+\rangle^{\otimes n}` on an unweighted cycle.
Each layer applies :math:`e^{-i\gamma_\ell C}` followed by
:math:`e^{-i\beta_\ell B}`, where
:math:`C=\sum_{j=0}^{n-1}(1-Z_jZ_{(j+1)\bmod n})/2` and
:math:`B=\sum_{j=0}^{n-1} X_j`.

For :math:`d` layers, the generated program takes two arrays of :math:`d`
angles: ``gammas`` and ``betas``. Bind angles in radians with
:meth:`mqt.core.mlir.QCProgram.bind_parameters` before sampling. Pass
``copy=True`` to reuse the template for other angles.

The benchmark does not run an optimizer. Evaluation measures cut quality,
not agreement with an ideal output distribution.)pb");
  registerBenchmarkAPI(qaoa);
  qaoa.def("cut_size", benchmarkOutcome(&bench::QAOA::cutSize), "outcome"_a,
           "Count cycle edges whose measured endpoint bits differ.")
      .def("evaluate", benchmarkMethod<bench::QAOA>(&bench::QAOA::evaluate),
           "counts"_a,
           "Compute the mean cut and its ratio to the maximum cut size.");
  return qaoa;
}

nb::class_<bench::VQE> registerVQE(nb::module_& parent) {
  const auto m =
      parent.def_submodule("vqe", "VQE benchmark instances and options.");
  registerOptions<bench::VQEOptions>(
      m, "Parameters for a VQE benchmark on an open Ising chain.",
      {
          "The number of qubits.",
          "The number of rotation-entanglement layers.",
          "The number of passes over all rotation angles.",
          "The number of training shots per measurement basis and parameter "
          "shift.",
      });

  nb::class_<bench::VQEEvaluation>(
      m, "Evaluation", "The energy estimate from independent VQE runs.")
      .def_ro("shots", &bench::VQEEvaluation::shots,
              "The number of evaluated shots.")
      .def_ro("mean_energy", &bench::VQEEvaluation::meanEnergy,
              "The shot-weighted mean final energy.");

  auto vqe = nb::class_<bench::VQE>(
      m, "VQE", R"pb(A validated VQE benchmark on an open Ising chain.

Each external shot starts a new optimization with all angles at zero.
For :math:`n` qubits, the program uses the default
:class:`mqt.core.bench.vqe_ansatz.VQEAnsatz` to estimate the ground-state
energy of
:math:`H=-\sum_{i=0}^{n-2} Z_i Z_{i+1}-\sum_{i=0}^{n-1} X_i`.

For each angle, the program compares energy estimates at shifts of
:math:`\pm\pi/2` using ``training_shots`` samples per basis and shift.
In sweep :math:`s`, starting at zero, it steps by :math:`\pi/(4(s+1))`
toward the lower estimate. Ties leave the angle unchanged.

The final outcome contains fresh Z and X measurements in that order,
with qubit zero rightmost in each half.

Raises:
    ValueError: A parameter is zero or the angle count, sweep count, or
        maximum training total :math:`(2n-1)b` exceeds the signed 64-bit
        range, where :math:`b` is ``training_shots``.)pb");
  registerBenchmarkAPI(vqe);
  vqe.def("energy", benchmarkOutcome(&bench::VQE::energy), "outcome"_a,
          R"pb(Return the energy score of a logical outcome.

Raises:
    ValueError: The outcome is not a binary string of length :math:`2n`.)pb")
      .def("evaluate", benchmarkMethod<bench::VQE>(&bench::VQE::evaluate),
           "counts"_a,
           R"pb(Estimate the mean final energy across independent runs.

Raises:
    ValueError: An outcome is invalid or the total shot count is zero.
    OverflowError: The total shot count exceeds the supported range.)pb");
  return vqe;
}

nb::class_<bench::VQEAnsatz> registerVQEAnsatz(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "vqe_ansatz", "VQE ansatz benchmark instances and options.");
  registerEnum(m, "Rotation", "Single-qubit rotations in circuit order.",
               bench::VQE_ROTATIONS);
  registerEnum(m, "Entanglement", "CNOT pattern between rotation layers.",
               bench::VQE_ENTANGLEMENTS);
  registerOptions<bench::VQEAnsatzOptions>(
      m, "Parameters for a VQE ansatz benchmark.",
      {
          "The number of qubits.",
          "The number of rotation-entanglement layers.",
          "The rotation sequence on each qubit.",
          "The CNOT pattern between rotation layers.",
      });

  auto ansatz = nb::class_<bench::VQEAnsatz>(
      m, "VQEAnsatz", R"pb(A validated VQE ansatz benchmark.

The circuit starts in :math:`|0\rangle^{\otimes n}`.
For depth :math:`d`, the circuit alternates :math:`d+1` rotation layers
with :math:`d` CNOT layers and measures in the computational basis.
The default applies :math:`R_y` rotations and a linear CNOT chain.

The input ``thetas`` contains one angle per rotation. Order angles by
layer, then by rotation in the sequence, then by qubit. For example,
``Rotation.RY_RZ`` takes :math:`2n(d+1)` angles, with all :math:`n` Y
angles followed by all :math:`n` Z angles in each layer.
Bind angles in radians with
:meth:`mqt.core.mlir.QCProgram.bind_parameters` before sampling. Pass
``copy=True`` to reuse the template for other angles.

The benchmark leaves the Hamiltonian and optimizer to the caller. Use
:func:`mqt.core.mlir.expectation_values` to evaluate observables.)pb");
  registerBenchmarkAPI(ansatz);
  ansatz.def_prop_ro(
      "num_parameters", &bench::VQEAnsatz::numParameters,
      "The number of rotation angles, including the final layer.");
  return ansatz;
}

} // namespace mqt
