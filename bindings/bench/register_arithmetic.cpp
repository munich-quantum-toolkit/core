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
#include "bench/FanOut.hpp"
#include "bench/ModularMultiplier.hpp"
#include "bench/Multiplexer.hpp"
#include "bench/QFT.hpp"
#include "bench/QFTAdder.hpp"
#include "bench/RippleCarryAdder.hpp"
#include "bench/Shor.hpp"

#include "register_benchmark.hpp"

#include "nanobind/nanobind.h"
#include "nanobind/stl/function.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/map.h"         // NOLINT(misc-include-cleaner)
#include "nanobind/stl/optional.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/pair.h"        // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"      // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string_view.h" // NOLINT(misc-include-cleaner)

#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <string>
#include <system_error>
#include <utility>

namespace mqt {
namespace nb = nanobind;
using namespace nb::literals;

nb::class_<bench::FanOut> registerFanOut(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "fan_out", "Quantum fan-out benchmark instances and options.");
  nb::class_<bench::FanOutOptions>(
      m, "Options", "Parameters for a quantum fan-out benchmark.")
      .def(nb::init<size_t>(), nb::kw_only(), "controls"_a)
      .def_ro("controls", &bench::FanOutOptions::controls,
              R"pb(The number of control qubits, :math:`n\in[1, 1073]`.)pb");

  auto fanOut =
      nb::class_<bench::FanOut>(m, "FanOut",
                                R"pb(A validated quantum fan-out benchmark.

The benchmark prepares uniform controls and a target in :math:`|+\rangle`.
Fan-out distributes controlled phase gates :math:`P(\pi/2)` across the
target and clean ancillas, then uncomputes the ancillas. A final Hadamard on
the target makes the phase observable.

For :math:`n` controls, the circuit uses :math:`2n` qubits. The logical
output contains the controls followed by the target as its least-significant
bit. For a control string of Hamming weight :math:`w`, the target is zero
with conditional probability :math:`\cos^2(\pi w/4)`.)pb");
  registerBenchmarkAPI(fanOut);
  return fanOut;
}

nb::class_<bench::ModularMultiplier>
registerModularMultiplier(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "modular_multiplier",
      "Modular multiplier benchmark instances and options.");
  nb::class_<bench::ModularMultiplierOptions>(
      m, "Options", R"pb(Parameters for a modular multiplier benchmark.)pb")
      .def(nb::init<std::string, std::string, std::string, char>(),
           nb::kw_only(), "multiplier"_a, "modulus"_a, "multiplicand"_a,
           "control"_a = '1')
      .def_ro("multiplier", &bench::ModularMultiplierOptions::multiplier,
              "The big-endian classical multiplier.")
      .def_ro("modulus", &bench::ModularMultiplierOptions::modulus,
              "The canonical big-endian modulus.")
      .def_ro(
          "multiplicand", &bench::ModularMultiplierOptions::multiplicand,
          R"pb(The big-endian multiplicand; ``+`` prepares :math:`|+\rangle`.)pb")
      .def_ro(
          "control", &bench::ModularMultiplierOptions::control,
          R"pb(The control input (``0``, ``1``, or ``+``); ``+`` prepares :math:`|+\rangle`.)pb");

  auto modularMultiplier = nb::class_<bench::ModularMultiplier>(
      m, "ModularMultiplier",
      R"pb(A validated modular multiplier benchmark.

The initially zero product register stores :math:`c \cdot a \cdot x \bmod N`,
where :math:`c` is the control, :math:`a` is the classical multiplier,
:math:`x` is the multiplicand, and :math:`N` is the modulus.
The output contains the control, multiplicand, and accumulator in that order.)pb");
  registerBenchmarkAPI(modularMultiplier);
  modularMultiplier.def_prop_ro(
      "expected_result", &bench::ModularMultiplier::expectedResult,
      "The unique outcome, or ``None`` for superposed inputs.");
  return modularMultiplier;
}

nb::class_<bench::Multiplexer> registerMultiplexer(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "multiplexer", "Quantum multiplexer benchmark instances and options.");
  nb::class_<bench::MultiplexerOptions>(
      m, "Options", "Parameters for a quantum multiplexer benchmark.")
      .def(nb::init<size_t>(), nb::kw_only(), "qubits"_a)
      .def_ro("qubits", &bench::MultiplexerOptions::qubits,
              "The total number of control and target qubits.");

  auto multiplexer = nb::class_<bench::Multiplexer>(
      m, "Multiplexer", "A validated quantum multiplexer benchmark.");
  registerBenchmarkAPI(multiplexer);
  return multiplexer;
}

nb::class_<bench::QFT> registerQFT(nb::module_& parent) {
  const auto m =
      parent.def_submodule("qft", "QFT benchmark instances and options.");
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
  return qft;
}

nb::class_<bench::QFTAdder> registerQFTAdder(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "qft_adder", "QFT adder benchmark instances and options.");
  nb::enum_<bench::QFTAdderMethod>(m, "Method",
                                   "How the addend enters the circuit.")
      .value("REGISTER", bench::QFTAdderMethod::Register)
      .value("CONSTANT", bench::QFTAdderMethod::Constant);
  nb::enum_<bench::QFTAdderOverflow>(m, "Overflow",
                                     "Wrap the sum or retain carry.")
      .value("WRAP", bench::QFTAdderOverflow::Wrap)
      .value("CARRY", bench::QFTAdderOverflow::Carry);
  nb::class_<bench::QFTAdderOptions>(m, "Options",
                                     "Parameters for a QFT adder.")
      .def(nb::init<std::string, std::string, bench::QFTAdderMethod,
                    bench::QFTAdderOverflow>(),
           nb::kw_only(), "addend"_a, "accumulator"_a,
           "method"_a = bench::QFTAdderMethod::Register,
           "overflow"_a = bench::QFTAdderOverflow::Wrap)
      .def_ro(
          "addend", &bench::QFTAdderOptions::addend,
          R"pb(Big-endian addend; register inputs also accept ``+`` for a :math:`|+\rangle` qubit.)pb")
      .def_ro("accumulator", &bench::QFTAdderOptions::accumulator,
              "Binary accumulator with the same width as the addend.")
      .def_ro("method", &bench::QFTAdderOptions::method,
              "Register or constant addition.")
      .def_ro("overflow", &bench::QFTAdderOptions::overflow,
              "Wrap or carry behavior.");

  auto qftAdder =
      nb::class_<bench::QFTAdder>(m, "QFTAdder",
                                  R"pb(A validated QFT adder benchmark.

Register addition uses controlled phases and returns the addend followed by the
sum. Constant addition compiles the addend into phases and returns only the sum.
Wrap mode computes :math:`(a + b) \bmod 2^n`; carry mode retains one extra sum bit.
All strings are big-endian, and leading zeros determine the operand width.

Register addends may contain ``+`` for independent :math:`|+\rangle` qubits.
The accumulator and constant addends must be binary. The circuit follows
Draper's register addition and its constant-input Fourier specialization.)pb");
  registerBenchmarkAPI(qftAdder);
  qftAdder.def_prop_ro(
      "expected_result", &bench::QFTAdder::expectedResult,
      "The unique logical outcome, or ``None`` for a superposed addend.");
  return qftAdder;
}

nb::class_<bench::RippleCarryAdder>
registerRippleCarryAdder(nb::module_& parent) {
  const auto m = parent.def_submodule(
      "ripple_carry_adder",
      "Ripple-carry adder benchmark instances and options.");
  nb::enum_<bench::RippleCarryAdderMethod>(m, "Method",
                                           "Ripple-carry circuit construction.")
      .value("CDKM", bench::RippleCarryAdderMethod::CDKM)
      .value("VBE", bench::RippleCarryAdderMethod::VBE);
  nb::enum_<bench::RippleCarryAdderKind>(m, "Kind",
                                         "Carry behavior of the adder.")
      .value("FULL", bench::RippleCarryAdderKind::Full)
      .value("HALF", bench::RippleCarryAdderKind::Half)
      .value("FIXED", bench::RippleCarryAdderKind::Fixed);
  nb::class_<bench::RippleCarryAdderOptions>(
      m, "Options", "Parameters for a ripple-carry adder.")
      .def(nb::init<std::string, std::string, bench::RippleCarryAdderMethod,
                    bench::RippleCarryAdderKind, bool>(),
           nb::kw_only(), "addend"_a, "accumulator"_a,
           "method"_a = bench::RippleCarryAdderMethod::CDKM,
           "kind"_a = bench::RippleCarryAdderKind::Full, "carry_in"_a = false)
      .def_ro("addend", &bench::RippleCarryAdderOptions::addend,
              "Big-endian binary addend.")
      .def_ro("accumulator", &bench::RippleCarryAdderOptions::accumulator,
              "Big-endian binary accumulator of the same width.")
      .def_ro("method", &bench::RippleCarryAdderOptions::method,
              "CDKM or VBE carry propagation.")
      .def_ro("kind", &bench::RippleCarryAdderOptions::kind,
              "Full, half, or fixed-width addition.")
      .def_ro("carry_in", &bench::RippleCarryAdderOptions::carryIn,
              "Initial carry bit for full addition.");
  auto adder = nb::class_<bench::RippleCarryAdder>(
      m, "RippleCarryAdder",
      "Add two basis-state operands and measure their sum.");
  registerBenchmarkAPI(adder);
  adder.def_prop_ro("expected_result", &bench::RippleCarryAdder::expectedResult,
                    "The ideal sum bitstring.");
  return adder;
}

nb::class_<bench::Shor> registerShor(nb::module_& parent) {
  auto m =
      parent.def_submodule("shor", "Shor benchmark instances and options.");
  nb::class_<bench::ShorOptions>(
      m, "Options", "Parameters for semiclassical Shor order finding.")
      .def(nb::init<uint64_t, uint64_t>(), nb::kw_only(), "number"_a,
           "base"_a = 2)
      .def_ro("number", &bench::ShorOptions::number,
              R"pb(The odd modulus, from 3 through :math:`2^{31}-1`.)pb")
      .def_ro(
          "base", &bench::ShorOptions::base,
          "The base, from 2 through the modulus minus one and coprime to it.");
  nb::class_<bench::ShorEvaluation>(
      m, "Evaluation", "Verified factors recovered from measured phases.")
      .def_ro("shots", &bench::ShorEvaluation::shots,
              "The number of evaluated shots.")
      .def_ro("success_probability", &bench::ShorEvaluation::successProbability,
              "The fraction of shots that independently yield a verified "
              "factor pair.")
      .def_ro("factors", &bench::ShorEvaluation::factors,
              "A sorted factor pair, or ``None``.");
  auto shor = nb::class_<bench::Shor>(
      m, "Shor", R"pb(A validated Shor order-finding benchmark.

The circuit uses a semiclassical inverse QFT and reuses one query qubit across
its phase measurements. Modular-arithmetic registers remain allocated.)pb");
  shor.def("__init__", benchmarkInit(&bench::Shor::create), "options"_a)
      .def_prop_ro("options", &bench::Shor::options,
                   nb::rv_policy::reference_internal,
                   "The resolved benchmark parameters.")
      .def_prop_ro(
          "output", &bench::Shor::output, nb::rv_policy::reference_internal,
          "The big-endian phase register with twice the modulus bit width.")
      .def("evaluate", benchmarkMethod(&bench::Shor::evaluate), "counts"_a,
           "Recover factors using exact continued fractions and verify them by "
           "division.");
  nb::enum_<bench::FactorStatus>(m, "FactorStatus",
                                 "Outcome of a factoring workflow.")
      .value("SUCCESS", bench::FactorStatus::Success)
      .value("PRIME", bench::FactorStatus::Prime)
      .value("ATTEMPTS_EXHAUSTED", bench::FactorStatus::AttemptsExhausted);
  nb::class_<bench::FactorResult>(m, "FactorResult",
                                  "Result of a bounded factoring workflow.")
      .def_ro("status", &bench::FactorResult::status)
      .def_ro("factors", &bench::FactorResult::factors,
              "A verified sorted factor pair, or ``None``.")
      .def_ro("attempts", &bench::FactorResult::attempts,
              "The number of attempted bases.");
  m.def(
      "factor",
      [](uint64_t number,
         const std::function<bench::Counts(const bench::Shor&)>& run,
         size_t maxAttempts, uint64_t seed) {
        std::exception_ptr callbackError;
        auto result = bench::factor(
            number,
            [&](const bench::Shor& benchmark) -> llvm::Expected<bench::Counts> {
              try {
                return run(benchmark);
              } catch (...) {
                callbackError = std::current_exception();
                return llvm::createStringError(std::errc::operation_canceled,
                                               "benchmark callback failed");
              }
            },
            {.maxAttempts = maxAttempts, .seed = seed});
        if (callbackError) {
          llvm::logAllUnhandledErrors(result.takeError(), llvm::nulls());
          std::rethrow_exception(callbackError);
        }
        return unwrapBenchmark(std::move(result));
      },
      "number"_a, "run"_a, nb::kw_only(), "max_attempts"_a = 16, "seed"_a = 0,
      R"pb(Find one nontrivial factor pair with a bounded number of attempted bases.

The callback accepts a :class:`Shor` instance and returns counts. It owns device
selection, shots, and execution seeds. Even numbers, primes, and perfect powers
are handled classically. Callback failures and invalid counts propagate.)pb");
  return shor;
}

} // namespace mqt
