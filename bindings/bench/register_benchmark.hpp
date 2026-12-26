/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "bench/BenchmarkBase.hpp"
#include "bench/Evaluation.hpp"
#include "bench/Fields.hpp"
#include "bench/JSON.hpp" // IWYU pragma: keep

#include "nanobind/nanobind.h"
#include "nanobind/stl/map.h"         // NOLINT(misc-include-cleaner)
#include "nanobind/stl/optional.h"    // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"      // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string_view.h" // NOLINT(misc-include-cleaner)

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>

namespace mqt {

template <class T> T unwrapBenchmark(llvm::Expected<T> result) {
  if (!result) {
    auto error = result.takeError();
    bool overflow = false;
    llvm::visitErrors(error, [&](const llvm::ErrorInfoBase& info) {
      overflow = info.convertToErrorCode() == std::errc::value_too_large;
    });
    // Consume inside LLVM, whose RTTI setting may differ from nanobind's.
    const auto message = llvm::toString(std::move(error));
    if (overflow) {
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg): nanobind API.
      nanobind::chain_error(
          nanobind::module_::import_("builtins").attr("OverflowError"), "%s",
          message.c_str());
      throw nanobind::python_error();
    }
    throw nanobind::value_error(message.c_str());
  }
  return std::move(*result);
}

template <class Benchmark, class... Args>
auto benchmarkInit(llvm::Expected<Benchmark> (*create)(Args...)) {
  return [create](Benchmark* self, Args... args) {
    std::construct_at(self, unwrapBenchmark(create(std::move(args)...)));
  };
}

template <class Benchmark, class Owner, class T, class... Args>
auto benchmarkMethod(llvm::Expected<T> (Owner::*method)(Args...) const) {
  return [method](const Benchmark& self, Args... args) {
    return unwrapBenchmark((self.*method)(args...));
  };
}

template <class Benchmark, class T>
auto benchmarkOutcome(T (Benchmark::*method)(std::string_view) const) {
  return [method](const Benchmark& self, const std::string_view outcome) {
    if (auto error = bench::validateOutcome(outcome, self.output().width)) {
      throw nanobind::value_error(llvm::toString(std::move(error)).c_str());
    }
    return (self.*method)(outcome);
  };
}

template <class Benchmark>
void registerCostEvaluation(nanobind::class_<Benchmark>& benchmark) {
  namespace nb = nanobind;
  using namespace nb::literals;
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
and target legality first. Counts below the minimum raise ValueError.)pb");
}

template <class Benchmark, class OptionsArg = nanobind::arg>
void registerBenchmarkAPI(
    nanobind::class_<Benchmark>& benchmark,
    const OptionsArg& options = nanobind::arg("options")) {
  namespace nb = nanobind;
  using namespace nb::literals;

  if constexpr (bench::HasOptions<Benchmark>) {
    benchmark.def("__init__", benchmarkInit(&Benchmark::create), options)
        .def_prop_ro("options", &Benchmark::options,
                     nb::rv_policy::reference_internal,
                     "The resolved benchmark parameters.");
  } else {
    benchmark.def(nb::init<>());
  }
  benchmark.def_prop_ro("output", &Benchmark::output,
                        nb::rv_policy::reference_internal,
                        "The logical output register.");
  if constexpr (bench::HasProbability<Benchmark>) {
    benchmark
        .def("probability", benchmarkOutcome(&Benchmark::probability),
             "outcome"_a, "Return the ideal probability of an outcome.")
        .def("evaluate", benchmarkMethod<Benchmark>(&Benchmark::evaluate),
             "counts"_a, "Compare sampled counts with the ideal distribution.");
  }
}

/// Register an enum whose member names are the upper-case JSON spellings.
template <class Enum, size_t N>
void registerEnum(nanobind::handle scope, const char* name, const char* doc,
                  const std::array<bench::Spelling<Enum>, N>& spellings) {
  nanobind::enum_<Enum> result(scope, name, doc);
  for (const auto& [spelling, value] : spellings) {
    result.value(llvm::StringRef(spelling).upper().c_str(), value);
  }
}

template <class Options, size_t I> auto optionArg() {
  constexpr auto field = std::get<I>(Options::FIELDS);
  if constexpr (field.presence == bench::Presence::Required) {
    return nanobind::arg(field.name.data());
  } else {
    return nanobind::arg(field.name.data()) = Options{}.*field.member;
  }
}

/// Register an `Options` class with keyword-only fields from its table.
///
/// `docs` describes the read-only attributes in field order.
template <class Options,
          size_t N = std::tuple_size_v<decltype(Options::FIELDS)>>
void registerOptions(nanobind::handle scope, const char* doc,
                     const std::array<const char*, N>& docs) {
  [&]<size_t... I>(std::index_sequence<I...>) {
    nanobind::class_<Options> options(scope, "Options", doc);
    options.def(
        "__init__",
        [](Options* self,
           std::tuple_element_t<I, decltype(Options::FIELDS)>::Type... values) {
          new (self) Options{};
          ((self->*std::get<I>(Options::FIELDS).member = std::move(values)),
           ...);
        },
        nanobind::kw_only(), optionArg<Options, I>()...);
    (options.def_ro(std::get<I>(Options::FIELDS).name.data(),
                    std::get<I>(Options::FIELDS).member, docs[I]),
     ...);
  }(std::make_index_sequence<N>{});
}

#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  nanobind::class_<bench::TYPE> register##TYPE(nanobind::module_& parent);
#include "bench/BenchmarkFamilies.inc"

} // namespace mqt
