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

#include "bench/JSON.hpp" // IWYU pragma: keep

#include "nanobind/nanobind.h"
#include "nanobind/stl/map.h"         // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string.h"      // NOLINT(misc-include-cleaner)
#include "nanobind/stl/string_view.h" // NOLINT(misc-include-cleaner)

#include "llvm/Support/Error.h"

#include <memory>
#include <string_view>
#include <system_error>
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

template <class Benchmark, class T, class... Args>
auto benchmarkMethod(llvm::Expected<T> (Benchmark::*method)(Args...) const) {
  return [method](const Benchmark& self, Args... args) {
    return unwrapBenchmark((self.*method)(args...));
  };
}

template <class Benchmark, class T>
auto benchmarkOutcome(T (Benchmark::*method)(std::string_view) const) {
  return [method](const Benchmark& self, const std::string_view outcome) {
    if (outcome.size() != self.output().width) {
      throw nanobind::value_error(
          "outcome width does not match the benchmark output");
    }
    if (outcome.find_first_not_of("01") != std::string_view::npos) {
      throw nanobind::value_error("outcome must contain only '0' and '1'");
    }
    return (self.*method)(outcome);
  };
}

template <class Benchmark, class OptionsArg = nanobind::arg>
void registerBenchmarkAPI(
    nanobind::class_<Benchmark>& benchmark,
    const OptionsArg& options = nanobind::arg("options")) {
  namespace nb = nanobind;
  using namespace nb::literals;

  benchmark.def("__init__", benchmarkInit(&Benchmark::create), options)
      .def_prop_ro("options", &Benchmark::options,
                   nb::rv_policy::reference_internal,
                   "The resolved benchmark parameters.")
      .def_prop_ro("output", &Benchmark::output,
                   nb::rv_policy::reference_internal,
                   "The logical output register.")
      .def("probability", benchmarkOutcome(&Benchmark::probability),
           "outcome"_a, "Return the ideal probability of an outcome.")
      .def("evaluate", benchmarkMethod(&Benchmark::evaluate), "counts"_a,
           "Compare sampled counts with the ideal distribution.");
}

#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  nanobind::class_<bench::TYPE> register##TYPE(nanobind::module_& parent);
#include "bench/BenchmarkFamilies.inc"

} // namespace mqt
