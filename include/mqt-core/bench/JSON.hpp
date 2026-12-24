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

#include "bench/BV.hpp"
#include "bench/DJ.hpp"
#include "bench/Evaluation.hpp"
#include "bench/FanOut.hpp"
#include "bench/GHZ.hpp"
#include "bench/Grover.hpp"
#include "bench/GroverWeakMeasurement.hpp"
#include "bench/MagicStateDistillation.hpp"
#include "bench/ModularMultiplier.hpp"
#include "bench/Multiplexer.hpp"
#include "bench/QAE.hpp"
#include "bench/QAOA.hpp"
#include "bench/QFT.hpp"
#include "bench/QFTAdder.hpp"
#include "bench/QPE.hpp"
#include "bench/RepeatUntilSuccess.hpp"
#include "bench/RippleCarryAdder.hpp"
#include "bench/Shor.hpp"
#include "bench/Simon.hpp"
#include "bench/SyndromeMeasurementAndCorrection.hpp"
#include "bench/Teleportation.hpp"
#include "bench/VQEAnsatz.hpp"
#include "bench/WState.hpp"
#include "bench/mqt_core_bench_export.h"

#include "llvm/Support/Error.h"

#include <string>
#include <string_view>
#include <variant>

namespace mqt::bench {

/// One validated benchmark instance from the JSON registry.
using BenchmarkInstance =
    std::variant<BV, DJ, FanOut, GHZ, Grover, GroverWeakMeasurement,
                 MagicStateDistillation, ModularMultiplier, Multiplexer, QAE,
                 QAOA, QFT, QFTAdder, QPE, RepeatUntilSuccess, RippleCarryAdder,
                 Shor, Simon, SyndromeMeasurementAndCorrection, Teleportation,
                 VQEAnsatz, WState>;

/// Owns a validated benchmark and its canonical manifest metadata.
struct ParsedBenchmark {
  BenchmarkInstance instance;
  std::string benchmarkId;
  std::string caseId;
  std::string manifestJSON;
};

/// Parse an instance specification and resolve its benchmark metadata.
///
/// Returns an error for invalid JSON or unsupported parameters.
/// JSON APIs use the C numeric locale.
[[nodiscard]] MQT_CORE_BENCH_EXPORT llvm::Expected<ParsedBenchmark>
parseInstanceSpecificationJSON(
    std::string_view json,
    std::string_view source = "<instance-specification>");

/// Return the fixed benchmark registry as canonical JSON.
[[nodiscard]] MQT_CORE_BENCH_EXPORT std::string listBenchmarksJSON();

/// Return the instance specification schema for a benchmark as canonical JSON.
[[nodiscard]] MQT_CORE_BENCH_EXPORT llvm::Expected<std::string>
describeBenchmarkJSON(std::string_view benchmark);

/// Parse a manifest and check it against its resolved benchmark instance.
[[nodiscard]] MQT_CORE_BENCH_EXPORT llvm::Expected<ParsedBenchmark>
parseManifestJSON(std::string_view json,
                  std::string_view source = "<manifest>");

/// Return the canonical instance specification JSON of a benchmark.
[[nodiscard]] MQT_CORE_BENCH_EXPORT std::string
toInstanceSpecificationJSON(const BenchmarkInstance& benchmark);

/// Return the canonical manifest JSON of a benchmark.
[[nodiscard]] MQT_CORE_BENCH_EXPORT std::string
toManifestJSON(const BenchmarkInstance& benchmark);

/// Return the stable semantic case ID of a benchmark.
[[nodiscard]] MQT_CORE_BENCH_EXPORT std::string
caseId(const BenchmarkInstance& benchmark);

/// Parse sampled outcomes from a counts document.
[[nodiscard]] MQT_CORE_BENCH_EXPORT llvm::Expected<Counts>
countsFromJSON(std::string_view text, std::string_view source = "<counts>");

/// Evaluate a counts document against a benchmark manifest.
///
/// Returns an error if the benchmark has no evaluation reference.
[[nodiscard]] MQT_CORE_BENCH_EXPORT llvm::Expected<std::string>
evaluateJSON(std::string_view manifest, std::string_view counts,
             std::string_view manifestSource = "<manifest>",
             std::string_view countsSource = "<counts>");

} // namespace mqt::bench
