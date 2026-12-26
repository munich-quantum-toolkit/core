/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/bench/Generate.h"

#include "bench/JSON.hpp"
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetCompilation.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/bench/Routing.h"

#include "programs/Programs.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <string_view>
#include <utility>
#include <variant>

namespace mqt::bench {

using namespace mlir;

[[nodiscard]] static FailureOr<QCProgram> buildProgram(
    const llvm::StringRef name,
    const llvm::function_ref<SmallVector<Value>(qc::QCProgramBuilder&)>& emit) {
  auto context = createCompilerContext();
  qc::QCProgramBuilder builder(context.get());
  auto results = emit(builder);
  if (results.empty()) {
    return failure();
  }
  auto program = QCProgram::fromModule(context, builder.finalize(results));
  if (failed(program) || failed(program->cleanup())) {
    llvm::errs() << name << ": failed to clean up the module\n";
    return failure();
  }
  return program;
}

#define MQT_BENCHMARK_FAMILY(TYPE, STEM, ID, DEFINITION_VERSION)               \
  FailureOr<QCProgram> generate(const TYPE& benchmark) {                       \
    return buildProgram(ID, [&](qc::QCProgramBuilder& builder) {               \
      return STEM(builder, benchmark);                                         \
    });                                                                        \
  }
#include "bench/BenchmarkFamilies.inc"

llvm::Expected<RoutingBenchmark>
generateRoutingBenchmark(const CompilerTarget& target, int64_t depth,
                         uint64_t seed, int64_t swaps) {
  if (depth <= 0 || swaps < 0 || swaps > depth / 6) {
    return llvm::createStringError(
        "Routing requires positive depth and six layers per requested SWAP");
  }
  auto placement = getPlacementTarget(target);
  if (!placement) {
    return placement.takeError();
  }
  auto context = createCompilerContext();
  qc::QCProgramBuilder builder(context.get());
  auto route = routing(builder, *placement, depth, seed, swaps);
  if (!route) {
    return route.takeError();
  }
  return RoutingBenchmark{
      QCProgram::fromBuiltModule(context, builder.finalize()),
      target,
      depth,
      seed,
      std::move(route->initialLayout),
      std::move(route->swaps),
  };
}

QCProgram generate(const RoutingBenchmark& benchmark) {
  return benchmark.program.copy();
}

FailureOr<GeneratedBenchmark>
generate(const std::string_view instanceSpecificationJSON,
         const std::string_view source) {
  auto parsed =
      parseInstanceSpecificationJSON(instanceSpecificationJSON, source);
  if (!parsed) {
    llvm::errs() << llvm::toString(parsed.takeError()) << '\n';
    return failure();
  }
  auto program =
      std::visit([](const auto& benchmark) { return generate(benchmark); },
                 parsed->instance);
  if (failed(program)) {
    return failure();
  }
  return GeneratedBenchmark{
      .benchmarkId = std::move(parsed->benchmarkId),
      .caseId = std::move(parsed->caseId),
      .manifestJSON = std::move(parsed->manifestJSON),
      .program = std::move(*program),
  };
}

} // namespace mqt::bench
