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

#include "bench/Evaluation.hpp"
#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <cstddef>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace mqt::bench::test {

/// Fold emitted arithmetic with concrete loop arguments, without running
/// the quantum circuit.
[[nodiscard]] inline mlir::Attribute evaluateArithmetic(
    mlir::Value value,
    const llvm::DenseMap<mlir::Value, mlir::Attribute>& arguments) {
  if (const auto found = arguments.find(value); found != arguments.end()) {
    return found->second;
  }
  auto* operation = value.getDefiningOp();
  if (operation == nullptr) {
    ADD_FAILURE() << "Missing concrete arithmetic argument";
    return {};
  }
  llvm::SmallVector<mlir::Attribute> operands;
  for (auto operand : operation->getOperands()) {
    auto attribute = evaluateArithmetic(operand, arguments);
    if (!attribute) {
      return {};
    }
    operands.push_back(attribute);
  }
  llvm::SmallVector<mlir::OpFoldResult> results;
  if (mlir::failed(operation->fold(operands, results)) || results.size() != 1) {
    ADD_FAILURE() << "Cannot fold "
                  << operation->getName().getStringRef().str();
    return {};
  }
  if (auto attribute = llvm::dyn_cast<mlir::Attribute>(results.front())) {
    return attribute;
  }
  return evaluateArithmetic(llvm::cast<mlir::Value>(results.front()),
                            arguments);
}

template <class Benchmark>
[[nodiscard]] mlir::FailureOr<mlir::QCOProgram>
generateQCO(const Benchmark& benchmark) {
  auto program = generate(benchmark);
  if (mlir::failed(program)) {
    return mlir::failure();
  }
  return std::move(*program).intoQCO();
}

/// Remove the one classical output so the sampler reads every wire.
[[nodiscard]] inline mlir::FailureOr<Counts>
sampleAllWires(mlir::QCOProgram program, size_t shots) {
  auto entry = mlir::mqt::getEntryPoint(program.module());
  entry.front().getTerminator()->setOperands({});
  if (mlir::failed(entry.eraseResult(0)) ||
      mlir::failed(mlir::verify(program.module()))) {
    return mlir::failure();
  }
  return mlir::qco::sample(entry, shots, 17);
}

template <class Benchmark>
void expectSamplingMatchesReference(const Benchmark& benchmark,
                                    double tolerance = 0.03) {
  auto program = generateQCO(benchmark);
  ASSERT_TRUE(mlir::succeeded(program));
  constexpr size_t shots = 16'384;
  auto counts =
      mlir::qco::sample(mlir::mqt::getEntryPoint(program->module()), shots, 17);
  ASSERT_TRUE(mlir::succeeded(counts));
  EXPECT_LT(llvm::cantFail(benchmark.evaluate(*counts)).totalVariationDistance,
            tolerance);
}

template <class Op> [[nodiscard]] size_t countOps(mlir::ModuleOp moduleOp) {
  size_t count = 0;
  moduleOp.walk([&count](Op /*unused*/) { ++count; });
  return count;
}

[[nodiscard]] inline size_t countOperations(mlir::ModuleOp moduleOp) {
  size_t count = 0;
  moduleOp.walk([&count](mlir::Operation* /*unused*/) { ++count; });
  return count;
}

[[nodiscard]] inline std::string alternatingBits(size_t width = 512) {
  std::string bits(width, '0');
  for (size_t index = 0; index < bits.size(); index += 2) {
    bits[index] = '1';
  }
  return bits;
}

template <class Benchmark>
mlir::QCProgram expectStructuredCircuit(const Benchmark& benchmark,
                                        size_t maxOps = 100) {
  auto program = ::mqt::test::value(generate(benchmark));
  EXPECT_GT(countOps<mlir::scf::ForOp>(program.module()), 0U);
  EXPECT_LT(countOperations(program.module()), maxOps);
  return program;
}

[[nodiscard]] inline mlir::QCOProgram
roundTripQCOThroughJeff(mlir::QCOProgram&& program) {
  using ::mqt::test::value;
  auto jeff = value(std::move(program).intoJeff());
  auto restored = value(mlir::JeffProgram::fromBytes(jeff.toBytes()));
  return value(std::move(restored).intoQCO());
}

[[nodiscard]] inline std::vector<std::byte>
compileJeffBytes(mlir::QCProgram&& program) {
  auto compiled = ::mqt::test::value(
      mlir::runDefaultPipeline(std::move(program), mlir::ProgramFormat::Jeff));
  return std::get<mlir::JeffProgram>(compiled).toBytes();
}

/// Check the same circuit before compilation and after importing the JEFF
/// payload.
inline void
checkDirectAndCompiled(mlir::QCProgram program,
                       llvm::function_ref<void(mlir::QCOProgram)> check) {
  using ::mqt::test::value;
  {
    SCOPED_TRACE("direct QCO");
    check(value(program.copy().intoQCO()));
  }
  SCOPED_TRACE("compiled JEFF");
  auto restored =
      value(mlir::JeffProgram::fromBytes(compileJeffBytes(std::move(program))));
  check(value(std::move(restored).intoQCO()));
}

/// Check the first two retry probabilities and sample the final outputs.
[[nodiscard]] inline Counts sampleRetries(const mlir::QCOProgram& program,
                                          double first, double second,
                                          size_t shots) {
  auto entry = mlir::mqt::getEntryPoint(program.module());
  mlir::ScopedDiagnosticHandler handler(
      entry.getContext(), [](mlir::Diagnostic& diagnostic) {
        EXPECT_NE(diagnostic.str().find("while-iteration limit"),
                  std::string::npos);
      });
  const auto timedOut = [&](size_t seed, size_t retries) {
    std::mt19937_64 rng(seed);
    return mlir::failed(
        mlir::qco::simulateOutputs(entry, rng, mlir::qco::DDArgumentBindings{},
                                   {.maxWhileIterations = retries}));
  };
  constexpr size_t trials = 512;
  size_t once = 0;
  size_t twice = 0;
  for (size_t seed = 0; seed < trials; ++seed) {
    // Replay the same draws only when the first attempt failed.
    if (timedOut(seed, 0)) {
      ++once;
      twice += static_cast<size_t>(timedOut(seed, 1));
    }
  }
  EXPECT_GT(twice, 0U);
  EXPECT_LT(twice, once);
  EXPECT_NEAR(static_cast<double>(once) / trials, first, 0.1);
  EXPECT_NEAR(static_cast<double>(twice) / trials, second, 0.1);
  return ::mqt::test::value(
      mlir::qco::sample(entry, shots, 17, mlir::qco::DDArgumentBindings{},
                        nullptr, {.maxWhileIterations = 512}));
}

inline void expectJeffRoundTrip(const std::vector<std::byte>& bytes) {
  ASSERT_FALSE(bytes.empty());
  auto restored = mlir::JeffProgram::fromBytes(bytes);
  MQT_ASSERT_SUCCESS(restored);
  EXPECT_EQ(restored->toBytes(), bytes);
}

inline void expectJeffRoundTrip(mlir::QCProgram&& program) {
  expectJeffRoundTrip(compileJeffBytes(std::move(program)));
}

/// Check the signed 32-bit loop bound in `jeff` and return the oversized
/// program’s statistics.
template <class Benchmark>
mlir::QuantumProgramInfo expectJeffLoopLimit(const Benchmark& largest,
                                             const Benchmark& oversized,
                                             size_t maxOps = 100) {
  expectJeffRoundTrip(expectStructuredCircuit(largest, maxOps));
  auto program = ::mqt::test::value(generateQCO(oversized));
  auto info = program.inspect();
  EXPECT_TRUE(mlir::failed(std::move(program).intoJeff()));
  return info;
}

} // namespace mqt::bench::test
