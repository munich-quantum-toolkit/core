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
#include "bench/VQEAnsatz.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "dd/Pauli.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "mlir/IR/Diagnostics.h"

#include "llvm/Support/LogicalResult.h"

#include <complex>
#include <cstddef>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace mqt::bench {

using ::mqt::test::value;
using std::numbers::pi;

static void expectTrialState(VQEAnsatzOptions options,
                             const std::vector<double>& thetas,
                             const dd::CVec& expected) {
  auto program = value(test::generateQCO(value(VQEAnsatz::create(options))));
  ASSERT_TRUE(mlir::succeeded(program.bindParameters({{"thetas", thetas}})));
  auto packageOwner = value(dd::Package::create(0));
  auto& package = *packageOwner;
  auto state = value(mlir::qco::simulateStatevector(
      mlir::mqt::getEntryPoint(program.module()), package));
  const auto actual = value(dd::getVector(state));
  package.decRef(state);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t index = 0; index < actual.size(); ++index) {
    EXPECT_NEAR(std::abs(actual[index] - expected[index]), 0., 1e-12);
  }
}

TEST(GenerateProgramTest, VQEAnsatzPreservesRelativePhasesAndWireOrder) {
  // The first layer prepares GHZ. The second gives (|110> - |011>)/sqrt(2)
  // before the final rotation on qubit zero.
  expectTrialState({.qubits = 3, .depth = 2},
                   {pi / 2., 0., 0., 0., pi, 0., -pi / 2., 0., 0.},
                   {0., 0., -0.5, -0.5, 0., 0., 0.5, -0.5});
  // RX(pi) followed by the circular pattern's single CX prepares -i|11>.
  expectTrialState(
      {
          .qubits = 2,
          .rotation = VQERotation::RX,
          .entanglement = VQEEntanglement::Circular,
      },
      {pi, 0., 0., 0.}, {0., 0., 0., {0., -1.}});
  // RZ(pi/2) on one half of a Bell pair changes its relative phase to i.
  expectTrialState({.qubits = 2, .rotation = VQERotation::RYRZ},
                   {pi / 2., 0., 0., 0., 0., 0., 0., pi / 2.},
                   {{0.5, -0.5}, 0., 0., {0.5, 0.5}});
  expectTrialState({.qubits = 1, .rotation = VQERotation::RZRYRZ},
                   {pi, pi / 2., pi / 2., 0., 0., 0.},
                   {{-0.5, -0.5}, {0.5, -0.5}});
}

TEST(GenerateProgramTest, VQEAnsatzEntanglesInCircuitOrder) {
  const auto check = [](VQEEntanglement pattern, const char* outcome,
                        size_t cnots) {
    SCOPED_TRACE(static_cast<int>(pattern));
    const auto benchmark =
        value(VQEAnsatz::create({.qubits = 4, .entanglement = pattern}));
    auto program = value(test::generateQCO(benchmark));
    const std::vector<double> angles{pi, 0., 0., pi, 0., 0., 0., 0.};
    ASSERT_TRUE(mlir::succeeded(program.bindParameters({{"thetas", angles}})));
    const auto counts = value(
        mlir::qco::sample(mlir::mqt::getEntryPoint(program.module()), 1, 17));
    EXPECT_EQ(counts, (Counts{{outcome, 1}}));
    const auto info = program.inspect();
    EXPECT_EQ(info.numGates - info.numSingleQubitGates,
              info.gateCounts.at("cx"));
    EXPECT_EQ(value(mlir::qco::inspectGates(
                        mlir::mqt::getEntryPoint(program.module())))
                  .numMultiQubitGates,
              cnots);
  };
  // Starting from |1001>, full and reverse linear give the same state
  // but represent different routing workloads.
  check(VQEEntanglement::Linear, "0111", 3);
  check(VQEEntanglement::ReverseLinear, "1011", 3);
  check(VQEEntanglement::Circular, "1000", 4);
  check(VQEEntanglement::Pairwise, "1111", 3);
  check(VQEEntanglement::Full, "1011", 6);
}

TEST(GenerateProgramTest, EvaluatesVQEAnsatzTrialEnergies) {
  const auto benchmark = value(VQEAnsatz::create({.qubits = 2}));
  auto qco = test::roundTripQCOThroughJeff(value(test::generateQCO(benchmark)));
  const std::vector<dd::PauliObservable> observables{
      {
          {.paulis = "XX", .coefficient = -1.},
          {.paulis = "ZZ", .coefficient = -1.},
      },
  };
  // The two angles prepare |00> and (|00> + |11>)/sqrt(2), respectively.
  for (const auto& [angle, energy] : {
           std::pair{0., -1.},
           std::pair{pi / 2., -2.},
       }) {
    SCOPED_TRACE(angle);
    auto bound = qco.copy();
    const std::vector<double> thetas{angle, 0., 0., 0.};
    ASSERT_TRUE(mlir::succeeded(bound.bindParameters({{"thetas", thetas}})));
    const auto expectations = value(mlir::qco::expectationValues(
        mlir::mqt::getEntryPoint(bound.module()), observables));
    ASSERT_EQ(expectations.size(), 1U);
    EXPECT_NEAR(expectations.front(), energy, 1e-12);
  }
}

TEST(GenerateProgramTest, SamplesBoundVQEAnsatzAfterJeffRoundTrip) {
  for (const size_t qubits : {1U, 3U}) {
    SCOPED_TRACE(qubits);
    const auto benchmark =
        value(VQEAnsatz::create({.qubits = qubits, .depth = 2}));
    auto program = value(test::generateQCO(benchmark));
    // On three qubits the two layers give |101> and |110>, then |001>.
    const auto thetas = qubits == 1
                            ? std::vector{pi / 4., pi / 4., pi / 2.}
                            : std::vector(benchmark.numParameters(), pi);
    ASSERT_TRUE(mlir::succeeded(program.bindParameters({{"thetas", thetas}})));
    auto qco = test::roundTripQCOThroughJeff(std::move(program));
    const auto counts =
        value(mlir::qco::sample(mlir::mqt::getEntryPoint(qco.module()), 1, 17));
    EXPECT_EQ(counts, (Counts{{qubits == 1 ? "1" : "001", 1}}));
  }
}

TEST(GenerateProgramTest, SerializesWideVQEAnsatzWithCompactLoops) {
  VQEAnsatzOptions options{
      .qubits = 1'024,
      .depth = 1'000'000'000,
      .rotation = VQERotation::RZRYRZ,
      .entanglement = VQEEntanglement::Full,
  };
  test::expectStructuredCircuit(value(VQEAnsatz::create(options)));
  options.depth = 500'000;
  const auto wide = value(VQEAnsatz::create(options));
  test::expectJeffRoundTrip(value(generate(wide)));

  // Even at depth one, the angle input can exceed the jeff array limit.
  auto oversized = value(
      test::generateQCO(value(VQEAnsatz::create({.qubits = 1'073'741'824}))));
  const auto context = oversized.context();
  std::string diagnostic;
  mlir::ScopedDiagnosticHandler handler(
      context.get(),
      [&](mlir::Diagnostic& error) { diagnostic += error.str(); });
  EXPECT_TRUE(mlir::failed(std::move(oversized).intoJeff()));
  EXPECT_NE(diagnostic.find("exceeds the jeff i32 limit"), std::string::npos)
      << diagnostic;
}

} // namespace mqt::bench
