/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/WState.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "dd/StateGeneration.hpp"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"

#include "gtest/gtest.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Support/LLVM.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <string>
#include <utility>

namespace mqt::bench {

TEST(GenerateProgramTest, WStatePreservesCoherenceAndStructuredLoops) {
  for (const size_t qubits : {1U, 3U, 7U, 16U, 17U}) {
    const auto benchmark = llvm::cantFail(WState::create({.qubits = qubits}));
    auto qc = generate(benchmark);
    ASSERT_TRUE(mlir::succeeded(qc));
    if (qubits > 1) {
      EXPECT_GT(test::countOps<mlir::scf::ForOp>(qc->module()), 0U);
    }
    auto qco = qc->copy().intoQCO();
    ASSERT_TRUE(mlir::succeeded(qco));
    const auto before = qco->str();
    auto packageOwner = llvm::cantFail(dd::Package::create(0));
    auto& package = *packageOwner;
    const auto root = mlir::qco::simulateStatevector(
        mlir::mqt::getEntryPoint(qco->module()), package);
    ASSERT_TRUE(mlir::succeeded(root));
    EXPECT_EQ(qco->str(), before);
    ASSERT_TRUE(mlir::succeeded(qco->runPassPipeline(
        "func.func(quantum-loop-unroll),canonicalize,cse")));
    const auto info = qco->inspect();
    ASSERT_TRUE(info.depth);
    // Initial X, one controlled rotation and CX per level, then readout.
    EXPECT_LE(*info.depth, 2U + 2U * std::bit_width(qubits - 1));
    qco.reset();
    EXPECT_NEAR(package.fidelity(
                    *root, llvm::cantFail(dd::makeWState(qubits, package))),
                1., 1e-10);
    for (size_t wire = 0; wire < qubits; ++wire) {
      auto outcome = std::string(qubits, '0');
      outcome[qubits - wire - 1] = '1';
      const auto amplitude =
          llvm::cantFail(root->getValueByPath(qubits, outcome));
      EXPECT_NEAR(amplitude.real(), 1. / std::sqrt(static_cast<double>(qubits)),
                  1e-10);
      EXPECT_NEAR(amplitude.imag(), 0., 1e-10);
    }
    test::expectJeffRoundTrip(std::move(*qc));
    test::expectSamplingMatchesReference(benchmark);
  }
}

TEST(GenerateProgramTest, Simulates1024QubitWStateWithoutDenseExtraction) {
  constexpr size_t qubits = 1024;
  const auto benchmark = llvm::cantFail(WState::create({.qubits = qubits}));
  auto qc = generate(benchmark);
  ASSERT_TRUE(mlir::succeeded(qc));
  // One structured loop per level, independent of the number of splits.
  EXPECT_LT(test::countOperations(qc->module()), 16U * std::bit_width(qubits));
  auto program = std::move(*qc).intoQCO();
  ASSERT_TRUE(mlir::succeeded(program));
  auto qco = test::roundTripQCOThroughJeff(std::move(*program));
  auto packageOwner = llvm::cantFail(dd::Package::create(0));
  auto& package = *packageOwner;
  const auto root = mlir::qco::simulateStatevector(
      mlir::mqt::getEntryPoint(qco.module()), package);
  ASSERT_TRUE(mlir::succeeded(root));
  EXPECT_EQ(package.qubits(), qubits);
  EXPECT_NEAR(
      package.fidelity(*root, llvm::cantFail(dd::makeWState(qubits, package))),
      1., 1e-8);
  EXPECT_NEAR(package.innerProduct(*root, *root).r, 1., 1e-8);
  for (const size_t index : {size_t{0}, qubits / 2, qubits - 1}) {
    auto outcome = std::string(qubits, '0');
    outcome[index] = '1';
    const auto amplitude =
        llvm::cantFail(root->getValueByPath(qubits, outcome));
    EXPECT_NEAR(amplitude.real(), 1. / std::sqrt(static_cast<double>(qubits)),
                1e-8);
    EXPECT_NEAR(amplitude.imag(), 0., 1e-8);
  }
}

} // namespace mqt::bench
