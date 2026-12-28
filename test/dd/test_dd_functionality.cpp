/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/Complex.hpp"
#include "dd/ComplexNumbers.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"
#include "dd/StateGeneration.hpp"

#include "DDPackageInternals.hpp"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <map>
#include <numbers>
#include <random>
#include <string>
#include <system_error>
#include <vector>

using mqt::test::errorCode;
using mqt::test::value;

namespace dd {

TEST(DDHistogram, ProjectsEntangledStateWithoutChangingIt) {
  auto packageOwner = value(dd::Package::create(3));
  auto& package = *packageOwner;
  const CVec amplitudes{
      {0., 0.},  {0.1, 0.2}, {0.2, 0.1}, {0.3, 0.},
      {0., 0.4}, {0.5, 0.},  {0., 0.6},  {0.2, 0.},
  };
  // Squared amplitudes sum to one; hidden qubits have different suffixes.
  const auto state = value(makeStateFromVector(amplitudes, package));
  const auto original = value(getVector(state));
  const std::vector<SamplingOutput> outputs{Qubit{0}, true, Qubit{2}, Qubit{0}};
  std::map<std::string, double> probabilities;
  for (size_t i = 0; i < amplitudes.size(); ++i) {
    std::string key{'0', '1', '0', '0'};
    key[0] = key[3] = (i & 1U) != 0 ? '1' : '0';
    key[2] = (i & 4U) != 0 ? '1' : '0';
    probabilities[key] += std::norm(amplitudes[i]);
  }
  constexpr size_t shots = 32768;
  std::mt19937_64 rng(17);
  const auto counts = value(Package::sampleCounts(state, outputs, shots, rng));
  size_t total = 0;
  for (const auto& [key, count] : counts) {
    ASSERT_TRUE(probabilities.contains(key));
    const auto probability = probabilities.at(key);
    EXPECT_NEAR(static_cast<double>(count), shots * probability,
                (6 * std::sqrt(shots * probability * (1 - probability))) + 1);
    total += count;
  }
  EXPECT_EQ(total, shots);
  EXPECT_EQ(value(getVector(state)), original);
  EXPECT_TRUE(value(Package::sampleCounts(state, outputs, 0, rng)).empty());
  EXPECT_EQ(value(Package::sampleCounts(state, {}, shots, rng)),
            (std::map<std::string, size_t>{{"", shots}}));
  const std::vector<SamplingOutput> invalid{Qubit{3}};
  EXPECT_EQ(
      errorCode([&] { return Package::sampleCounts(state, invalid, 1, rng); }),
      std::errc::invalid_argument);
  package.decRef(state);
}

TEST(DDHistogram, RechecksNormalizationWhenEitherWeightChanges) {
  vNode child{};
  child.e.fill(vEdge::one());
  vNode root{};
  root.v = 1;
  const vEdge state{&root, Complex::one()};
  const std::vector<SamplingOutput> outputs{Qubit{0}};
  std::mt19937_64 rng(17);
  for (size_t bit = 0; bit < RADIX; ++bit) {
    root.e.fill(vEdge::zero());
    root.e[bit] = {&child, Complex::one()};
    EXPECT_EQ(errorCode([&] {
                return Package::sampleCounts(state, outputs, 1, rng);
              }),
              std::errc::argument_out_of_domain);
  }
}

TEST(DDHistogram, SamplesWideCorrelatedAndIndependentBits) {
  auto packageOwner = value(dd::Package::create(128));
  auto& package = *packageOwner;
  const auto ghz = value(makeGHZState(128, package));
  std::vector<SamplingOutput> outputs;
  for (size_t i = 128; i > 0; --i) {
    outputs.emplace_back(static_cast<Qubit>(i - 1));
  }
  std::mt19937_64 rng(17);
  const auto counts = value(Package::sampleCounts(ghz, outputs, 1000000, rng));
  ASSERT_EQ(counts.size(), 2);
  EXPECT_NEAR(static_cast<double>(counts.at(std::string(128, '0'))), 500000.,
              3000.);
  EXPECT_EQ(counts.at(std::string(128, '0')) + counts.at(std::string(128, '1')),
            1000000);
  rng.seed(17);
  EXPECT_EQ(value(Package::sampleCounts(ghz, outputs, 1000000, rng)), counts);
  package.decRef(ghz);

  const auto uniform = value(makeBasisState(
      24, std::vector<BasisStates>(24, BasisStates::plus), package));
  outputs.resize(24);
  for (size_t i = 0; i < outputs.size(); ++i) {
    outputs[i] = static_cast<Qubit>(i);
  }
  constexpr size_t shots = 4096;
  const auto independent =
      value(Package::sampleCounts(uniform, outputs, shots, rng));
  size_t total = 0;
  std::vector<size_t> ones(24);
  std::map<std::string, size_t> prefixes;
  for (const auto& [key, count] : independent) {
    ASSERT_EQ(key.size(), 24);
    total += count;
    prefixes[key.substr(0, 4)] += count;
    for (size_t i = 0; i < key.size(); ++i) {
      ones[i] += key[i] == '1' ? count : 0;
    }
  }
  EXPECT_EQ(total, shots);
  for (const auto count : ones) {
    EXPECT_NEAR(static_cast<double>(count), shots / 2.,
                6 * std::sqrt(shots / 4.));
  }
  ASSERT_EQ(prefixes.size(), 16);
  for (const auto& [prefix, count] : prefixes) {
    EXPECT_NEAR(static_cast<double>(count), shots / 16.,
                6 * std::sqrt(shots * 15. / 256.));
  }
  package.decRef(uniform);
}

TEST(DDGateConstruction, AppliesGlobalPhase) {
  auto packageOwner = value(Package::create(1));
  auto& package = *packageOwner;
  auto state = value(makeZeroState(1, package));

  package.applyGlobalPhase(state, std::numbers::pi / 2.);
  EXPECT_EQ(package.referenceCount(state), 1U);
  const auto vector = value(dd::getVector(state));

  ASSERT_EQ(vector.size(), 2);
  EXPECT_NEAR(vector[0].real(), 0., ComplexNumbers::tolerance());
  EXPECT_NEAR(vector[0].imag(), 1., ComplexNumbers::tolerance());
  EXPECT_EQ(vector[1], std::complex<fp>{});

  package.garbageCollect(true);
  state = package.applyOperation(Package::makeIdent(), state);
  EXPECT_EQ(value(dd::getVector(state)), vector);
  package.decRef(state);
  package.garbageCollect(true);
  EXPECT_EQ(PackageInternals::vUniqueTable(package).getNumEntries(), 0);
  EXPECT_EQ(PackageInternals::mUniqueTable(package).getNumEntries(), 0);
  EXPECT_EQ(PackageInternals::cUniqueTable(package).getStats().numEntries, 0);
}

TEST(DDGateConstruction, ScalarGlobalPhaseSurvivesCollection) {
  auto packageOwner = value(Package::create(0));
  auto& package = *packageOwner;
  auto state = vEdge::one();
  package.applyGlobalPhase(state, 0.3);
  package.garbageCollect(true);
  EXPECT_NEAR(
      std::abs(value(dd::getVector(state)).front() - std::polar(1., 0.3)), 0.,
      ComplexNumbers::tolerance());
  package.decRef(state);
  package.garbageCollect(true);
}

TEST(DDGateConstruction, VectorKroneckerWithTerminal) {
  constexpr std::size_t nq = 1;
  constexpr auto root = vEdge::one();
  auto packageOwner = value(Package::create(nq));
  auto& package = *packageOwner;

  const auto zeroState = value(makeZeroState(nq, package));
  const auto extendedRoot = value(package.kronecker(zeroState, root, 0));
  EXPECT_EQ(zeroState, extendedRoot);

  package.decRef(zeroState);
  package.garbageCollect(true);

  EXPECT_EQ(PackageInternals::vUniqueTable(package).getNumEntries(), 0);
  EXPECT_EQ(PackageInternals::mUniqueTable(package).getNumEntries(), 0);
  EXPECT_EQ(PackageInternals::cUniqueTable(package).getStats().numEntries, 0);
}

} // namespace dd
