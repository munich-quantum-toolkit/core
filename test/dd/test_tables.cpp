/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "dd/CachedEdge.hpp"
#include "dd/Complex.hpp"
#include "dd/ComplexNumbers.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/ComputeTable.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/DDpackageConfig.hpp"
#include "dd/Edge.hpp"
#include "dd/MemoryManager.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"
#include "dd/StateGeneration.hpp"
#include "dd/UniqueTable.hpp"

#include "DDPackageInternals.hpp"
#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <system_error>
#include <utility>
#include <vector>

using mqt::test::errorCode;
using mqt::test::value;

using namespace dd;
TEST(DDTableTest, MemoryManagerRejectsOverflowingInitialSlab) {
  const auto entries = (std::numeric_limits<size_t>::max() / sizeof(vNode)) + 1;
  EXPECT_DEATH(static_cast<void>(MemoryManager::create<vNode>(entries)),
               "DD allocation size overflow");
}

TEST(DDTableTest, CachedAdditionKeepsDistinctOperandsInOneBucket) {
  auto table =
      value(ComputeTable<mCachedEdge(mCachedEdge, mCachedEdge)>::create(1));
  const auto tiny = ComplexNumbers::tolerance() / 8.;
  const auto left = mCachedEdge::one();
  const auto right = mCachedEdge::terminal(ComplexValue{tiny});
  const auto different = mCachedEdge::terminal(ComplexValue{2. * tiny});
  const auto signedZero = mCachedEdge::terminal(ComplexValue{tiny, -0.});
  EXPECT_EQ(std::hash<mCachedEdge>{}(right),
            std::hash<mCachedEdge>{}(signedZero));
  table.insert(left, right, right);
  ASSERT_NE(table.lookup(left, signedZero), nullptr);
  EXPECT_EQ(table.lookup(left, different), nullptr);
}

TEST(DDTableTest, ExactEdgeKeysKeepSmallRootComponents) {
  auto dd = value(Package::create(0));
  const auto unit = mEdge::one();
  const auto tiny = ComplexNumbers::tolerance() / 8.;
  const mEdge shifted{unit.p, dd->cn.lookupRoot({1., tiny})};
  EXPECT_NE(unit, shifted);
  EXPECT_TRUE(unit.approximatelyEquals(shifted));
}

TEST(DDTableTest, CanonicalHashesAreIndependentOfAllocationAddresses) {
  auto firstOwner = value(Package::create(2));
  auto& first = *firstOwner;
  auto secondOwner = value(Package::create(2));
  auto& second = *secondOwner;
  const CVec amplitudes{{0.3, 0.2}, {0.4, -0.1}, {0.5, 0.1}, {0.6, -0.2}};
  const auto left = value(makeStateFromVector(amplitudes, first));
  const auto right = value(makeStateFromVector(amplitudes, second));
  ASSERT_NE(left.p, right.p);
  ASSERT_NE(left.w, right.w);
  EXPECT_EQ(left.p->id, right.p->id);
  EXPECT_EQ(std::hash<Complex>{}(left.w), std::hash<Complex>{}(right.w));
  EXPECT_EQ(std::hash<vEdge>{}(left), std::hash<vEdge>{}(right));
  EXPECT_EQ(
      std::hash<vCachedEdge>{}(vCachedEdge{left.p, ComplexValue{left.w}}),
      std::hash<vCachedEdge>{}(vCachedEdge{right.p, ComplexValue{right.w}}));
  const auto binary =
      value(ComputeTable<vCachedEdge(vNode*, vNode*)>::create(64));
  const auto unary = value(ComputeTable<vCachedEdge(vNode*)>::create(64));
  EXPECT_EQ(binary.hash(left.p, left.p), binary.hash(right.p, right.p));
  EXPECT_EQ(unary.hash(left.p), unary.hash(right.p));
  const GateMatrix gate{1., 2., 3., 4.};
  const auto leftMatrix =
      value(first.makeGateDD(gate, std::array<Qubit, 1>{0}));
  const auto rightMatrix =
      value(second.makeGateDD(gate, std::array<Qubit, 1>{0}));
  ASSERT_NE(leftMatrix.p, rightMatrix.p);
  EXPECT_EQ(leftMatrix.p->id, rightMatrix.p->id);
  EXPECT_EQ(std::hash<mEdge>{}(leftMatrix), std::hash<mEdge>{}(rightMatrix));
  const auto matrixVector =
      value(ComputeTable<vCachedEdge(mNode*, vNode*)>::create(64));
  EXPECT_EQ(matrixVector.hash(leftMatrix.p, left.p),
            matrixVector.hash(rightMatrix.p, right.p));

  const auto priorId = left.p->id;
  const auto* priorSlot = left.p;
  first.decRef(left);
  first.garbageCollect(true);
  const auto replacement =
      value(makeStateFromVector(CVec{1., 2., 3., 4.}, first));
  if (replacement.p == priorSlot) {
    EXPECT_EQ(replacement.p->id, priorId);
  }
  first.reset();
  const auto fresh = value(makeStateFromVector(amplitudes, first));
  EXPECT_EQ(fresh.p->id, right.p->id);

  auto reuseOwner = value(Package::create(1));
  auto& reuse = *reuseOwner;
  const auto old = value(makeStateFromVector(CVec{0.3, 0.4}, reuse));
  const auto* oldSlot = old.p;
  const auto oldId = old.p->id;
  reuse.decRef(old);
  reuse.garbageCollect(true);
  const auto next = value(makeStateFromVector(CVec{0.5, 0.6}, reuse));
  EXPECT_EQ(next.p, oldSlot);
  EXPECT_EQ(next.p->id, oldId);
}

TEST(DDTableTest, RehashPreservesCanonicalNodesAndOwnedRoots) {
  DDPackageConfig config;
  config.utVecNumBucket = 2;
  config.utMatNumBucket = 2;
  config.utMaxNumBucket = 16;
  auto packageOwner = value(Package::create(2, config));
  auto& package = *packageOwner;
  std::vector<vEdge> states;
  std::vector<mEdge> gates;
  for (size_t i = 1; i <= 40; ++i) {
    const auto angle = static_cast<double>(i) / 100.;
    states.push_back(value(
        makeStateFromVector(CVec{std::cos(angle), std::sin(angle)}, package)));
    gates.push_back(value(package.makeGateDD(
        GateMatrix{
            std::cos(angle),
            -std::sin(angle),
            std::sin(angle),
            std::cos(angle),
        },
        std::array<Qubit, 1>{0})));
    package.incRef(gates.back());
  }
  value(package.resize(3));
  for (const auto* table : {
           &PackageInternals::vUniqueTable(package),
           &PackageInternals::mUniqueTable(package),
       }) {
    EXPECT_EQ(value(table->getStats(2)).numBuckets, 0);
    EXPECT_EQ(value(table->getStats(0)).numBuckets, 16);
    EXPECT_EQ(value(table->getStats(0)).numEntries, 40);
    EXPECT_EQ(value(table->getStats(1)).numBuckets, 0);
    EXPECT_EQ(value(table->getStats(1)).numEntries, 0);
  }
  package.garbageCollect(true);
  for (size_t i = 1; i <= 40; ++i) {
    const auto angle = static_cast<double>(i) / 100.;
    const auto duplicate = value(
        makeStateFromVector(CVec{std::cos(angle), std::sin(angle)}, package));
    EXPECT_EQ(duplicate, states[i - 1]);
    EXPECT_EQ(value(package.makeGateDD(
                  GateMatrix{
                      std::cos(angle),
                      -std::sin(angle),
                      std::sin(angle),
                      std::cos(angle),
                  },
                  std::array<Qubit, 1>{0})),
              gates[i - 1]);
    const auto values = value(dd::getVector(states[i - 1]));
    ASSERT_EQ(values.size(), 2);
    EXPECT_NEAR(values[0].real(), std::cos(angle), 1e-12);
    EXPECT_NEAR(values[1].real(), std::sin(angle), 1e-12);
    package.decRef(duplicate);
    package.decRef(states[i - 1]);
    package.decRef(gates[i - 1]);
  }
  package.garbageCollect(true);
  for (const auto* table : {
           &PackageInternals::vUniqueTable(package),
           &PackageInternals::mUniqueTable(package),
       }) {
    EXPECT_EQ(table->getNumEntries(), 0);
  }
  package.reset();
  for (const auto* table : {
           &PackageInternals::vUniqueTable(package),
           &PackageInternals::mUniqueTable(package),
       }) {
    EXPECT_EQ(value(table->getStats(0)).numBuckets, 16);
    EXPECT_EQ(value(table->getStats(0)).numEntries, 0);
  }
  const auto fresh = value(makeZeroState(2, package));
  EXPECT_EQ(value(dd::getVector(fresh)), (CVec{1., 0., 0., 0.}));
  package.decRef(fresh);
}

TEST(DDTableTest, InitialLevelsAndCapacityValidation) {
  auto manager = MemoryManager::create<vNode>();
  for (const auto& [initial, maximum] : {
           std::pair{0U, 4U},
           {3U, 4U},
           {4U, 0U},
           {4U, 2U},
           {4U, 6U},
       }) {
    EXPECT_EQ(errorCode([&] {
                return UniqueTable::create(
                    manager, {.nBuckets = initial, .maxBuckets = maximum});
              }),
              std::errc::invalid_argument);
    DDPackageConfig config;
    config.utVecNumBucket = initial;
    config.utMatNumBucket = 1;
    config.utMaxNumBucket = maximum;
    EXPECT_EQ(errorCode([&] { return Package::create(1, config); }),
              std::errc::invalid_argument);
    std::swap(config.utVecNumBucket, config.utMatNumBucket);
    EXPECT_EQ(errorCode([&] { return Package::create(1, config); }),
              std::errc::invalid_argument);
  }
  auto table = value(UniqueTable::create(manager, {.nVars = 1, .nBuckets = 1}));
  auto* node = manager.get<vNode>();
  node->v = 0;
  node->e = {vEdge::one(), vEdge::zero()};
  EXPECT_EQ(table.lookup(node), node);
  EXPECT_EQ(value(table.getStats(0)).numBuckets, 1);
  EXPECT_EQ(table.lookup(node), node);
  table.clear();
  EXPECT_EQ(table.getNumEntries(), 0);
}
TEST(DDTableTest, FixedCapacityUsesMatchingInitialAndMaximum) {
  auto manager = MemoryManager::create<vNode>();
  auto table = value(UniqueTable::create(
      manager, {.nVars = 1, .nBuckets = 1, .maxBuckets = 1}));
  for (const auto bit : {false, true}) {
    auto* node = manager.get<vNode>();
    node->v = 0;
    node->e = bit ? std::array{vEdge::zero(), vEdge::one()}
                  : std::array{vEdge::one(), vEdge::zero()};
    EXPECT_EQ(table.lookup(node), node);
    EXPECT_EQ(value(table.getStats(0)).numBuckets, 1);
  }
  EXPECT_EQ(table.getNumEntries(), 2);
}

TEST(DDTableTest, DefaultPackageGrowsPopulatedLevels) {
  auto packageOwner = value(Package::create(2));
  auto& package = *packageOwner;
  EXPECT_EQ(
      value(PackageInternals::vUniqueTable(package).getStats(0)).numBuckets, 0);
  package.decRef(value(makeZeroState(1, package)));
  EXPECT_EQ(
      value(PackageInternals::vUniqueTable(package).getStats(0)).numBuckets,
      64);
  for (size_t i = 1; i <= 129; ++i) {
    const auto angle = static_cast<double>(i) / 4096.;
    const auto state = value(
        makeStateFromVector(CVec{std::cos(angle), std::sin(angle)}, package));
    package.decRef(state);
  }
  EXPECT_GT(
      value(PackageInternals::vUniqueTable(package).getStats(0)).numBuckets,
      64);
  EXPECT_EQ(
      value(PackageInternals::vUniqueTable(package).getStats(1)).numBuckets, 0);
  EXPECT_EQ(
      value(PackageInternals::mUniqueTable(package).getStats(0)).numBuckets, 0);
  package.garbageCollect(true);
  EXPECT_EQ(PackageInternals::vUniqueTable(package).getNumEntries(), 0);
}

TEST(DDTableTest, UnaryCacheDistributesAlignedPointers) {
  struct alignas(64) Key {};
  std::array<Key, 64> keys{};
  auto table = value(ComputeTable<size_t(const Key*)>::create(64));
  for (size_t i = 0; i < keys.size(); ++i) {
    table.insert(&keys[i], i);
    ASSERT_NE(table.lookup(&keys[i]), nullptr);
    EXPECT_EQ(*table.lookup(&keys[i]), i);
  }
  EXPECT_GT(table.getStats().numEntries, 1);
  table.clear();
  EXPECT_EQ(table.getStats().numEntries, 0);
  for (const auto& key : keys) {
    EXPECT_EQ(table.lookup(&key), nullptr);
  }
}

TEST(DDTableTest, CollectingOnlyMatrixNodesInvalidatesMatrixVectorProducts) {
  auto package = value(Package::create(1));
  const auto state = value(makeZeroState(1, *package));
  const auto gate = value(package->makeDDFromMatrix(CVec{1., 0., 0., -1.}));
  const auto& stats =
      PackageInternals::matrixVectorMultiplication(*package).getStats();
  EXPECT_EQ(package->multiply(gate, state), state);
  ASSERT_GT(stats.numEntries, 0);
  ASSERT_TRUE(package->garbageCollect(true));
  EXPECT_EQ(stats.numEntries, 0);
  package->decRef(state);
}

TEST(DDTableTest, AdaptiveMultiplicationCachePreservesStateAcrossCollection) {
  CVec input(8);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<fp>(i + 1U) / std::sqrt(204.);
  }
  auto expected = input;
  for (size_t i = 0; i < input.size(); i += 2) {
    expected[i] = SQRT2_2 * (input[i] + input[i + 1]);
    expected[i + 1] = SQRT2_2 * (input[i] - input[i + 1]);
  }

  for (const size_t initialBuckets : {4U, 64U}) {
    auto packageOwner = value(Package::create(3));
    auto& package = *packageOwner;
    value(PackageInternals::matrixVectorMultiplication(package).resize(
        initialBuckets));
    const auto state = value(makeStateFromVector(input, package));
    const auto gate = value(
        package.makeGateDD(GateMatrix{SQRT2_2, SQRT2_2, SQRT2_2, -SQRT2_2},
                           std::array<Qubit, 1>{0}));
    package.incRef(gate);
    const auto& stats =
        PackageInternals::matrixVectorMultiplication(package).getStats();
    static_cast<void>(package.multiply(gate, state));
    ASSERT_TRUE(package.garbageCollect(true));
    EXPECT_EQ(stats.numBuckets, initialBuckets);
    for (size_t i = 0; i < 2 * initialBuckets; ++i) {
      const auto result = package.multiply(gate, state);
      EXPECT_NEAR(value(dd::getValueByIndex(result, 0)).real(),
                  expected[0].real(), 1e-12);
    }
    ASSERT_GE(stats.hits, initialBuckets);
    ASSERT_TRUE(package.garbageCollect(true));
    EXPECT_EQ(stats.numBuckets, initialBuckets == 4 ? 32 : initialBuckets);
    EXPECT_EQ(stats.numEntries, 0);
    const auto result = value(dd::getVector(package.multiply(gate, state)));
    for (size_t i = 0; i < result.size(); ++i) {
      EXPECT_NEAR(result[i].real(), expected[i].real(), 1e-12);
      EXPECT_NEAR(result[i].imag(), expected[i].imag(), 1e-12);
    }
    package.decRef(state);
    package.decRef(gate);
  }
}

TEST(DDTableTest, MemoryManagerGrowthReuseAndResetStatistics) {
  const auto check = []<class T> {
    auto manager = MemoryManager::create<T>(2);
    manager.reset();
    EXPECT_EQ(manager.getStats().numAllocations, 0);
    EXPECT_EQ(manager.getStats().numAllocated, 0);
    auto* first = manager.template get<T>();
    auto* second = manager.template get<T>();
    if constexpr (std::derived_from<T, NodeBase>) {
      EXPECT_EQ(first->flags, 0);
      EXPECT_EQ(second->flags, 0);
    }
    first->setNext(second);
    auto* third = manager.template get<T>();
    EXPECT_EQ(first->next(), second);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(first) % alignof(T), 0);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(third) % alignof(T), 0);
    if constexpr (std::derived_from<T, NodeBase>) {
      EXPECT_EQ(third->flags, 0);
    }
    const auto& stats = manager.getStats();
    EXPECT_NE(first, second);
    EXPECT_NE(first, third);
    EXPECT_NE(second, third);
    EXPECT_EQ(stats.numAllocated, 6);
    EXPECT_EQ(stats.numAllocations, 2);
    EXPECT_EQ(stats.numUsed, 3);
    manager.returnEntry(*first);
    manager.returnEntry(*second);
    EXPECT_EQ(stats.numAvailableForReuse, 2);
    EXPECT_EQ(manager.template get<T>(), second);
    EXPECT_EQ(manager.template get<T>(), first);
    EXPECT_EQ(stats.numAvailableForReuse, 0);
    EXPECT_EQ(stats.numUsed, 3);
    manager.reset();
    EXPECT_EQ(stats.numAllocated, 2);
    EXPECT_EQ(stats.numAllocations, 2);
    EXPECT_EQ(stats.numUsed, 0);
    manager.reset();
    EXPECT_EQ(stats.numAllocations, 2);
    for (size_t i = 0; i < 6; ++i) {
      EXPECT_NE(manager.template get<T>(), nullptr);
    }
    EXPECT_EQ(stats.numAllocations, 3);
    EXPECT_EQ(stats.numAllocated, 6);
    EXPECT_EQ(stats.numUsed, 6);
    manager.reset();
    EXPECT_EQ(stats.numAllocated, 2);
    EXPECT_EQ(stats.numAllocations, 3);
    EXPECT_EQ(stats.numUsed, 0);
    EXPECT_EQ(stats.numAvailableForReuse, 0);
  };
  check.operator()<vNode>();
  check.operator()<mNode>();
  check.operator()<ComplexEntry>();
}
