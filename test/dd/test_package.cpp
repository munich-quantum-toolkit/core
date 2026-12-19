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
#include "dd/Export.hpp"
#include "dd/MemoryManager.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"
#include "dd/StateGeneration.hpp"
#include "dd/UniqueTable.hpp"
#include "dd/statistics/MemoryManagerStatistics.hpp"

#include "DDPackageInternals.hpp"
#include "support/TestSupport.hpp"

#include "gmock/gmock-matchers.h"
#include "gtest/gtest.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

using mqt::test::errorCode;
using mqt::test::errorMessage;
using mqt::test::ScopedEnvironmentVariable;
using mqt::test::TemporaryDirectory;
using mqt::test::value;

namespace dd {
namespace {
template <class Node> void checkDotFile(const Edge<Node>& edge) {
  const TemporaryDirectory temp;
  const auto filename = (temp.path() / "edge.dot").string();
  MQT_ASSERT_SUCCESS(
      exportToDot(edge, filename, true, true, false, false, false));
  auto input = llvm::MemoryBuffer::getFile(filename);
  ASSERT_TRUE(input);
  EXPECT_FALSE((*input)->getBuffer().empty());
}

template <class Node> void checkDotIds() {
  // Node IDs must distinguish addresses that differ by a multiple of 2 MiB.
  constexpr size_t distance = std::lcm(size_t{1} << 21U, sizeof(Node));
  std::vector<Node> spaced((distance / sizeof(Node)) + 1);
  std::array<Node, 2> adjacent{};
  const auto makeRoot = [](Node& low, Node& high) {
    low.v = 0;
    high.v = 1;
    low.e.fill(Edge<Node>::zero());
    high.e.fill(Edge<Node>::zero());
    low.e[0] = Edge<Node>::one();
    high.e[0] = {&low, Complex::one()};
    if constexpr (IsMatrix<Node>) {
      low.e[3] = Edge<Node>::one();
      high.e[3] = high.e[0];
    }
    return Edge<Node>{&high, ComplexNumbers::neg(Complex::one())};
  };
  const auto far = makeRoot(spaced.front(), spaced.back());
  const auto near = makeRoot(adjacent[0], adjacent[1]);
  for (const bool colored : {false, true}) {
    for (const bool classic : {false, true}) {
      for (const bool memory : {false, true}) {
        SCOPED_TRACE(::testing::Message() << colored << classic << memory);
        std::string firstStorage;
        llvm::raw_string_ostream first(firstStorage);
        toDot(far, first, colored, true, classic, memory);
        const auto dot = first.str();
        EXPECT_NE(dot.find("root->0["), std::string::npos);
        EXPECT_NE(dot.find("\n0["), std::string::npos);
        const auto child = dot.find("\n1[");
        ASSERT_NE(child, std::string::npos);
        EXPECT_EQ(dot.find("\n1[", child + 1), std::string::npos);
        EXPECT_NE(dot.find(memory ? "0:0:s->1[" : "0:0:sw->1["),
                  std::string::npos);
        if (memory) {
          EXPECT_NE(dot.find("[-1]"), std::string::npos);
        } else {
          std::string secondStorage;
          llvm::raw_string_ostream second(secondStorage);

          toDot(near, second, colored, true, classic, memory);
          EXPECT_EQ(dot, second.str());
        }
      }
    }
  }
}

TEST(DDPackageTest, VectorDotIdsAreUniqueAndIndependentOfAddresses) {
  checkDotIds<vNode>();
}

TEST(DDPackageTest, MatrixDotIdsAreUniqueAndIndependentOfAddresses) {
  checkDotIds<mNode>();
}

#ifndef _WIN32
TEST(DDPackageTest, SvgExportUsesLiteralPathsAndReportsDotFailures) {
  const TemporaryDirectory temp;
  const ScopedEnvironmentVariable path("PATH", temp.path().string());
  const auto executable =
      temp.write("dot", "#!/bin/sh\nprintf 'native dot\\n' > \"$4\"\n");
  std::filesystem::permissions(executable, std::filesystem::perms::owner_exec,
                               std::filesystem::perm_options::add);
  const auto dotDirectory = temp.path() / "folder.with.dot";
  std::filesystem::create_directory(dotDirectory);
  const auto dotFile = dotDirectory / u8"測定 with spaces;literal.dot";
  auto svgFile = dotFile;
  svgFile.replace_extension(".svg");

  auto packageOwner = value(dd::Package::create(1));
  auto& package = *packageOwner;
  MQT_ASSERT_SUCCESS(
      exportToDot(value(makeZeroState(1, package)), dotFile.string()));
  auto svg = llvm::MemoryBuffer::getFile(svgFile.string());
  ASSERT_TRUE(svg);
  EXPECT_EQ((*svg)->getBuffer().trim(), "native dot");
  EXPECT_TRUE(std::filesystem::exists(dotFile));

  temp.write("dot", "#!/bin/sh\nexit 7\n");
  EXPECT_EQ(errorMessage([&] { return renderDotToSvg(dotFile.string()); }),
            "Graphviz dot exited with code 7");

  std::filesystem::remove(executable);
  EXPECT_EQ(errorCode([&] { return renderDotToSvg(dotFile.string()); }),
            std::errc::no_such_file_or_directory);
}
#endif

enum class Fixture : uint8_t { H, X, Z, S, T, Tdg, SWAP };

constexpr GateMatrix H_MAT{SQRT2_2, SQRT2_2, SQRT2_2, -SQRT2_2};
constexpr GateMatrix X_MAT{0, 1, 1, 0};
constexpr GateMatrix Z_MAT{1, 0, 0, -1};
constexpr GateMatrix S_MAT{1, 0, 0, {0, 1}};
constexpr GateMatrix T_MAT{1, 0, 0, {SQRT2_2, SQRT2_2}};
constexpr GateMatrix TDG_MAT{1, 0, 0, {SQRT2_2, -SQRT2_2}};
// Row-major gate matrices; the first target is the most significant bit.
using TwoQubitGateMatrix = std::array<std::complex<fp>, 16>;
using ThreeQubitGateMatrix = std::array<std::complex<fp>, 64>;
// clang-format off
constexpr TwoQubitGateMatrix SWAP_MAT{
    1, 0, 0, 0,
    0, 0, 1, 0,
    0, 1, 0, 0,
    0, 0, 0, 1,
};
// clang-format on
constexpr ThreeQubitGateMatrix THREE_QUBIT_MAT = [] {
  ThreeQubitGateMatrix matrix{};
  for (size_t i = 0; i < 8; ++i) {
    matrix[(8 * i) + i] = 1;
  }
  return matrix;
}();
constexpr ThreeQubitGateMatrix CCX_MAT = [] {
  auto matrix = THREE_QUBIT_MAT;
  matrix[(8 * 6) + 6] = 0;
  matrix[(8 * 7) + 7] = 0;
  matrix[(8 * 6) + 7] = 1;
  matrix[(8 * 7) + 6] = 1;
  return matrix;
}();

/// Build a gate DD on @p targets, most significant target first.
[[nodiscard]] llvm::Expected<mEdge>
makeGate(Package& package, std::span<const std::complex<fp>> matrix,
         std::initializer_list<Qubit> targets, const Controls& controls = {}) {
  return package.makeGateDD(matrix, {targets.begin(), targets.size()},
                            controls);
}
constexpr GateMatrix ZERO_PROJECTOR{1, 0, 0, 0};
constexpr GateMatrix ONE_PROJECTOR{0, 0, 0, 1};

[[nodiscard]] constexpr GateMatrix singleQubitMatrix(const Fixture type) {
  switch (type) {
  case Fixture::H:
    return H_MAT;
  case Fixture::X:
    return X_MAT;
  case Fixture::Z:
    return Z_MAT;
  case Fixture::S:
    return S_MAT;
  case Fixture::T:
    return T_MAT;
  case Fixture::Tdg:
    return TDG_MAT;
  case Fixture::SWAP:
    break;
  }
  throw std::invalid_argument("Expected a single-qubit test matrix");
}

struct TestGate {
  Controls controls;
  Targets targets;
  Fixture type;

  TestGate(const Qubit target, const Fixture gate)
      : targets{target}, type(gate) {}
  TestGate(Targets gateTargets, const Fixture gate)
      : targets(std::move(gateTargets)), type(gate) {}
  TestGate(const Control control, const Qubit target, const Fixture gate)
      : controls{control}, targets{target}, type(gate) {}
  TestGate(Controls gateControls, const Qubit target, const Fixture gate)
      : controls(std::move(gateControls)), targets{target}, type(gate) {}
  TestGate(const Control control, Targets gateTargets, const Fixture gate)
      : controls{control}, targets(std::move(gateTargets)), type(gate) {}
  TestGate(Controls gateControls, Targets gateTargets, const Fixture gate)
      : controls(std::move(gateControls)), targets(std::move(gateTargets)),
        type(gate) {}
  TestGate(Controls gateControls, const Qubit target0, const Qubit target1,
           const Fixture gate)
      : controls(std::move(gateControls)), targets{target0, target1},
        type(gate) {}
};

MatrixDD getDD(const TestGate& gate, Package& package) {
  if (gate.type == Fixture::SWAP) {
    return value(package.makeGateDD(SWAP_MAT, gate.targets, gate.controls));
  }
  return value(package.makeGateDD(singleQubitMatrix(gate.type), gate.targets,
                                  gate.controls));
}
} // namespace
TEST(DDPackageTest, TrivialTest) {
  auto dd = value(Package::create(2));
  EXPECT_EQ(dd->qubits(), 2);

  auto const xGate = getDD(TestGate(0, Fixture::X), *dd);
  auto const hGate = getDD(TestGate(0, Fixture::H), *dd);

  ASSERT_EQ(value(hGate.getValueByPath(1, "0")), SQRT2_2);

  auto const zeroState = value(makeZeroState(1, *dd));
  auto const hState = dd->multiply(hGate, zeroState);
  auto const oneState = dd->multiply(xGate, zeroState);

  ASSERT_EQ(dd->fidelity(zeroState, oneState), 0.0);
  // repeat the same calculation — triggering compute table hit
  ASSERT_EQ(dd->fidelity(zeroState, oneState), 0.0);
  ASSERT_NEAR(dd->fidelity(zeroState, hState), 0.5,
              ComplexNumbers::tolerance());
  ASSERT_NEAR(dd->fidelity(oneState, hState), 0.5, ComplexNumbers::tolerance());
}

TEST(DDPackageTest, ComputeTableConfigurationAndClear) {
  using BinaryTable = ComputeTable<size_t(size_t, size_t)>;
  using UnaryTable = ComputeTable<size_t(size_t)>;
  for (const size_t buckets : {0U, 3U}) {
    EXPECT_EQ(errorCode([&] { return BinaryTable::create(buckets); }),
              std::errc::invalid_argument);
    EXPECT_EQ(errorCode([&] { return UnaryTable::create(buckets); }),
              std::errc::invalid_argument);
  }
  for (const size_t buckets : {1U, 2U, 4U}) {
    auto binary = value(BinaryTable::create(buckets));
    auto unary = value(UnaryTable::create(buckets));
    EXPECT_EQ(binary.lookup(1, 2), nullptr);
    EXPECT_EQ(unary.lookup(1), nullptr);
    binary.clear();
    unary.clear();
    for (size_t value = 0; value < 2; ++value) {
      binary.insert(1, 2, value);
      unary.insert(1, value);
      ASSERT_NE(binary.lookup(1, 2), nullptr);
      EXPECT_EQ(*binary.lookup(1, 2), value);
      ASSERT_NE(unary.lookup(1), nullptr);
      EXPECT_EQ(*unary.lookup(1), value);
      binary.clear();
      unary.clear();
      EXPECT_EQ(binary.lookup(1, 2), nullptr);
      EXPECT_EQ(unary.lookup(1), nullptr);
      EXPECT_EQ(binary.getStats().numEntries, 0);
      EXPECT_EQ(unary.getStats().numEntries, 0);
    }
    binary.insert(1, 2, 7);
    EXPECT_EQ(errorCode([&] { return binary.resize(3); }),
              std::errc::invalid_argument);
    ASSERT_NE(binary.lookup(1, 2), nullptr);
    EXPECT_EQ(*binary.lookup(1, 2), 7);
    value(binary.resize(8));
    EXPECT_EQ(binary.getStats().numBuckets, 8);
    EXPECT_EQ(binary.getStats().numEntries, 0);
    EXPECT_EQ(binary.lookup(1, 2), nullptr);
    binary.insert(1, 2, 9);
    ASSERT_NE(binary.lookup(1, 2), nullptr);
    EXPECT_EQ(*binary.lookup(1, 2), 9);
  }
  EXPECT_TRUE(value(BinaryTable::create(4)).getTable().empty());
  EXPECT_TRUE(value(UnaryTable::create(4)).getTable().empty());
}

TEST(DDPackageTest, BellState) {
  auto dd = value(Package::create(2));

  auto const hGate = getDD(TestGate(1, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);
  auto const zeroState = value(makeZeroState(2, *dd));

  auto const bellState = dd->multiply(dd->multiply(cxGate, hGate), zeroState);

  // repeated calculation is practically for free
  auto const bellState2 = dd->multiply(dd->multiply(cxGate, hGate), zeroState);
  EXPECT_EQ(bellState, bellState2);

  ASSERT_EQ(value(bellState.getValueByPath(dd->qubits(), "00")), SQRT2_2);
  ASSERT_EQ(value(bellState.getValueByPath(dd->qubits(), "01")), 0.);
  ASSERT_EQ(value(bellState.getValueByPath(dd->qubits(), "10")), 0.);
  ASSERT_EQ(value(bellState.getValueByPath(dd->qubits(), "11")), SQRT2_2);

  ASSERT_EQ(value(dd::getValueByIndex(bellState, 0)), SQRT2_2);
  ASSERT_EQ(value(dd::getValueByIndex(bellState, 1)), 0.);
  ASSERT_EQ(value(dd::getValueByIndex(bellState, 2)), 0.);
  ASSERT_EQ(value(dd::getValueByIndex(bellState, 3)), SQRT2_2);

  auto const goalState = CVec{{SQRT2_2, 0.}, {0., 0.}, {0., 0.}, {SQRT2_2, 0.}};
  ASSERT_EQ(value(dd::getVector(bellState)), goalState);

  ASSERT_DOUBLE_EQ(dd->fidelity(zeroState, bellState), 0.5);

  checkDotFile(bellState);
}

TEST(DDPackageTest, QFTState) {
  // Create a package with 3 qubits
  auto dd = value(Package::create(3));

  // Simulate a QFT on 3 qubits
  auto const h0Gate = getDD(TestGate(0, Fixture::H), *dd);
  auto const s0Gate = getDD(TestGate(Control{1}, 0, Fixture::S), *dd);
  auto const t0Gate = getDD(TestGate(Control{2}, 0, Fixture::T), *dd);
  auto const h1Gate = getDD(TestGate(1, Fixture::H), *dd);
  auto const s1Gate = getDD(TestGate(Control{2}, 1, Fixture::S), *dd);
  auto const h2Gate = getDD(TestGate(2, Fixture::H), *dd);
  auto const swapGate = getDD(TestGate(Targets{0, 2}, Fixture::SWAP), *dd);

  auto qftOp = dd->multiply(s0Gate, h0Gate);
  qftOp = dd->multiply(t0Gate, qftOp);
  qftOp = dd->multiply(h1Gate, qftOp);
  qftOp = dd->multiply(s1Gate, qftOp);
  qftOp = dd->multiply(h2Gate, qftOp);

  qftOp = dd->multiply(swapGate, qftOp);
  auto const qftState = dd->multiply(qftOp, value(makeZeroState(3, *dd)));

  const auto amplitudes = value(dd::getVector(qftState));
  ASSERT_EQ(amplitudes.size(), 8);
  for (const auto& amplitude : amplitudes) {
    EXPECT_NEAR(std::abs(amplitude - 0.5 * SQRT2_2), 0.,
                ComplexNumbers::tolerance());
  }
}

TEST(DDPackageTest, CorruptedBellState) {
  auto dd = value(Package::create(2));

  auto const hGate = getDD(TestGate(1, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);
  auto const zeroState = value(makeZeroState(2, *dd));

  auto bellState = dd->multiply(dd->multiply(cxGate, hGate), zeroState);

  bellState.w = dd->cn.lookup(0.5, 0);
  std::mt19937_64 mt; // NOLINT(cert-msc51-cpp)
  testing::internal::CaptureStderr();
  EXPECT_EQ(value(dd->measureAll(bellState, false, mt)).size(), 2);
  EXPECT_THAT(testing::internal::GetCapturedStderr(),
              testing::HasSubstr("numerical instability"));

  bellState.w = Complex::zero();

  EXPECT_EQ(errorCode([&] { return dd->measureAll(bellState, false, mt); }),
            std::errc::argument_out_of_domain);

  EXPECT_EQ(
      errorCode([&] { return dd->measureOneCollapsing(bellState, 0, mt); }),
      std::errc::argument_out_of_domain);
}

TEST(DDPackageTest, NegativeControl) {
  auto dd = value(Package::create(2));

  auto const xGate =
      getDD(TestGate(Control{1, Control::Type::Neg}, 0, Fixture::X), *dd);
  auto const zeroState = value(makeZeroState(2, *dd));
  auto const state01 = dd->multiply(xGate, zeroState);
  EXPECT_EQ(value(dd::getValueByIndex(state01, 0b01)).real(), 1.);
}

TEST(DDPackageTest, CNotKronTrace) {
  auto dd = value(Package::create(4));
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);
  auto const cxGateKron = value(dd->kronecker(cxGate, cxGate, 2));
  auto const fullTrace = value(dd->trace(cxGateKron, 4));
  ASSERT_EQ(fullTrace, 0.25);

  // Widths must cover the operands, and products must fit the package.
  EXPECT_EQ(errorCode([&] { return dd->kronecker(cxGate, cxGate, 1); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] { return dd->kronecker(cxGateKron, cxGate, 2); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] { return dd->trace(cxGateKron, 3); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] {
              return dd->partialTrace(cxGateKron, {true, true, true});
            }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, PartialSWapMatTrace) {
  auto dd = value(Package::create(2));
  auto const swapGate = getDD(TestGate(Targets{0, 1}, Fixture::SWAP), *dd);
  auto const ptr = value(dd->partialTrace(swapGate, {true, false}));
  auto const fullTrace = value(dd->trace(ptr, 1));
  auto const fullTraceOriginal = value(dd->trace(swapGate, 2));
  EXPECT_EQ(ptr.w.real(), 0.5);
  // Check that successively tracing out subsystems is the same as computing the
  // full trace from the beginning
  EXPECT_EQ(fullTrace, fullTraceOriginal);
}

TEST(DDPackageTest, PartialTraceMatchesDenseOracleAcrossIdentityLevels) {
  auto packageOwner = value(Package::create(3));
  auto& package = *packageOwner;
  CMat input(8, CVec(8));
  for (size_t row = 0; row < 8; ++row) {
    for (size_t col = 0; col < 8; ++col) {
      input[row][col] = {std::sin(static_cast<fp>(row + (2 * col))),
                         std::cos(static_cast<fp>((2 * row) + col))};
    }
  }
  const auto x = value(makeGate(package, X_MAT, {0}));
  const auto zx = package.multiply(value(makeGate(package, Z_MAT, {2})), x);
  for (const auto& matrix : {
           Package::makeIdent(),
           x,
           zx,
           value(package.makeDDFromMatrix(input)),
       }) {
    const auto dense = value(dd::getMatrix(matrix, 3));
    const auto fullTrace = value(package.trace(matrix, 3));
    for (size_t mask = 0; mask < 8; ++mask) {
      SCOPED_TRACE(mask);
      const size_t removed = std::popcount(mask);
      const size_t dimension = size_t{1} << (3 - removed);
      const auto compress = [mask](size_t index) {
        size_t result = 0;
        size_t next = 0;
        for (size_t bit = 0; bit < 3; ++bit) {
          if ((mask & (size_t{1} << bit)) == 0) {
            result |= ((index >> bit) & 1U) << next++;
          }
        }
        return result;
      };
      CMat expected(dimension, CVec(dimension));
      for (size_t row = 0; row < 8; ++row) {
        for (size_t col = 0; col < 8; ++col) {
          if (((row ^ col) & mask) == 0) {
            expected[compress(row)][compress(col)] +=
                dense[row][col] / static_cast<fp>(size_t{1} << removed);
          }
        }
      }
      const auto result = value(package.partialTrace(
          matrix, {(mask & 1U) != 0, (mask & 2U) != 0, (mask & 4U) != 0}));
      const auto actual = value(dd::getMatrix(result, 3 - removed));
      for (size_t row = 0; row < dimension; ++row) {
        for (size_t col = 0; col < dimension; ++col) {
          EXPECT_NEAR(std::abs(actual[row][col] - expected[row][col]), 0.,
                      1e-12);
        }
      }
      if (removed == 3) {
        EXPECT_NEAR(fullTrace.r, expected[0][0].real(), 1e-12);
        EXPECT_NEAR(fullTrace.i, expected[0][0].imag(), 1e-12);
      }
    }
  }
}

TEST(DDPackageTest, PartialTraceKeepInnerQubits) {
  // Check that the partial trace computation is correct when tracing out the
  // outer qubits only. This test shows that we should avoid storing
  // non-eliminated nodes in the compute table, as this would prevent their
  // proper elimination in subsequent trace calls.

  constexpr std::size_t numQubits = 8;
  auto dd = value(Package::create(numQubits));
  const auto swapGate = getDD(TestGate(Targets{0, 1}, Fixture::SWAP), *dd);
  auto swapKron = swapGate;
  for (std::size_t i = 0; i < 3; ++i) {
    swapKron = value(dd->kronecker(swapKron, swapGate, 2));
  }
  auto const fullTraceOriginal = value(dd->trace(swapKron, numQubits));
  auto const ptr = value(dd->partialTrace(
      swapKron, {true, true, false, false, false, false, true, true}));
  auto const fullTrace = value(dd->trace(ptr, 4));
  EXPECT_EQ(ptr.w.real(), 0.25);
  EXPECT_EQ(fullTrace.r, 0.0625);
  // Check that successively tracing out subsystems is the same as computing the
  // full trace from the beginning
  EXPECT_EQ(fullTrace, fullTraceOriginal);
}

TEST(DDPackageTest, KeepBottomQubitsPartialTraceComplexity) {
  // Check that during the trace computation, once a level is reached
  // where the remaining qubits should not be eliminated, the function does not
  // recurse further but immediately returns the current CachedEdge<Node>.
  constexpr std::size_t numQubits = 8;
  auto dd = value(Package::create(numQubits));
  auto const& uniqueTable = PackageInternals::mUniqueTable(*dd);
  const auto hGate = getDD(TestGate(0, Fixture::H), *dd);
  auto hKron = hGate;
  for (std::size_t i = 0; i < numQubits - 1; ++i) {
    hKron = value(dd->kronecker(hKron, hGate, 1));
  }

  constexpr std::size_t maxNodeVal = 6;
  std::array<std::size_t, maxNodeVal> lookupValues{};

  for (std::size_t i = 0; i < maxNodeVal; ++i) {
    // Store the number of lookups performed so far for the six bottom qubits
    lookupValues[i] = value(uniqueTable.getStats(i)).lookups;
  }
  value(dd->partialTrace(
      hKron, {false, false, false, false, false, false, true, true}));
  for (std::size_t i = 0; i < maxNodeVal; ++i) {
    // Check that the partial trace computation performs no additional lookups
    // on the bottom qubits that are not eliminated
    ASSERT_EQ(value(uniqueTable.getStats(i)).lookups, lookupValues[i]);
  }
}

TEST(DDPackageTest, TraceReusesSharedBlocksDespiteCacheCollisions) {
  constexpr size_t width = 9;
  auto dd = value(Package::create(width));
  value(PackageInternals::matrixTrace(*dd).resize(1));
  auto a = value(makeGate(*dd, Z_MAT, {0}));
  auto b = value(makeGate(*dd, GateMatrix{1., 0., 0., 0.5}, {0}));
  fp traceA = 0.;
  fp traceB = 0.75;
  for (Qubit q = 1; q < width; ++q) {
    const auto block = [&](fp scale) {
      const mEdge scaled{.p = b.p, .w = dd->cn.lookup(scale)};
      return dd->makeDDNode(
          q, std::array{a, mEdge::zero(), mEdge::zero(), scaled});
    };
    const auto plus = block(0.5);
    b = block(-0.5);
    a = plus;
    const auto next = (traceA + (0.5 * traceB)) / 2.;
    traceB = (traceA - (0.5 * traceB)) / 2.;
    traceA = next;
  }
  EXPECT_EQ(value(dd->trace(a, width)), ComplexValue(traceA));
  EXPECT_LE(PackageInternals::matrixTrace(*dd).getStats().lookups, 4 * width);
}

TEST(DDPackageTest, TraceSharesSubdiagrams) {
  constexpr size_t width = 9;
  auto dd = value(Package::create(width));
  const auto gate = value(makeGate(*dd, GateMatrix{1., 0.5, 0.5, 1.}, {0}));
  auto product = gate;
  for (size_t q = 1; q < width; ++q) {
    product = value(dd->kronecker(product, gate, 1));
  }
  EXPECT_EQ(value(dd->trace(product, width)), ComplexValue(1.));
  EXPECT_GT(PackageInternals::matrixTrace(*dd).getStats().hits, 0U);
  EXPECT_LE(PackageInternals::matrixTrace(*dd).getStats().lookups, 2 * width);

  // Tracing the low factor leaves the same product on one fewer qubit.
  // Count rebuilds at the bottom of the retained DD, where paths converge.
  std::vector<bool> mask(width);
  mask[0] = true;
  const auto before =
      value(PackageInternals::mUniqueTable(*dd).getStats(0)).lookups;
  const auto reduced = value(dd->partialTrace(product, mask));
  EXPECT_LE(value(PackageInternals::mUniqueTable(*dd).getStats(0)).lookups -
                before,
            width);
  EXPECT_EQ(value(dd::getValueByIndex(reduced, width - 1, 0, 1)), 0.5);
}

TEST(DDPackageTest, VectorSerializationTest) {
  auto dd = value(Package::create(2));

  for (const auto state : {
           vEdge::one(),
           value(
               makeBasisState(2, {BasisStates::right, BasisStates::left}, *dd)),
       }) {
    std::string serializedStorage;
    llvm::raw_string_ostream serialized(serializedStorage);
    serialize(state, serialized);
    EXPECT_EQ(value(dd->deserialize<vNode>(serialized.str())), state);
  }

  auto const hGate = getDD(TestGate(1, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);
  auto const zeroState = value(makeZeroState(2, *dd));

  auto const bellState = dd->multiply(dd->multiply(cxGate, hGate), zeroState);

  std::string serializedStorage;
  llvm::raw_string_ostream serialized(serializedStorage);
  serialize(bellState, serialized);
  EXPECT_EQ(value(dd->deserialize<vNode>(serialized.str())), bellState);
}

TEST(DDPackageTest, BellMatrix) {
  auto dd = value(Package::create(2));

  auto const hGate = getDD(TestGate(1, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);

  auto const bellMatrix = dd->multiply(cxGate, hGate);

  ASSERT_EQ(value(bellMatrix.getValueByPath(dd->qubits(), "00")), SQRT2_2);
  ASSERT_EQ(value(bellMatrix.getValueByPath(dd->qubits(), "02")), 0.);
  ASSERT_EQ(value(bellMatrix.getValueByPath(dd->qubits(), "20")), 0.);
  ASSERT_EQ(value(bellMatrix.getValueByPath(dd->qubits(), "22")), SQRT2_2);

  auto const goalRow0 = CVec{{SQRT2_2, 0.}, {0., 0.}, {SQRT2_2, 0.}, {0., 0.}};
  auto const goalRow1 = CVec{{0., 0.}, {SQRT2_2, 0.}, {0., 0.}, {SQRT2_2, 0.}};
  auto const goalRow2 = CVec{{0., 0.}, {SQRT2_2, 0.}, {0., 0.}, {-SQRT2_2, 0.}};
  auto const goalRow3 = CVec{{SQRT2_2, 0.}, {0., 0.}, {-SQRT2_2, 0.}, {0., 0.}};
  auto const goalMatrix = CMat{goalRow0, goalRow1, goalRow2, goalRow3};
  ASSERT_EQ(value(dd::getMatrix(bellMatrix, dd->qubits())), goalMatrix);

  checkDotFile(bellMatrix);
}

TEST(DDPackageTest, MatrixSerializationTest) {
  auto dd = value(Package::create(2));

  std::string serializedStorage;
  llvm::raw_string_ostream serialized(serializedStorage);
  serialize(mEdge::one(), serialized);
  EXPECT_EQ(value(dd->deserialize<mNode>(serialized.str())), mEdge::one());

  auto const hGate = getDD(TestGate(1, Fixture::H), *dd);
  auto const cxGate = getDD(TestGate(Control{1}, 0, Fixture::X), *dd);

  auto const bellMatrix = dd->multiply(cxGate, hGate);

  std::string bellStorage;
  llvm::raw_string_ostream bellSerialized(bellStorage);
  serialize(bellMatrix, bellSerialized);
  EXPECT_EQ(value(dd->deserialize<mNode>(bellSerialized.str())), bellMatrix);
}

TEST(DDPackageTest, SerializationErrors) {
  auto package = value(Package::create(1));
  std::string binary;
  llvm::raw_string_ostream stream(binary);
  const uint64_t version = SERIALIZATION_VERSION + 1;
  stream.write(reinterpret_cast<const char*>(&version), sizeof(version));
  for (const fp part : {1., 0.}) {
    stream.write(reinterpret_cast<const char*>(&part), sizeof(part));
  }
  EXPECT_EQ(errorCode([&] { return package->deserialize<vNode>(binary); }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] { return package->deserialize<mNode>(binary); }),
            std::errc::state_not_recoverable);
}

TEST(DDPackageTest, DeserializationRejectsTruncatedInput) {
  auto package = value(Package::create(2));
  const auto state = value(makeZeroState(2, *package));
  std::string binaryStorage;
  llvm::raw_string_ostream binary(binaryStorage);
  serialize(state, binary);
  const auto bytes = binary.str();
  constexpr auto rootOffset = sizeof(SERIALIZATION_VERSION);
  constexpr auto nodeOffset = rootOffset + (2 * sizeof(fp));
  for (const auto length : {
           size_t{0},
           size_t{1},
           rootOffset + 1,
           nodeOffset + 1,
           nodeOffset + sizeof(int64_t) + 1,
           bytes.size() - 1,
       }) {
    SCOPED_TRACE(length);
    const std::string input(bytes.substr(0, length));
    EXPECT_EQ(errorCode([&] { return package->deserialize<vNode>(input); }),
              std::errc::state_not_recoverable);
  }
}

TEST(DDPackageTest, DotExportReportsWriteFailures) {
  if (!std::filesystem::exists("/dev/full")) {
    GTEST_SKIP() << "Requires /dev/full to reject writes after opening";
  }
  EXPECT_EQ(errorCode([&] {
              return exportToDot(vEdge::one(), "/dev/full", true, false, false,
                                 false, false);
            }),
            std::errc::io_error);
}

TEST(DDPackageTest, OutputFilesCanReuseClosedStandardDescriptors) {
  const TemporaryDirectory temp;
  const auto filename = (temp.path() / "output.dot").string();
  EXPECT_EXIT(
      {
        if (llvm::sys::Process::SafelyCloseFileDescriptor(0)) {
          std::exit(2);
        }
        if (auto error = exportToDot(vEdge::one(), filename, true, false, false,
                                     false, false)) {
          llvm::logAllUnhandledErrors(std::move(error), llvm::errs());
          std::exit(4);
        }
        std::exit(0);
      },
      testing::ExitedWithCode(0), "");
}

TEST(DDPackageTest, DeserializationPreservesSharedChildWeights) {
  auto dd = value(Package::create(2));
  // Build records by hand: index, level, then a child index and weight per
  // edge. A child index of -1 names the terminal.
  const auto put = [](std::string& bytes, const auto field) {
    bytes.append(reinterpret_cast<const char*>(&field), sizeof(field));
  };
  const auto header = [&put] {
    std::string bytes;
    put(bytes, SERIALIZATION_VERSION);
    put(bytes, fp{1.});
    put(bytes, fp{0.});
    return bytes;
  };
  const auto node =
      [&put](std::string& bytes, const int64_t index, const Qubit level,
             std::initializer_list<std::pair<int64_t, fp>> edges) {
        put(bytes, index);
        put(bytes, level);
        for (const auto& [child, weight] : edges) {
          put(bytes, child);
          put(bytes, weight);
          put(bytes, fp{0.});
        }
      };
  auto vectorBytes = header();
  node(vectorBytes, 0, 0, {{-1, 1e154}, {-1, 0.}});
  node(vectorBytes, 1, 1, {{0, 1e100}, {0, -2e100}});
  const auto vector = value(dd->deserialize<vNode>(vectorBytes));
  const auto amplitudes = value(getVector(vector));
  ASSERT_EQ(amplitudes.size(), 4);
  EXPECT_NEAR(std::abs(amplitudes[0] / 1e254 - 1.), 0., 1e-12);
  EXPECT_NEAR(std::abs(amplitudes[2] / 1e254 + 2.), 0., 1e-12);
  EXPECT_EQ(amplitudes[1], 0.);
  EXPECT_EQ(amplitudes[3], 0.);
  const auto direct = value(makeStateFromVector({1e254, 0., -2e254, 0.}, *dd));
  EXPECT_EQ(direct.p, vector.p);
  EXPECT_NEAR(direct.w.real() / vector.w.real(), 1., 1e-12);
  auto matrixBytes = header();
  node(matrixBytes, 0, 0, {{-1, 2.}, {-1, 0.}, {-1, 0.}, {-1, 2.}});
  node(matrixBytes, 1, 1, {{0, 3.}, {-1, 0.}, {-1, 0.}, {-1, 0.}});
  const auto matrix = value(dd->deserialize<mNode>(matrixBytes));
  CMat expected(4, CVec(4));
  expected[0][0] = expected[1][1] = 6.;
  EXPECT_EQ(value(getMatrix(matrix, 2)), expected);
}

TEST(DDPackageTest, DeserializationRejectsInvalidBinaryFieldsAndRecovers) {
  auto package = value(Package::create(2));
  const auto state = value(makeZeroState(2, *package));
  std::string binaryStorage;
  llvm::raw_string_ostream binary(binaryStorage);
  serialize(state, binary);
  const auto bytes = binary.str();
  constexpr auto rootOffset = sizeof(SERIALIZATION_VERSION);
  constexpr auto nodeOffset = rootOffset + (2 * sizeof(fp));
  constexpr auto qubitOffset = nodeOffset + sizeof(int64_t);
  constexpr auto edgeOffset = qubitOffset + sizeof(Qubit);
  constexpr auto weightOffset = edgeOffset + sizeof(int64_t);
  constexpr auto nodeSize = sizeof(int64_t) + sizeof(Qubit) +
                            (RADIX * (sizeof(int64_t) + (2 * sizeof(fp))));
  auto scaled = bytes;
  constexpr fp factor = 2.;
  std::memcpy(&scaled.at(weightOffset), &factor, sizeof(factor));
  const auto restored = value(package->deserialize<vNode>(scaled));
  EXPECT_EQ(value(getVector(restored)), (CVec{2., 0., 0., 0.}));

  const auto reject = [&](const size_t offset, const auto value) {
    SCOPED_TRACE(::testing::Message() << offset << ": " << value);
    auto invalid = bytes;
    std::memcpy(&invalid.at(offset), &value, sizeof(value));
    const std::string input(invalid);
    EXPECT_EQ(errorCode([&] { return package->deserialize<vNode>(input); }),
              std::errc::state_not_recoverable);
  };
  // A record index must equal the record's position.
  reject(nodeOffset, int64_t{-1});
  reject(nodeOffset, int64_t{1});
  reject(nodeOffset + nodeSize, int64_t{0});
  reject(nodeOffset + nodeSize, int64_t{2});
  reject(qubitOffset, Qubit{2});
  reject(qubitOffset + nodeSize, Qubit{0});
  for (const int64_t target : {-3, -2, 0, 99}) {
    reject(edgeOffset, target);
  }
  for (const auto offset : {
           rootOffset,
           rootOffset + sizeof(fp),
           weightOffset,
           weightOffset + sizeof(fp),
       }) {
    for (const auto weight : {
             std::numeric_limits<fp>::infinity(),
             std::numeric_limits<fp>::quiet_NaN(),
         }) {
      reject(offset, weight);
    }
  }
  EXPECT_EQ(value(package->deserialize<vNode>(bytes)), state);
}

TEST(DDPackageTest, DeserializationRejectsSkippedVectorLevels) {
  auto package = value(Package::create(3));
  const auto oneQubit = value(makeZeroState(1, *package));
  for (const auto& child : {vEdge::one(), oneQubit}) {
    SCOPED_TRACE(::testing::Message() << "terminal=" << child.isTerminal());
    vNode node{};
    node.v = 2;
    node.e = {child, vEdge::zero()};
    std::string streamStorage;
    llvm::raw_string_ostream stream(streamStorage);

    serialize(vEdge{.p = &node, .w = Complex::one()}, stream);
    EXPECT_EQ(
        errorCode([&] { return package->deserialize<vNode>(stream.str()); }),
        std::errc::state_not_recoverable);
  }
}

TEST(DDPackageTest, DeserializationPreservesSkippedMatrixLevels) {
  auto package = value(Package::create(3));
  const auto high = value(makeGate(*package, X_MAT, {2}));
  const auto low = value(makeGate(*package, X_MAT, {0}));
  for (const auto& matrix : {high, package->multiply(high, low)}) {
    std::string streamStorage;
    llvm::raw_string_ostream stream(streamStorage);
    serialize(matrix, stream);
    EXPECT_EQ(value(package->deserialize<mNode>(stream.str())), matrix);
  }
}

TEST(DDPackageTest, InvalidMakeBasisStateAndGate) {
  auto const nqubits = 2U;
  auto dd = value(Package::create(nqubits));
  EXPECT_EQ(errorCode([&] { return makeGate(*dd, X_MAT, {3}); }),
            std::errc::state_not_recoverable);
}

TEST(DDPackageTest, RejectsGateConstructionInEmptyPackage) {
  auto dd = value(Package::create(0U));
  EXPECT_EQ(errorCode([&] { return makeGate(*dd, X_MAT, {0U}); }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] { return makeGate(*dd, SWAP_MAT, {0U, 0U}); }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(
      errorCode([&] { return makeGate(*dd, THREE_QUBIT_MAT, {0U, 0U, 0U}); }),
      std::errc::state_not_recoverable);
}

TEST(DDPackageTest, RejectsOverlappingGateQubits) {
  auto dd = value(Package::create(5U));

  // Duplicate two-qubit targets
  EXPECT_EQ(errorCode([&] { return makeGate(*dd, SWAP_MAT, {1U, 1U}); }),
            std::errc::state_not_recoverable);

  // Control coincides with single-qubit target
  EXPECT_EQ(
      errorCode([&] { return makeGate(*dd, X_MAT, {1U}, Controls{{1}}); }),
      std::errc::state_not_recoverable);

  // Duplicate three-qubit targets
  EXPECT_EQ(
      errorCode([&] { return makeGate(*dd, THREE_QUBIT_MAT, {0U, 0U, 1U}); }),
      std::errc::state_not_recoverable);
  EXPECT_EQ(
      errorCode([&] { return makeGate(*dd, THREE_QUBIT_MAT, {0U, 1U, 0U}); }),
      std::errc::state_not_recoverable);
  EXPECT_EQ(
      errorCode([&] { return makeGate(*dd, THREE_QUBIT_MAT, {2U, 1U, 2U}); }),
      std::errc::state_not_recoverable);
  EXPECT_EQ(
      errorCode([&] { return makeGate(*dd, THREE_QUBIT_MAT, {1U, 1U, 1U}); }),
      std::errc::state_not_recoverable);

  // Extra control coincides with a target
  EXPECT_EQ(errorCode([&] {
              return makeGate(*dd, THREE_QUBIT_MAT, {0U, 1U, 2U},
                              Controls{{1}});
            }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] {
              return makeGate(*dd, THREE_QUBIT_MAT, {0U, 1U, 2U}, {Control{0}});
            }),
            std::errc::state_not_recoverable);
}

TEST(DDPackageTest, RejectsConflictingControlPolarities) {
  auto packageOwner = value(Package::create(5));
  auto& package = *packageOwner;
  const Controls controls{{0, Control::Type::Neg}, {0, Control::Type::Pos}};
  EXPECT_EQ(errorCode([&] { return makeGate(package, X_MAT, {1}, controls); }),
            std::errc::state_not_recoverable);
  EXPECT_EQ(
      errorCode([&] { return makeGate(package, SWAP_MAT, {1, 2}, controls); }),
      std::errc::state_not_recoverable);
  EXPECT_EQ(errorCode([&] {
              return makeGate(package, THREE_QUBIT_MAT, {1, 2, 3}, controls);
            }),
            std::errc::state_not_recoverable);
}

TEST(DDPackageTest, ResetClearsRoots) {
  auto dd = value(Package::create(2));

  const auto vec = value(dd::makeZeroState(2, *dd));
  const auto mat = getDD(TestGate(0, Fixture::X), *dd);

  dd->incRef(vec);
  dd->incRef(mat);

  EXPECT_EQ(dd->numReferencedDDs<vNode>(), 1U);
  EXPECT_EQ(dd->numReferencedDDs<mNode>(), 1U);

  (*dd).reset();

  EXPECT_TRUE(dd->numReferencedDDs<vNode>() == 0U);
  EXPECT_TRUE(dd->numReferencedDDs<mNode>() == 0U);
}

TEST(DDPackageTest, DuplicatetrackDoesNotLeaveStaleRoot) {
  auto dd = value(Package::create(1));

  auto const vec = value(dd::makeZeroState(1, *dd));
  EXPECT_EQ(dd->numReferencedDDs<vNode>(), 1U);
  dd->incRef(vec);
  EXPECT_EQ(dd->referenceCount(vec), 2U);
  dd->decRef(vec);
  EXPECT_EQ(dd->referenceCount(vec), 1U);
  dd->decRef(vec);
  EXPECT_TRUE(dd->numReferencedDDs<vNode>() == 0U);
}

TEST(DDPackageTest, Inverse) {
  auto dd = value(Package::create(1));
  auto const x = getDD(TestGate(0, Fixture::X), *dd);
  auto const xdag = dd->conjugateTranspose(x);
  EXPECT_EQ(x, xdag);
  dd->garbageCollect();
  // Mark-and-sweep does not run if no unique table exceeded its threshold
  EXPECT_EQ(PackageInternals::mUniqueTable(*dd).getNumEntries(), 1);
  dd->incRef(x);
  dd->garbageCollect(true);
  // For mark-and-sweep the node is still part of the root set and therefore
  // remains reachable
  EXPECT_EQ(PackageInternals::mUniqueTable(*dd).getNumEntries(), 1);
  dd->decRef(x);
  dd->garbageCollect(true);
  // After removing the node from the root set it is reclaimed
  EXPECT_EQ(PackageInternals::mUniqueTable(*dd).getNumEntries(), 0);
}

TEST(DDPackageTest, trackTwiceThenuntrackTwice) {
  auto dd = value(Package::create(1));

  auto const x = getDD(TestGate(0, Fixture::X), *dd);

  // add the same edge twice
  dd->incRef(x);
  dd->incRef(x);
  EXPECT_EQ(dd->numReferencedDDs<mNode>(), 1U);
  EXPECT_EQ(dd->referenceCount(x), 2U);

  dd->garbageCollect(true);

  // node should survive collection since it is still in the root set
  EXPECT_EQ(PackageInternals::mUniqueTable(*dd).getNumEntries(), 1);

  // remove the edge twice
  dd->decRef(x);
  EXPECT_EQ(dd->referenceCount(x), 1U);
  dd->decRef(x);
  EXPECT_TRUE(dd->numReferencedDDs<mNode>() == 0U);

  dd->garbageCollect(true);

  // node should now be reclaimed
  EXPECT_EQ(PackageInternals::mUniqueTable(*dd).getNumEntries(), 0);
}

TEST(DDPackageTest, UniqueTableGrowthPreservesLookupsStatisticsAndRoots) {
  auto packageOwner = value(Package::create(0));
  auto& package = *packageOwner;
  value(package.resize(1));
  const auto state = value(makeZeroState(1, package));
  const GateMatrix x{0., 1., 1., 0.};
  const auto gate = value(makeGate(package, x, {0}));
  package.incRef(gate);
  const auto counters = [](const UniqueTable& table) {
    const auto& s = value(table.getStats(0));
    return std::array{s.numBuckets, s.numEntries, s.lookups};
  };
  const auto vectorStats = counters(PackageInternals::vUniqueTable(package));
  const auto matrixStats = counters(PackageInternals::mUniqueTable(package));
  for (const size_t width : {1, 4, 4}) {
    value(package.resize(width));
    EXPECT_EQ(counters(PackageInternals::vUniqueTable(package)), vectorStats);
    EXPECT_EQ(counters(PackageInternals::mUniqueTable(package)), matrixStats);
    for (const auto* table : {
             &PackageInternals::vUniqueTable(package),
             &PackageInternals::mUniqueTable(package),
         }) {
      for (size_t q = 1; q < width; ++q) {
        const auto& stats = value(table->getStats(q));
        EXPECT_EQ(stats.numEntries, 0);
        EXPECT_EQ(stats.lookups, 0);
        EXPECT_EQ(stats.numBuckets, value(table->getStats(0)).numBuckets);
        EXPECT_EQ(table->getTables()[q].size(), stats.numBuckets);
      }
    }
  }
  EXPECT_EQ(errorCode([&] { return package.resize(0); }),
            std::errc::invalid_argument);
  EXPECT_EQ(package.qubits(), 4);
  EXPECT_EQ(package.makeDDNode(0, std::array{vEdge::one(), vEdge::zero()}),
            state);
  EXPECT_EQ(value(makeGate(package, x, {0})), gate);
  const auto largerState = value(makeZeroState(4, package));
  const auto largerGate = value(makeGate(package, x, {3}));
  package.incRef(largerGate);
  package.decRef(largerState);
  package.decRef(largerGate);
  package.garbageCollect(true);
  EXPECT_EQ(PackageInternals::vUniqueTable(package).getNumEntries(), 1);
  EXPECT_EQ(PackageInternals::mUniqueTable(package).getNumEntries(), 1);
  EXPECT_EQ(package.makeDDNode(0, std::array{vEdge::one(), vEdge::zero()}),
            state);
  EXPECT_EQ(value(makeGate(package, x, {0})), gate);
  package.decRef(state);
  package.decRef(gate);
  package.garbageCollect(true);
  EXPECT_EQ(PackageInternals::vUniqueTable(package).getNumEntries(), 0);
  EXPECT_EQ(PackageInternals::mUniqueTable(package).getNumEntries(), 0);
  const auto fresh = value(makeZeroState(1, package));
  EXPECT_EQ(value(dd::getVector(fresh)), (CVec{1., 0.}));
  package.decRef(fresh);
}

TEST(DDPackageTest, UniqueTableEntryCountControlsCollection) {
  auto manager = MemoryManager::create<vNode>(4);
  auto table =
      value(UniqueTable::create(manager, {.nBuckets = 4, .initialGCLimit = 2}));
  value(table.resize(2));
  auto* low = manager.get<vNode>();
  low->v = 0;
  low->e = {vEdge::one(), vEdge::zero()};
  ASSERT_EQ(table.lookup(low), low);
  EXPECT_EQ(table.getNumEntries(), 1);
  EXPECT_EQ(table.lookup(low), low);
  EXPECT_EQ(table.getNumEntries(), 1);
  EXPECT_FALSE(table.possiblyNeedsCollection());

  auto* high = manager.get<vNode>();
  high->v = 1;
  high->e = {vEdge{.p = low, .w = Complex::one()}, vEdge::zero()};
  ASSERT_EQ(table.lookup(high), high);
  EXPECT_EQ(table.getNumEntries(), 2);
  EXPECT_TRUE(table.possiblyNeedsCollection());
  EXPECT_EQ(errorCode([&] { return table.resize(1); }),
            std::errc::invalid_argument);
  EXPECT_EQ(table.getNumEntries(), 2);
  EXPECT_EQ(value(table.getStats(1)).numEntries, 1);
  EXPECT_EQ(errorCode([&] { return table.getStats(2); }),
            std::errc::result_out_of_range);
  low->mark();
  EXPECT_EQ(table.garbageCollect<vNode>(), 1);
  EXPECT_FALSE(low->isMarked());
  EXPECT_EQ(table.getNumEntries(), 1);
  EXPECT_FALSE(table.possiblyNeedsCollection());
  value(table.resize(4));
  EXPECT_EQ(table.getNumEntries(), 1);
  low->unmark();
  EXPECT_EQ(table.garbageCollect<vNode>(true), 1);
  EXPECT_EQ(table.getNumEntries(), 0);

  auto* fresh = manager.get<vNode>();
  fresh->v = 0;
  fresh->e = {vEdge::one(), vEdge::zero()};
  ASSERT_EQ(table.lookup(fresh), fresh);
  EXPECT_EQ(table.getNumEntries(), 1);
  fresh->mark();
  table.clear();
  EXPECT_EQ(table.getNumEntries(), 0);
  EXPECT_FALSE(table.possiblyNeedsCollection());
  auto* replacement = manager.get<vNode>();
  replacement->e = {vEdge::zero(), vEdge::one()};
  table.lookup(replacement)->mark();
  auto* discarded = manager.get<vNode>();
  discarded->mark();
  manager.returnEntry(*discarded);
  EXPECT_EQ(table.garbageCollect<vNode>(true), 0);
  EXPECT_EQ(table.getNumEntries(), 1);
}

TEST(DDPackageTest, SpecialCaseTerminal) {
  auto dd = value(Package::create(2));
  auto const one = vEdge::one();
  for (const auto& options : {
           std::array{true, false, false, false},
           std::array{false, false, false, false},
           std::array{true, true, false, true},
       }) {
    std::string osStorage;
    llvm::raw_string_ostream os(osStorage);

    toDot(one, os, options[0], options[1], options[2], options[3]);
    EXPECT_FALSE(os.str().empty());
  }

  EXPECT_EQ(PackageInternals::vUniqueTable(*dd).lookup(one.p), one.p);

  auto const zero = vEdge::zero();
  EXPECT_TRUE(value(dd->kronecker(zero, one, 0)).isZeroTerminal());
  EXPECT_TRUE(value(dd->kronecker(one, one, 0)).isOneTerminal());

  EXPECT_EQ(value(one.getValueByPath(0, "")), 1.);

  EXPECT_EQ(dd->innerProduct(zero, zero), ComplexValue(0.));
  const auto phase = vEdge::terminal(dd->cn.lookup(0., 1.));
  EXPECT_EQ(dd->innerProduct(phase, one), (ComplexValue{0., -1.}));
  EXPECT_EQ(dd->fidelity(phase, one), 1.);
  EXPECT_EQ(value(dd->expectationValue(mEdge::one(), phase)), 1.);
  EXPECT_EQ(value(dd->expectationValue(mEdge::zero(), phase)), 0.);
  const auto x = value(makeGate(*dd, X_MAT, {0}));
  EXPECT_EQ(errorCode([&] { return dd->expectationValue(x, phase); }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, IdentityIgnoresPhaseButPreservesScale) {
  auto dd = value(Package::create(2));
  const auto phase = mEdge::terminal(dd->cn.lookup(std::polar(1., 0.3)));
  EXPECT_TRUE(dd::isIdentity(phase));
  EXPECT_FALSE(dd::isIdentity(phase, false));
  EXPECT_FALSE(dd::isIdentity(mCachedEdge::terminal(ComplexValue{0.5})));

  const auto twiceIdentity = dd->add(mEdge::one(), mEdge::one());
  EXPECT_FALSE(dd::isIdentity(twiceIdentity));
  const auto x = value(makeGate(*dd, X_MAT, {0}));
  const auto twiceX = dd->add(x, x);
  EXPECT_EQ(dd->multiply(twiceIdentity, x), twiceX);
  EXPECT_EQ(dd->multiply(x, twiceIdentity), twiceX);
  EXPECT_EQ(value(dd->kronecker(twiceIdentity, x, 1)), twiceX);
  EXPECT_EQ(value(getMatrix(dd->add(x, twiceIdentity), 1)),
            (CMat{{2., 1.}, {1., 2.}}));
}

TEST(DDPackageTest, KroneckerProductVectors) {
  auto dd = value(Package::create(2));
  auto const zeroState = value(makeZeroState(1, *dd));
  auto const kronecker = value(dd->kronecker(zeroState, zeroState, 1));

  auto const expected = value(makeZeroState(2, *dd));
  EXPECT_EQ(kronecker, expected);

  // The first operand occupies the upper qubit.
  auto const oneState = value(makeBasisState(1, std::vector<bool>{true}, *dd));
  EXPECT_EQ(value(dd::getVector(value(dd->kronecker(oneState, zeroState, 1)))),
            (CVec{0., 0., 1., 0.}));
  EXPECT_EQ(errorCode([&] { return dd->kronecker(kronecker, zeroState, 1); }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, KroneckerIdentityHandling) {
  auto dd = value(Package::create(3U));
  // create a Hadamard gate on the middle qubit
  auto const h = getDD(TestGate(1U, Fixture::H), *dd);
  // create a single qubit identity
  auto const id = Package::makeIdent();
  // kronecker both DDs
  const auto combined = value(dd->kronecker(h, id, 1));
  const auto matrix = value(dd::getMatrix(combined, dd->qubits()));
  const auto expectedMatrix = CMat{
      {SQRT2_2, 0, 0, 0, SQRT2_2, 0, 0, 0},
      {0, SQRT2_2, 0, 0, 0, SQRT2_2, 0, 0},
      {0, 0, SQRT2_2, 0, 0, 0, SQRT2_2, 0},
      {0, 0, 0, SQRT2_2, 0, 0, 0, SQRT2_2},
      {SQRT2_2, 0, 0, 0, -SQRT2_2, 0, 0, 0},
      {0, SQRT2_2, 0, 0, 0, -SQRT2_2, 0, 0},
      {0, 0, SQRT2_2, 0, 0, 0, -SQRT2_2, 0},
      {0, 0, 0, SQRT2_2, 0, 0, 0, -SQRT2_2},
  };
  EXPECT_EQ(matrix, expectedMatrix);
}

TEST(DDPackageTest, KroneckerRespectsBottomWidthAcrossCalls) {
  auto packageOwner = value(Package::create(4));
  auto& package = *packageOwner;
  const auto top = value(makeGate(package, H_MAT, {0}));
  const auto topDense = value(dd::getMatrix(top, 1));
  for (const auto& bottom : {
           Package::makeIdent(),
           value(makeGate(package, X_MAT, {0})),
       }) {
    for (const size_t width : {1U, 2U, 3U, 2U, 1U}) {
      SCOPED_TRACE(width);
      const auto bottomDense = value(dd::getMatrix(bottom, width));
      const auto result = value(package.kronecker(top, bottom, width));
      const auto actual = value(dd::getMatrix(result, width + 1));
      const auto dim = bottomDense.size();
      for (size_t row = 0; row < actual.size(); ++row) {
        for (size_t col = 0; col < actual.size(); ++col) {
          EXPECT_EQ(actual[row][col], topDense[row / dim][col / dim] *
                                          bottomDense[row % dim][col % dim]);
        }
      }
    }
  }
}

TEST(DDPackageTest, KroneckerRespectsIndexModeAcrossCalls) {
  auto packageOwner = value(Package::create(4));
  auto& package = *packageOwner;
  const auto top = value(makeGate(package, H_MAT, {2}));
  const auto bottom = value(makeGate(package, X_MAT, {0}));
  for (const bool shift : {true, false, false, true}) {
    const auto result = value(package.kronecker(top, bottom, 1, shift));
    const auto expected = package.multiply(
        value(makeGate(package, H_MAT, {static_cast<Qubit>(shift ? 3 : 2)})),
        bottom);
    EXPECT_EQ(value(dd::getMatrix(result, 4)),
              value(dd::getMatrix(expected, 4)));
  }
}

TEST(DDPackageTest, EmbedsDenseMatricesInOperandOrder) {
  auto packageOwner = value(Package::create(6));
  auto& package = *packageOwner;
  for (const size_t count : {1U, 2U, 3U, 4U}) {
    const std::array<Qubit, 4> wires{4, 1, 5, 2};
    const auto targets = std::span{wires}.first(count);
    const auto dimension = size_t{1} << count;
    std::vector<std::complex<fp>> entries(dimension * dimension);
    for (size_t i = 0; i < entries.size(); ++i) {
      entries[i] = {std::sin(static_cast<fp>(i)),
                    std::cos(static_cast<fp>(2 * i))};
    }
    for (const auto& controls :
         {Controls{}, Controls{{0, Control::Type::Neg}, {3}}}) {
      if (count > 3 && !controls.empty()) {
        continue;
      }
      const auto actual = value(dd::getMatrix(
          value(package.makeGateDD(entries, targets, controls)), 6));
      const auto localIndex = [targets](const size_t index) {
        size_t result = 0;
        for (const auto target : targets) {
          result = (result << 1U) | ((index >> target) & 1U);
        }
        return result;
      };
      size_t targetMask = 0;
      for (const auto target : targets) {
        targetMask |= size_t{1} << target;
      }
      for (size_t row = 0; row < actual.size(); ++row) {
        for (size_t col = 0; col < actual.size(); ++col) {
          const auto active =
              std::ranges::all_of(controls, [col](const auto& control) {
                return ((col >> control.qubit) & 1U) ==
                       static_cast<size_t>(control.type == Control::Type::Pos);
              });
          std::complex<fp> expected{};
          if (!active) {
            expected = row == col ? 1. : 0.;
          } else if (((row ^ col) & ~targetMask) == 0) {
            expected = entries[(localIndex(row) * dimension) + localIndex(col)];
          }
          EXPECT_NEAR(std::abs(actual[row][col] - expected), 0., 1e-12);
        }
      }
    }
  }
}

TEST(DDPackageTest, MatrixViewsValidateDimensionsAndQubits) {
  auto packageOwner = value(Package::create(4));
  auto& package = *packageOwner;
  const std::array scalar{std::complex<fp>{0.25, 0.5}};
  EXPECT_EQ(value(package.makeGateDD(scalar, {})),
            mEdge::terminal(package.cn.lookup(scalar[0])));
  const auto entry = [&scalar](size_t, size_t) { return scalar[0]; };
  EXPECT_TRUE(value(package.makeDDFromMatrix(0, entry)).isOneTerminal());
  EXPECT_EQ(value(package.makeDDFromMatrix(1, entry)),
            value(package.makeGateDD(scalar, {})));
  EXPECT_EQ(errorCode([&] { return package.makeDDFromMatrix(3, entry); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] { return package.makeDDFromMatrix(32, entry); }),
            std::errc::invalid_argument);
  EXPECT_EQ(
      errorCode([&] { return package.makeDDFromMatrix(CMat(32, CVec(32))); }),
      std::errc::invalid_argument);
  const std::array<Qubit, 4> targets{3, 0, 2, 1};
  const std::vector<std::complex<fp>> matrix(256);
  EXPECT_EQ(errorCode([&] { return package.makeGateDD(scalar, targets); }),
            std::errc::invalid_argument);
  EXPECT_EQ(errorCode([&] {
              return package.makeGateDD(matrix, targets, Controls{{0}});
            }),
            std::errc::invalid_argument);
  EXPECT_EQ(
      errorCode([&] { return package.makeGateDD(scalar, {}, Controls{{0}}); }),
      std::errc::invalid_argument);
  const std::array<Qubit, 4> duplicates{3, 0, 2, 2};
  EXPECT_EQ(errorCode([&] { return package.makeGateDD(matrix, duplicates); }),
            std::errc::state_not_recoverable);
  const std::array<Qubit, 4> outside{4, 0, 2, 1};
  EXPECT_EQ(errorCode([&] { return package.makeGateDD(matrix, outside); }),
            std::errc::state_not_recoverable);
  const std::array<Qubit, std::numeric_limits<size_t>::digits> tooMany{};
  EXPECT_EQ(errorCode([&] { return package.makeGateDD(scalar, tooMany); }),
            std::errc::invalid_argument);
  auto emptyOwner = value(Package::create(0));
  auto& empty = *emptyOwner;
  EXPECT_EQ(value(empty.makeGateDD(scalar, {})),
            mEdge::terminal(empty.cn.lookup(scalar[0])));
}

TEST(DDPackageTest, MatrixConstructionRejectsRaggedRows) {
  auto packageOwner = value(Package::create(1));
  auto& package = *packageOwner;
  for (const CMat& matrix : {
           CMat{{1., 0.}, {}},
           CMat{{1., 0.}, {0.}},
           CMat{{1., 0.}, {0., 1., 0.}},
       }) {
    EXPECT_EQ(errorCode([&] { return package.makeDDFromMatrix(matrix); }),
              std::errc::invalid_argument);
  }
}

TEST(DDPackageTest, NormalizationDominantPhaseIsIndependentOfScale) {
  const auto check = []<class Node, template <class> class EdgeType> {
    auto packageOwner = value(Package::create(1));
    auto& package = *packageOwner;
    const auto make = [&package](const ComplexValue second,
                                 const ComplexValue factor) {
      constexpr size_t count = IsVector<Node> ? RADIX : NEDGE;
      std::array<EdgeType<Node>, count> edges{};
      edges.fill(EdgeType<Node>::zero());
      const auto weights = std::array{factor, second * factor};
      for (size_t i = 0; i < weights.size(); ++i) {
        if constexpr (std::is_same_v<EdgeType<Node>, Edge<Node>>) {
          edges[i] = Edge<Node>::terminal(package.cn.lookup(weights[i]));
        } else {
          edges[i] = CachedEdge<Node>::terminal(weights[i]);
        }
      }
      return package.makeDDNode<Node, EdgeType>(0, edges);
    };
    for (const auto second : {
             ComplexValue{-2., 0.},
             ComplexValue{0., 2.},
             ComplexValue{-1.5, 1.5},
         }) {
      const auto reference = make(second, 1.);
      for (const auto factor : {
               ComplexValue{0x1p-24, 0.},
               ComplexValue{0., 0x1p-24},
               ComplexValue{0.5, 0.5},
           }) {
        SCOPED_TRACE(::testing::Message()
                     << ComplexValue::toString(second.r, second.i) << " * "
                     << ComplexValue::toString(factor.r, factor.i));
        const auto scaled = make(second, factor);
        EXPECT_EQ(scaled.p, reference.p);
        const auto expected = static_cast<ComplexValue>(reference.w) * factor;
        const auto actual = static_cast<ComplexValue>(scaled.w);
        EXPECT_NEAR(actual.r, expected.r, ComplexNumbers::tolerance());
        EXPECT_NEAR(actual.i, expected.i, ComplexNumbers::tolerance());
      }
    }
    // Tied magnitudes retain the leftmost phase at every input scale.
    for (const auto delta : {0., ComplexNumbers::tolerance() / 4.}) {
      for (const auto scale : {0x1p-24, 1., 64.}) {
        const auto result = make({0., 1. + delta}, scale);
        ASSERT_NE(result.p, nullptr);
        const auto dominant = static_cast<ComplexValue>(result.p->e[0].w);
        EXPECT_GT(dominant.r, 0.);
        EXPECT_DOUBLE_EQ(dominant.i, 0.);
      }
    }
  };
  check.template operator()<vNode, Edge>();
  check.template operator()<vNode, CachedEdge>();
  check.template operator()<mNode, Edge>();
  check.template operator()<mNode, CachedEdge>();
}

TEST(DDPackageTest, VectorNormalizationPathsShareNodes) {
  const auto tolerance = ComplexNumbers::tolerance();
  for (const auto& [first, second] : {
           std::pair{ComplexValue{0.6, 0.}, ComplexValue{0., 0.8}},
           std::pair{ComplexValue{0.3, -0.2}, ComplexValue{-0.5, 0.4}},
           std::pair{ComplexValue{1e-3, 0.}, ComplexValue{0.5, 0.5}},
           // Nearly equal and nearly opposite coefficients.
           std::pair{ComplexValue{0.5, 0.25},
                     ComplexValue{0.5 + (0.75 * tolerance), 0.25}},
           std::pair{ComplexValue{0.5, 0.25},
                     ComplexValue{-0.5, -0.25 + (0.75 * tolerance)}},
       }) {
    SCOPED_TRACE(ComplexValue::toString(first.r, first.i) + ", " +
                 ComplexValue::toString(second.r, second.i));
    auto packageOwner = value(Package::create(1));
    auto& package = *packageOwner;
    const auto edge =
        package.makeDDNode(0, std::array{
                                  vEdge::terminal(package.cn.lookup(first)),
                                  vEdge::terminal(package.cn.lookup(second)),
                              });
    const auto cached = package.makeDDNode<vNode, CachedEdge>(
        0, {
               vCachedEdge::terminal(first),
               vCachedEdge::terminal(second),
           });
    EXPECT_EQ(edge.p, cached.p);
    EXPECT_TRUE(edge.w.approximatelyEquals(package.cn.lookup(cached.w)));
  }

  // Numbers stored near the top weight 5 and the smaller child weight 0.6
  // must not make the paths choose different representatives.
  auto packageOwner = value(Package::create(1));
  auto& package = *packageOwner;
  const std::array stored{
      package.cn.lookup(5. + (0.9 * tolerance)),
      package.cn.lookup(0.6 - (1.05 * tolerance)),
  };
  const auto edge =
      package.makeDDNode(0, std::array{
                                vEdge::terminal(package.cn.lookup(3.)),
                                vEdge::terminal(package.cn.lookup(4.)),
                            });
  const auto cached = package.makeDDNode<vNode, CachedEdge>(
      0, {
             vCachedEdge::terminal(ComplexValue{3.}),
             vCachedEdge::terminal(ComplexValue{4.}),
         });
  EXPECT_EQ(edge.p, cached.p);
  EXPECT_TRUE(edge.w.approximatelyEquals(stored[0]));
}

TEST(DDPackageTest, BalancedNormalizationBoundsErrorAndSharesWeights) {
  for (const fp scale : {1e-8, 1., 1e308}) {
    for (const fp sign : {1., -1.}) {
      SCOPED_TRACE(::testing::Message() << scale << " * " << sign);
      auto packageOwner = value(Package::create(1));
      auto& package = *packageOwner;
      const ComplexValue first{scale, 0.25 * scale};
      const auto second =
          ComplexValue{scale + (0.75 * ComplexNumbers::tolerance()),
                       (0.25 * scale) - (0.75 * ComplexNumbers::tolerance())} *
          sign;
      const auto edge = package.makeDDNode<vNode, CachedEdge>(
          0, {vCachedEdge::terminal(first), vCachedEdge::terminal(second)});
      ASSERT_NE(edge.p, nullptr);
      EXPECT_EQ(edge.p->e[0].w, package.cn.lookup(SQRT2_2));
      EXPECT_EQ(edge.p->e[1].w, package.cn.lookup(sign * SQRT2_2));
      const auto a = edge.w * static_cast<ComplexValue>(edge.p->e[0].w);
      const auto b = edge.w * static_cast<ComplexValue>(edge.p->e[1].w);
      const auto error = std::hypot(std::hypot(a.r - first.r, a.i - first.i),
                                    std::hypot(b.r - second.r, b.i - second.i));
      EXPECT_LE(error, ComplexNumbers::tolerance() +
                           (16. * std::numeric_limits<fp>::epsilon() * scale));
    }
  }
}

TEST(DDPackageTest, VectorNormalizationCompensatesStoredDominantWeight) {
  const auto check = []<template <class> class EdgeType> {
    for (const auto second : {ComplexValue{4., 0.}, ComplexValue{0., 4.}}) {
      auto packageOwner = value(Package::create(1));
      auto& package = *packageOwner;
      const auto stored =
          package.cn.lookup(0.8 + (0.75 * ComplexNumbers::tolerance()));
      const auto input = std::array{ComplexValue{3., 0.}, second};
      std::array<EdgeType<vNode>, RADIX> edges{};
      for (size_t i = 0; i < edges.size(); ++i) {
        if constexpr (std::is_same_v<EdgeType<vNode>, vEdge>) {
          edges[i] = vEdge::terminal(package.cn.lookup(input[i]));
        } else {
          edges[i] = vCachedEdge::terminal(input[i]);
        }
      }
      const auto result = package.makeDDNode<vNode, EdgeType>(0, edges);
      ASSERT_NE(result.p, nullptr);
      EXPECT_EQ(result.p->e[1].w, stored);
      for (size_t i = 0; i < edges.size(); ++i) {
        const auto actual = static_cast<ComplexValue>(result.w) *
                            static_cast<ComplexValue>(result.p->e[i].w);
        EXPECT_NEAR(actual.r, input[i].r,
                    8. * std::numeric_limits<fp>::epsilon());
        EXPECT_NEAR(actual.i, input[i].i,
                    8. * std::numeric_limits<fp>::epsilon());
      }
    }
  };
  check.template operator()<Edge>();
  check.template operator()<CachedEdge>();
}

TEST(DDPackageTest, GroverRetainsCompactAccurateState) {
  constexpr size_t qubits = 20;
  auto packageOwner = value(Package::create(qubits));
  auto& package = *packageOwner;
  auto state = value(makeZeroState(qubits, package));
  Controls controls;
  std::array<mEdge, qubits> h{};
  std::array<mEdge, qubits> x{};
  for (Qubit q = 0; q < qubits; ++q) {
    h[q] = value(makeGate(package, H_MAT, {q}));
    x[q] = value(makeGate(package, X_MAT, {q}));
    package.incRef(h[q]);
    package.incRef(x[q]);
    if (q < qubits - 1) {
      controls.emplace(q);
    }
    state = package.applyOperation(h[q], state);
  }
  const auto oracle = value(makeGate(package, Z_MAT, {qubits - 1}, controls));
  package.incRef(oracle);

  // Contract the entire DD against Grover's analytic two-amplitude state.
  // Memoization keeps this check proportional to the reachable DD size.
  using Number = std::complex<fp>;
  using Moments = std::pair<fp, Number>;
  std::unordered_map<const vNode*, Moments> memo;
  const auto moments = [&memo](const auto& visit,
                               const vNode* node) -> Moments {
    if (node == nullptr) {
      return {1., 1.};
    }
    if (const auto it = memo.find(node); it != memo.end()) {
      return it->second;
    }
    Moments result{};
    for (const auto& edge : node->e) {
      if (!edge.w.exactlyZero()) {
        const Number weight{static_cast<std::complex<fp>>(edge.w)};
        const auto [norm, sum] = visit(visit, edge.p);
        result.first += std::norm(weight) * norm;
        result.second += weight * sum;
      }
    }
    memo.emplace(node, result);
    return result;
  };
  const auto dimension = std::ldexp(1., static_cast<int>(qubits));
  const auto theta = std::asin(1. / std::sqrt(dimension));
  const auto iterations =
      static_cast<size_t>(std::numbers::pi_v<fp> / (4 * theta));
  fp maxNormError = 0.;
  fp maxInfidelity = 0.;
  size_t peakNodes = 0;
  for (size_t k = 1; k <= iterations; ++k) {
    state = package.applyOperation(oracle, state);
    for (const auto& gate : h) {
      state = package.applyOperation(gate, state);
    }
    for (const auto& gate : x) {
      state = package.applyOperation(gate, state);
    }
    state = package.applyOperation(oracle, state);
    for (const auto& gate : x) {
      state = package.applyOperation(gate, state);
    }
    for (const auto& gate : h) {
      state = package.applyOperation(gate, state);
    }
    memo.clear();
    const auto [nodeNorm, nodeSum] = moments(moments, state.p);
    const Number root{static_cast<std::complex<fp>>(state.w)};
    const auto norm = std::norm(root) * nodeNorm;
    const Number marked{
        value(state.getValueByPath(qubits, std::string(qubits, '1'))),
    };
    const auto angle = static_cast<fp>((2 * k) + 1) * theta;
    const auto overlap =
        std::sin(angle) * marked +
        std::cos(angle) / std::sqrt(dimension - 1) * (root * nodeSum - marked);
    maxNormError = std::max(maxNormError, std::abs(norm - 1));
    maxInfidelity =
        std::max(maxInfidelity, std::abs((std::norm(overlap) / norm) - 1));
    peakNodes = std::max(peakNodes, memo.size());
  }
  EXPECT_LT(maxNormError, 1e-10);
  EXPECT_LT(maxInfidelity, 1e-12);
  EXPECT_LE(peakNodes, 4 * qubits * qubits);
  package.decRef(oracle);
  for (size_t q = 0; q < qubits; ++q) {
    package.decRef(h[q]);
    package.decRef(x[q]);
  }
  package.decRef(state);
}

TEST(DDPackageTest, NearZeroNormalize) {
  auto dd = value(Package::create(1));
  const auto tiny = ComplexNumbers::tolerance() / 10;
  const auto check = [&]<class Node> {
    std::array<CachedEdge<Node>, std::tuple_size_v<decltype(Node::e)>>
        computed{};
    computed.fill(CachedEdge<Node>::terminal(ComplexValue{tiny}));
    const auto result = dd->makeDDNode(0, computed);
    EXPECT_TRUE(result.isTerminal());
    EXPECT_TRUE(result.w.exactlyZero());

    decltype(Node::e) interned{};
    interned.fill(Edge<Node>::terminal(dd->cn.lookup(tiny)));
    EXPECT_TRUE(dd->makeDDNode(0, interned).isZeroTerminal());
  };
  check.operator()<vNode>();
  check.operator()<mNode>();
}

TEST(DDPackageTest, DestructiveMeasurementAll) {
  auto dd = value(Package::create(4));
  auto const hGate0 = getDD(TestGate(0, Fixture::H), *dd);
  auto const hGate1 = getDD(TestGate(1, Fixture::H), *dd);
  auto const plusMatrix = dd->multiply(hGate0, hGate1);
  auto const zeroState = value(makeZeroState(2, *dd));
  auto plusState = dd->multiply(plusMatrix, zeroState);
  dd->incRef(plusState);

  std::mt19937_64 mt{0}; // NOLINT(ms

  const CVec vBefore = value(dd::getVector(plusState));

  ASSERT_EQ(vBefore[0], vBefore[1]);
  ASSERT_EQ(vBefore[0], vBefore[2]);
  ASSERT_EQ(vBefore[0], vBefore[3]);

  const std::string m = value(dd->measureAll(plusState, true, mt));

  const CVec vAfter = value(dd::getVector(plusState));
  const int i = std::stoi(m, nullptr, 2);

  ASSERT_EQ(vAfter[static_cast<std::size_t>(i)], 1.);
}

TEST(DDPackageTest, MeasurementProbabilitiesMatchDenseState) {
  auto dd = value(Package::create(2));
  for (const CVec& amplitudes : {
           CVec{0.5, 0.5, 0.5, 0.5},
           CVec{{0., 0.5}, 0.5, 0., SQRT2_2},
           CVec{1., 0., 0., 1.},
       }) {
    const auto state = value(makeStateFromVector(amplitudes, *dd));
    for (Qubit qubit = 0; qubit < 2; ++qubit) {
      std::array<fp, 2> expected{};
      for (size_t i = 0; i < amplitudes.size(); ++i) {
        expected[(i >> qubit) & 1U] += std::norm(amplitudes[i]);
      }
      const auto [zero, one] =
          value(Package::measurementProbabilities(state, qubit, 1.5));
      EXPECT_NEAR(zero, expected[0], 1e-12);
      EXPECT_NEAR(one, expected[1], 1e-12);
    }
    dd->decRef(state);
  }
}

TEST(DDPackageTest, DestructiveMeasurementOne) {
  auto dd = value(Package::create(4));
  auto const hGate0 = getDD(TestGate(0, Fixture::H), *dd);
  auto const hGate1 = getDD(TestGate(1, Fixture::H), *dd);
  auto const plusMatrix = dd->multiply(hGate0, hGate1);
  auto const zeroState = value(makeZeroState(2, *dd));
  auto plusState = dd->multiply(plusMatrix, zeroState);
  dd->incRef(plusState);

  std::mt19937_64 mt{0}; // NOLINT(cert-msc51-cpp)

  const char m = value(dd->measureOneCollapsing(plusState, 0, mt));
  const CVec vAfter = value(dd::getVector(plusState));

  ASSERT_EQ(m, '0');
  ASSERT_EQ(vAfter[0], SQRT2_2);
  ASSERT_EQ(vAfter[2], SQRT2_2);
  ASSERT_EQ(vAfter[1], 0.);
  ASSERT_EQ(vAfter[3], 0.);
}

TEST(DDPackageTest, CollapsingMeasurementPreservesComplexAmplitudes) {
  auto packageOwner = value(Package::create(3));
  auto& package = *packageOwner;
  for (const std::complex<fp> phase :
       {std::complex<fp>{1., 0.}, {0., 1.}, {-1., 0.}}) {
    CVec amplitudes{
        0., {0.25, 0.25}, {-0.5, 0.5}, 0., {0.25, -0.25}, 0., 0.5, 0.,
    };
    for (auto& amplitude : amplitudes) {
      amplitude *= phase;
    }
    const auto original = value(makeStateFromVector(amplitudes, package));
    for (Qubit qubit = 0; qubit < 3; ++qubit) {
      const auto bit = size_t{1} << qubit;
      for (const bool one : {false, true}) {
        for (const bool reset : {false, true}) {
          SCOPED_TRACE(::testing::Message() << "qubit " << qubit << ", one "
                                            << one << ", reset " << reset);
          fp probability = 0.;
          for (size_t i = 0; i < amplitudes.size(); ++i) {
            if (((i & bit) != 0) == one) {
              probability += std::norm(amplitudes[i]);
            }
          }
          auto state = original;
          package.incRef(state);
          package.collapse(state, qubit, one, probability, reset);
          const auto actual = value(dd::getVector(state));
          for (size_t i = 0; i < amplitudes.size(); ++i) {
            // A reset moves the kept amplitudes to the qubit's |0>.
            const auto source = reset && one ? i | bit : i;
            const bool kept = reset ? (i & bit) == 0 : ((i & bit) != 0) == one;
            const auto expected =
                kept ? amplitudes[source] / std::sqrt(probability)
                     : std::complex<fp>{};
            EXPECT_NEAR(std::abs(actual[i] - expected), 0., 1e-12);
          }
          package.decRef(state);
        }
      }
    }
    package.decRef(original);
    package.garbageCollect(true);
    EXPECT_EQ(PackageInternals::vUniqueTable(package).getNumEntries(), 0);
  }
}

TEST(DDPackageTest, ResetLeavesQubitInZero) {
  auto packageOwner = value(Package::create(2));
  auto& package = *packageOwner;
  const CVec amplitudes{0.5, {0., 0.5}, -0.5, 0.5};
  std::mt19937_64 rng(3);
  for (size_t trial = 0; trial < 8; ++trial) {
    auto state = value(makeStateFromVector(amplitudes, package));
    MQT_ASSERT_SUCCESS(package.resetQubit(state, 0, rng));
    const auto actual = value(dd::getVector(state));
    EXPECT_EQ(actual[1], 0.);
    EXPECT_EQ(actual[3], 0.);
    EXPECT_NEAR(std::norm(actual[0]) + std::norm(actual[2]), 1., 1e-12);
    package.decRef(state);
  }
  auto state = value(makeZeroState(1, package));
  EXPECT_EQ(errorCode([&] { return package.resetQubit(state, 1, rng); }),
            std::errc::invalid_argument);
  package.decRef(state);
}

TEST(DDPackageTest, FullMeasurementPreservesBitOrder) {
  auto packageOwner = value(Package::create(17));
  auto& package = *packageOwner;
  std::vector<bool> bits(17);
  bits[0] = bits[5] = bits[16] = true;
  auto state = value(makeBasisState(17, bits, package));
  std::string expected(17, '0');
  expected[0] = expected[11] = expected[16] = '1';
  std::mt19937_64 actualRng(17);
  for (const bool collapse : {false, true}) {
    EXPECT_EQ(value(package.measureAll(state, collapse, actualRng)), expected);
    EXPECT_EQ(value(dd::getValueByIndex(state, (1U << 16U) | (1U << 5U) | 1U)),
              1.);
  }
  package.decRef(state);
}

TEST(DDPackageTest, ExportPolarPhaseFormatted) {
  std::string phaseStringStorage;
  llvm::raw_string_ostream phaseString(phaseStringStorage);

  // zero case
  printPhaseFormatted(phaseString, 0);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 0)");
  phaseString.str().clear();

  // one cases
  printPhaseFormatted(phaseString, 0.5 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ/2)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, -0.5 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(-iπ/2)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, -PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(-iπ)");
  phaseString.str().clear();

  // 1/sqrt(2) cases
  printPhaseFormatted(phaseString, SQRT2_2 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ/√2)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 2 * SQRT2_2 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 2/√2)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 0.5 * SQRT2_2 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ/(2√2))");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 0.75 * SQRT2_2 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 3/(4√2))");
  phaseString.str().clear();

  // pi cases mhhh pie
  printPhaseFormatted(phaseString, 2 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 2)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 0.75 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 3/4)");
  phaseString.str().clear();

  printPhaseFormatted(phaseString, 0.25 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ/4)");
  phaseString.str().clear();

  // general case
  printPhaseFormatted(phaseString, 0.12345 * PI);
  EXPECT_STREQ(phaseString.str().c_str(), "ℯ(iπ 0.12345)");
  phaseString.str().clear();
}

TEST(DDPackageTest, BasicNumericStabilityTest) {
  using limits = std::numeric_limits<fp>;
  EXPECT_EQ(SQRT2_2, std::sqrt(0.5));

  auto dd = value(Package::create(1));
  auto const state = value(makeZeroState(1, *dd));
  auto const h = getDD(TestGate(0, Fixture::H), *dd);
  auto const state1 = dd->multiply(h, state);
  auto const z = getDD(TestGate(0, Fixture::Z), *dd);
  auto const result = dd->multiply(z, state1);

  const auto topWeight = result.w.toString(false, limits::max_digits10);
  const auto leftWeight =
      result.p->e[0].w.toString(false, limits::max_digits10);
  const auto rightWeight =
      result.p->e[1].w.toString(false, limits::max_digits10);
  EXPECT_EQ(topWeight, "1");
  EXPECT_EQ(leftWeight, std::format("{:.{}g}", SQRT2_2, limits::max_digits10));
  EXPECT_EQ(rightWeight,
            std::format("{:.{}g}", -SQRT2_2, limits::max_digits10));
}

TEST(DDPackageTest, NormalizationNumericStabilityTest) {
  auto dd = value(Package::create(1));
  const auto phaseMatrix = [](const fp angle) {
    return GateMatrix{1, 0, 0, std::polar(1., angle)};
  };
  for (std::size_t x = 23; x <= 50; ++x) {
    const auto lambda = PI / static_cast<fp>(1ULL << x);
    auto const p = value(makeGate(*dd, phaseMatrix(lambda), {0}));
    auto const pdag = value(makeGate(*dd, phaseMatrix(-lambda), {0}));
    auto const result = dd->multiply(p, pdag);
    EXPECT_TRUE(dd::isIdentity(result, false));
    dd->reset();
  }
}

TEST(DDPackageTest, expectationValueGlobalOperators) {
  constexpr Qubit maxQubits = 3;
  const auto dd = value(Package::create(maxQubits));
  for (Qubit nrQubits = 1; nrQubits < maxQubits + 1; ++nrQubits) {
    const auto zeroState = value(makeZeroState(nrQubits, *dd));

    // Definition global operators
    const auto singleSiteX = getDD(TestGate(0, Fixture::X), *dd);
    auto globalX = singleSiteX;

    const auto singleSiteZ = getDD(TestGate(0, Fixture::Z), *dd);
    auto globalZ = singleSiteZ;

    const auto singleSiteHadamard = getDD(TestGate(0, Fixture::H), *dd);
    auto globalHadamard = singleSiteHadamard;

    for (Qubit i = 1; i < nrQubits; ++i) {
      globalX = value(dd->kronecker(globalX, singleSiteX, 1));
      globalZ = value(dd->kronecker(globalZ, singleSiteZ, 1));
      globalHadamard =
          value(dd->kronecker(globalHadamard, singleSiteHadamard, 1));
    }

    // Global Expectation values
    EXPECT_EQ(value(dd->expectationValue(globalX, zeroState)), 0);
    EXPECT_EQ(value(dd->expectationValue(globalZ, zeroState)), 1);
    EXPECT_EQ(value(dd->expectationValue(globalHadamard, zeroState)),
              std::pow(SQRT2_2, nrQubits));
  }
}

TEST(DDPackageTest, expectationValueLocalOperators) {
  constexpr Qubit maxQubits = 3;
  const auto dd = value(Package::create(maxQubits));
  for (Qubit nrQubits = 1; nrQubits < maxQubits + 1; ++nrQubits) {
    const auto zeroState = value(makeZeroState(nrQubits, *dd));

    // Local expectation values at each site
    for (Qubit site = 0; site < nrQubits - 1; ++site) {
      // Definition local operators
      auto const xGate = getDD(TestGate(site, Fixture::X), *dd);
      auto const zGate = getDD(TestGate(site, Fixture::Z), *dd);
      auto const hadamard = getDD(TestGate(site, Fixture::H), *dd);

      EXPECT_EQ(value(dd->expectationValue(xGate, zeroState)), 0);
      EXPECT_EQ(value(dd->expectationValue(zGate, zeroState)), 1);
      EXPECT_EQ(value(dd->expectationValue(hadamard, zeroState)), SQRT2_2);
    }
  }
}

TEST(DDPackageTest, ExpectationValueRejectsLargerObservable) {
  constexpr auto nrQubits = 2U;

  const auto dd = value(Package::create(nrQubits));
  const auto zeroState = value(makeZeroState(nrQubits - 1, *dd));
  const auto xGate = getDD(TestGate(1, Fixture::X), *dd);

  EXPECT_EQ(errorCode([&] { return dd->expectationValue(xGate, zeroState); }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, DDFromSingleQubitMatrix) {
  const auto inputMatrix = CMat{{SQRT2_2, SQRT2_2}, {SQRT2_2, -SQRT2_2}};

  constexpr auto nrQubits = 1U;
  const auto dd = value(Package::create(nrQubits));
  const auto matDD = value(dd->makeDDFromMatrix(inputMatrix));
  const auto outputMatrix = value(dd::getMatrix(matDD, dd->qubits()));

  EXPECT_EQ(inputMatrix, outputMatrix);
}

TEST(DDPackageTest, DDFromTwoQubitMatrix) {
  const auto inputMatrix =
      CMat{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 0, 1}, {0, 0, 1, 0}};

  constexpr auto nrQubits = 2U;
  const auto dd = value(Package::create(nrQubits));
  const auto matDD = value(dd->makeDDFromMatrix(inputMatrix));
  const auto outputMatrix = value(dd::getMatrix(matDD, dd->qubits()));

  EXPECT_EQ(inputMatrix, outputMatrix);
}

TEST(DDPackageTest, DDFromTwoQubitAsymmetricalMatrix) {
  const auto inputMatrix = CMat{
      {SQRT2_2, SQRT2_2, 0, 0},
      {-SQRT2_2, SQRT2_2, 0, 0},
      {0, 0, SQRT2_2, -SQRT2_2},
      {0, 0, SQRT2_2, SQRT2_2},
  };

  constexpr auto nrQubits = 2U;
  const auto dd = value(Package::create(nrQubits));
  const auto matDD = value(dd->makeDDFromMatrix(inputMatrix));
  const auto outputMatrix = value(dd::getMatrix(matDD, dd->qubits()));

  EXPECT_EQ(inputMatrix, outputMatrix);
}

TEST(DDPackageTest, DDFromThreeQubitMatrix) {
  const auto inputMatrix = CMat{
      {1, 0, 0, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 0, 0, 0, 0},
      {0, 0, 1, 0, 0, 0, 0, 0}, {0, 0, 0, 1, 0, 0, 0, 0},
      {0, 0, 0, 0, 1, 0, 0, 0}, {0, 0, 0, 0, 0, 1, 0, 0},
      {0, 0, 0, 0, 0, 0, 0, 1}, {0, 0, 0, 0, 0, 0, 1, 0},
  };

  constexpr auto nrQubits = 3U;
  const auto dd = value(Package::create(nrQubits));
  const auto matDD = value(dd->makeDDFromMatrix(inputMatrix));

  const auto outputMatrix = value(dd::getMatrix(matDD, dd->qubits()));

  EXPECT_EQ(inputMatrix, outputMatrix);
}

TEST(DDPackageTest, DDFromEmptyMatrix) {
  const auto inputMatrix = CMat{};

  constexpr auto nrQubits = 3U;
  const auto dd = value(Package::create(nrQubits));
  EXPECT_TRUE(value(dd->makeDDFromMatrix(inputMatrix)).isOneTerminal());
}

TEST(DDPackageTest, DDFromNonPowerOfTwoMatrix) {
  auto const inputMatrix = CMat{{0, 1, 2}, {3, 4, 5}, {6, 7, 8}};

  constexpr auto nrQubits = 3U;
  const auto dd = value(Package::create(nrQubits));
  EXPECT_EQ(errorCode([&] { return dd->makeDDFromMatrix(inputMatrix); }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, DDFromNonSquareMatrix) {
  const auto inputMatrix = CMat{{0, 1, 2, 3}, {4, 5, 6, 7}};

  constexpr auto nrQubits = 3U;
  const auto dd = value(Package::create(nrQubits));
  EXPECT_EQ(errorCode([&] { return dd->makeDDFromMatrix(inputMatrix); }),
            std::errc::invalid_argument);
}

TEST(DDPackageTest, DDFromSingleElementMatrix) {
  const auto inputMatrix = CMat{{1}};

  constexpr auto nrQubits = 1U;
  const auto dd = value(Package::create(nrQubits));

  EXPECT_TRUE(value(dd->makeDDFromMatrix(inputMatrix)).isOneTerminal());
}

// clang-format off
constexpr TwoQubitGateMatrix CX_MAT{
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 0, 1,
    0, 0, 1, 0,
};
constexpr TwoQubitGateMatrix CZ_MAT{
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, -1,
};
// clang-format on

TEST(DDPackageTest, TwoQubitControlledGateDDConstruction) {
  constexpr auto nrQubits = 5U;
  const auto dd = value(Package::create(nrQubits));

  const auto gateMatrices =
      std::vector{std::pair{X_MAT, CX_MAT}, std::pair{Z_MAT, CZ_MAT}};

  // For every combination of control and target, the two-target matrix and
  // the controlled one-target matrix must give the same DD.
  for (const auto& [gateMatrix, controlledGateMatrix] : gateMatrices) {
    for (Qubit control = 0; control < nrQubits; ++control) {
      for (Qubit target = 0; target < nrQubits; ++target) {
        if (control == target) {
          continue;
        }
        const auto controlledGateDD =
            value(makeGate(*dd, controlledGateMatrix, {control, target}));
        const auto gateDD =
            value(makeGate(*dd, gateMatrix, {target}, {Control{control}}));
        EXPECT_EQ(controlledGateDD, gateDD);
      }
    }
  }
}

TEST(DDPackageTest, TwoQubitControlledGateDDConstructionNegativeControls) {
  constexpr auto nrQubits = 5U;
  const auto dd = value(Package::create(nrQubits));

  const auto gateMatrices =
      std::vector{std::pair{X_MAT, CX_MAT}, std::pair{Z_MAT, CZ_MAT}};

  // For every combination of controls, control type, and target, the
  // two-target matrix and the controlled one-target matrix must give the same
  // DD.
  for (const auto& [gateMatrix, controlledGateMatrix] : gateMatrices) {
    for (Qubit control0 = 0; control0 < nrQubits; ++control0) {
      for (Qubit control1 = 0; control1 < nrQubits; ++control1) {
        if (control0 == control1) {
          continue;
        }
        for (Qubit target = 0; target < nrQubits; ++target) {
          if (control0 == target || control1 == target) {
            continue;
          }
          for (const auto controlType :
               {Control::Type::Pos, Control::Type::Neg}) {
            const auto controlledGateDD =
                value(makeGate(*dd, controlledGateMatrix, {control1, target},
                               Controls{{control0, controlType}}));
            const auto gateDD =
                value(makeGate(*dd, gateMatrix, {target},
                               Controls{{control0, controlType}, control1}));
            EXPECT_EQ(controlledGateDD, gateDD);
          }
        }
      }
    }
  }
}

TEST(DDPackageTest, TwoQubitGateDDConstruction) {
  constexpr auto nrQubits = 4U;
  const auto dd = value(Package::create(nrQubits));

  const auto decomposition = [&](const Controls& extra, const Qubit target0,
                                 const Qubit target1) {
    const auto controlledX = [&](const Qubit control, const Qubit target) {
      auto controls = extra;
      controls.emplace(control);
      return value(makeGate(*dd, X_MAT, {target}, controls));
    };
    const auto first = controlledX(target0, target1);
    const auto middle = controlledX(target1, target0);
    return dd->multiply(first, dd->multiply(middle, first));
  };

  for (Qubit target0 = 0; target0 < nrQubits; ++target0) {
    for (Qubit target1 = 0; target1 < nrQubits; ++target1) {
      if (target0 == target1) {
        continue;
      }

      EXPECT_EQ(value(makeGate(*dd, SWAP_MAT, {target0, target1})),
                decomposition({}, target0, target1));

      for (Qubit extra = 0; extra < nrQubits; ++extra) {
        if (extra == target0 || extra == target1) {
          continue;
        }
        for (const auto type : {Control::Type::Pos, Control::Type::Neg}) {
          const Control control{extra, type};
          const Controls controls{control};
          const auto controlled =
              value(makeGate(*dd, SWAP_MAT, {target0, target1}, controls));
          EXPECT_EQ(controlled, decomposition(controls, target0, target1));
        }
      }
    }
  }
}

TEST(DDPackageTest, ThreeQubitGateDDConstruction) {
  constexpr auto nrQubits = 4U;
  const auto dd = value(Package::create(nrQubits));

  const auto decomposition = [&](Controls controls, const Qubit control0,
                                 const Qubit control1, const Qubit target) {
    controls.emplace(control0);
    controls.emplace(control1);
    return value(makeGate(*dd, X_MAT, {target}, controls));
  };

  for (Qubit control0 = 0; control0 < nrQubits; ++control0) {
    for (Qubit control1 = 0; control1 < nrQubits; ++control1) {
      if (control0 == control1) {
        continue;
      }
      for (Qubit target = 0; target < nrQubits; ++target) {
        if (target == control0 || target == control1) {
          continue;
        }

        EXPECT_EQ(value(makeGate(*dd, CCX_MAT, {control0, control1, target})),
                  decomposition({}, control0, control1, target));

        for (Qubit extra = 0; extra < nrQubits; ++extra) {
          if (extra == control0 || extra == control1 || extra == target) {
            continue;
          }
          for (const auto type : {Control::Type::Pos, Control::Type::Neg}) {
            const Control control{extra, type};
            const Controls controls{control};
            const auto controlled = value(
                makeGate(*dd, CCX_MAT, {control0, control1, target}, controls));
            EXPECT_EQ(controlled,
                      decomposition(controls, control0, control1, target));
          }
        }
      }
    }
  }
}

TEST(DDPackageTest, ArithmeticAcrossSkippedMatrixLevels) {
  constexpr auto qubits = 6U;
  constexpr auto dimension = 1U << qubits;
  auto packageOwner = value(Package::create(qubits));
  auto& package = *packageOwner;
  auto x = package.multiply(value(makeGate(package, H_MAT, {qubits - 1})),
                            value(makeGate(package, X_MAT, {0})));
  x.w = package.cn.lookup(ComplexValue{x.w} * ComplexValue{0.3, -0.7});
  const auto y = package.multiply(
      value(makeGate(package, GateMatrix{0, {0, -1}, {0, 1}, 0}, {qubits - 1})),
      value(makeGate(package, S_MAT, {0})));
  const auto low = value(makeGate(package, H_MAT, {0}));
  const std::array operands{x, y, low};
  for (const auto& operand : operands) {
    package.incRef(operand);
  }
  for (const auto& left : operands) {
    for (const auto& right : operands) {
      const auto a = value(dd::getMatrix(left, qubits));
      const auto b = value(dd::getMatrix(right, qubits));
      for (const bool collect : {false, true}) {
        if (collect) {
          package.garbageCollect(true);
        }
        const auto sum = value(dd::getMatrix(package.add(left, right), qubits));
        const auto product =
            value(dd::getMatrix(package.multiply(left, right), qubits));
        for (size_t row = 0; row < dimension; ++row) {
          for (size_t col = 0; col < dimension; ++col) {
            std::complex<fp> expected{};
            for (size_t inner = 0; inner < dimension; ++inner) {
              expected += a[row][inner] * b[inner][col];
            }
            EXPECT_NEAR(std::abs(product[row][col] - expected), 0., 1e-12);
            EXPECT_NEAR(std::abs(sum[row][col] - a[row][col] - b[row][col]), 0.,
                        1e-12);
          }
        }
      }
    }
  }
  // A scalar vector still needs zero extension through skipped matrix levels.
  const auto vector = value(dd::getVector(package.multiply(x, vEdge::one())));
  const auto matrix = value(dd::getMatrix(x, qubits));
  ASSERT_EQ(vector.size(), dimension);
  for (size_t row = 0; row < dimension; ++row) {
    EXPECT_NEAR(std::abs(vector[row] - matrix[row][0]), 0., 1e-12);
  }
  for (const auto& operand : operands) {
    package.decRef(operand);
  }
}

TEST(DDPackageTest, MatrixVectorProductsKeepTheirWidthsAcrossCalls) {
  auto dd = value(Package::create(3));
  const auto low = value(makeGate(*dd, X_MAT, {0}));
  const auto high = value(makeGate(*dd, X_MAT, {2}));
  const auto both = dd->multiply(high, low);
  const auto input = value(makeZeroState(1, *dd));

  const auto wide = dd->multiply(both, input);
  EXPECT_EQ(value(getVector(wide)), (CVec{0., 0., 0., 0., 0., 1., 0., 0.}));
  EXPECT_EQ(value(getVector(dd->multiply(low, input))), (CVec{0., 1.}));

  // Even the implicit identity below the high gate needs a vector level.
  std::string storage;
  llvm::raw_string_ostream stream(storage);
  serialize(dd->multiply(high, input), stream);
  const auto restored = value(dd->deserialize<vNode>(stream.str()));
  EXPECT_EQ(value(getVector(restored)), (CVec{0., 0., 0., 0., 1., 0., 0., 0.}));
}

TEST(DDPackageTest, VectorPaddingPreservesIncomingScale) {
  auto dd = value(Package::create(1));
  const auto tiny = ComplexNumbers::tolerance() / 2.;
  const auto scalar = vEdge::terminal(dd->cn.lookupRoot({0., tiny}));
  const auto scaledX =
      value(dd->makeDDFromMatrix({{0., 1. / tiny}, {1. / tiny, 0.}}));
  EXPECT_EQ(value(getVector(dd->multiply(scaledX, scalar))),
            (CVec{0., {0., 1.}}));
}

TEST(DDPackageTest, InnerProductTopNodeConjugation) {
  // 2 qubit state is rotated Rxx(-2) equivalent to
  // Ising model evolution up to a time T=1
  constexpr auto nrQubits = 2U;
  const auto dd = value(Package::create(nrQubits));
  const auto zeroState = value(makeZeroState(nrQubits, *dd));
  const auto cosTheta = std::cos(1.);
  const auto sinTheta = std::sin(1.);
  const std::complex<fp> iSinTheta{0., sinTheta};
  // clang-format off
  const TwoQubitGateMatrix evolutionMatrix{
      cosTheta,  0,         0,         iSinTheta,
      0,         cosTheta,  iSinTheta, 0,
      0,         iSinTheta, cosTheta,  0,
      iSinTheta, 0,         0,         cosTheta,
  };
  // clang-format on
  const auto rxx = value(makeGate(*dd, evolutionMatrix, {0, 1}));
  const auto op = getDD(TestGate(0, Fixture::Z), *dd);

  const auto evolvedState = dd->multiply(rxx, zeroState);

  // Actual evolution results in approximately -0.416
  // If the top node in the inner product is not conjugated properly,
  // it will result in +0.416.
  EXPECT_NEAR(value(dd->expectationValue(op, evolvedState)), -0.416, 0.001);
}

// A cached terminal result has a null node pointer and must still count as a
// cache hit. Repeated zero products must not allocate or leak nodes.
TEST(DDPackageTest, CTPerformanceRegressionTest) {
  constexpr auto nqubits = 1U;
  auto dd = value(Package::create(nqubits));

  const auto dd1 = value(makeGate(*dd, ZERO_PROJECTOR, {0U}));
  const auto dd2 = value(makeGate(*dd, ONE_PROJECTOR, {0U}));
  constexpr auto repetitions = 10U;
  for (auto i = 0U; i < repetitions; ++i) {
    dd->multiply(dd1, dd2);
  }
  const auto& ct = PackageInternals::matrixMatrixMultiplication(*dd);
  EXPECT_EQ(ct.getStats().lookups, repetitions);
  EXPECT_EQ(ct.getStats().hits, repetitions - 1U);

  dd->garbageCollect(true);
  EXPECT_EQ(PackageInternals::mMemoryManager(*dd).getStats().numUsed, 0U);
}

TEST(DDPackageTest, AddCacheKeyRetainsCommonScale) {
  auto packageOwner = value(Package::create(1));
  auto& package = *packageOwner;
  const auto zero = package.makeDDNode<vNode, CachedEdge>(
      0, {vCachedEdge::one(), vCachedEdge::zero()});
  const auto one = package.makeDDNode<vNode, CachedEdge>(
      0, {vCachedEdge::zero(), vCachedEdge::one()});
  ASSERT_NE(zero.p, one.p);

  const auto first = PackageInternals::add2(
      package, vCachedEdge{zero.p, ComplexValue{0., -0.375}},
      vCachedEdge{one.p, ComplexValue{0.75, 0.}});
  const auto lookups = PackageInternals::vectorAdd(package).getStats().lookups;
  const auto hits = PackageInternals::vectorAdd(package).getStats().hits;

  const auto second = PackageInternals::add2(
      package, vCachedEdge{zero.p, ComplexValue{0., -0.75}},
      vCachedEdge{one.p, ComplexValue{1.5, 0.}});
  EXPECT_EQ(first.p, second.p);
  EXPECT_EQ(PackageInternals::vectorAdd(package).getStats().lookups,
            lookups + 1);
  EXPECT_EQ(PackageInternals::vectorAdd(package).getStats().hits, hits + 1);
}

TEST(DDPackageTest, AdditionCacheAdaptsToRepeatedOperands) {
  constexpr Qubit qubits = 10;
  constexpr auto dimension = size_t{1} << qubits;
  // Additions of shared matrix structure repeat, so the cache must stay in
  // use: Grover iterations as a matrix hit in about half of all lookups.
  {
    auto packageOwner = value(Package::create(qubits));
    auto& package = *packageOwner;
    Controls controls;
    for (Qubit q = 0; q + 1 < qubits; ++q) {
      controls.emplace(q);
    }
    auto matrix = mEdge::one();
    package.incRef(matrix);
    const auto apply = [&](const mEdge& gate) {
      matrix = package.applyOperation(gate, matrix);
    };
    const auto layer = [&](const GateMatrix& gate) {
      for (Qubit q = 0; q < qubits; ++q) {
        apply(value(makeGate(package, gate, {q})));
      }
    };
    layer(H_MAT);
    for (size_t iteration = 0; iteration < 6; ++iteration) {
      apply(value(makeGate(package, Z_MAT, {qubits - 1}, controls)));
      layer(H_MAT);
      layer(X_MAT);
      apply(value(makeGate(package, Z_MAT, {qubits - 1}, controls)));
      layer(X_MAT);
      layer(H_MAT);
    }
    const auto& stats = PackageInternals::matrixAdd(package).getStats();
    EXPECT_GT(stats.lookups, 8192U);
    EXPECT_GT(4 * stats.hits, stats.lookups);
  }
  // Additions of unshared states never repeat. The lowest levels then stay
  // uncached, so most additions skip the table, and the sum stays exact.
  auto packageOwner = value(Package::create(qubits));
  auto& package = *packageOwner;
  CVec left(dimension);
  CVec right(dimension);
  for (size_t i = 0; i < dimension; ++i) {
    left[i] = {std::cos(static_cast<fp>(i)),
               std::sin(1.5 * static_cast<fp>(i))};
    right[i] = {std::sin(0.7 * static_cast<fp>(i)),
                std::cos(2.3 * static_cast<fp>(i))};
  }
  const auto scale = [](CVec& vector) {
    fp norm = 0.;
    for (const auto& entry : vector) {
      norm += std::norm(entry);
    }
    for (auto& entry : vector) {
      entry /= std::sqrt(norm);
    }
  };
  scale(left);
  scale(right);
  const auto x = value(makeStateFromVector(left, package));
  const auto y = value(makeStateFromVector(right, package));
  constexpr size_t repetitions = 24;
  auto sum = y;
  for (size_t i = 0; i < repetitions; ++i) {
    sum = package.add(x, sum);
  }
  const auto amplitudes = value(getVector(sum));
  for (size_t i = 0; i < dimension; ++i) {
    const auto expected = (static_cast<fp>(repetitions) * left[i]) + right[i];
    EXPECT_NEAR(std::abs(amplitudes[i] - expected), 0., 1e-10);
  }
  // Every sum visits one node pair per node of a full binary tree.
  const auto additions = repetitions * (dimension - 1);
  EXPECT_LT(2 * PackageInternals::vectorAdd(package).getStats().lookups,
            additions);
}

TEST(DDPackageTest, WideCoherentAdditionRetainsNormalizationAndPhase) {
  for (const size_t width : {8U, 120U, 150U}) {
    for (const ComplexValue phase : {ComplexValue{1., 0.}, {0., 1.}}) {
      SCOPED_TRACE(::testing::Message()
                   << width << " / "
                   << ComplexValue::toString(phase.r, phase.i));
      auto package = value(Package::create(width));
      const auto plus = value(makeBasisState(
          width, std::vector(width, BasisStates::plus), *package));
      const auto minus = value(makeBasisState(
          width, std::vector(width, BasisStates::minus), *package));
      for (const fp scale : {1e-200, 0.5, 0.7, 1., 2., 1e200}) {
        SCOPED_TRACE(scale);
        auto sum = PackageInternals::add2(
            *package, vCachedEdge{plus.p, SQRT2_2 * scale},
            vCachedEdge{minus.p, phase * (SQRT2_2 * scale)});
        // Compare the normalized result without losing a tiny vector root.
        sum.w = sum.w / scale;
        auto state = package->cn.lookup(sum);
        package->incRef(state);
        ASSERT_FALSE(state.isZeroTerminal());
        EXPECT_NEAR(package->innerProduct(state, state).r, 1., 1e-11);
        for (size_t qubit = 0; qubit < width; ++qubit) {
          state = package->applyOperation(
              value(makeGate(*package, H_MAT, {static_cast<Qubit>(qubit)})),
              state);
        }
        // H on every wire maps the two product states to distinct basis
        // states.
        const auto zero =
            value(state.getValueByPath(width, std::string(width, '0')));
        const auto one =
            value(state.getValueByPath(width, std::string(width, '1')));
        EXPECT_NEAR(std::abs(zero - std::complex<fp>{SQRT2_2, 0.}), 0., 1e-11);
        EXPECT_NEAR(
            std::abs(one - std::complex<fp>{phase.r, phase.i} * SQRT2_2), 0.,
            1e-11);
        package->decRef(state);
      }
      package->decRef(plus);
      package->decRef(minus);
    }
  }
}

TEST(DDPackageTest, ConjugationAfterGarbageCollection) {
  auto dd = value(Package::create(1));
  const auto input = value(makeStateFromVector({SQRT2_2, {0., SQRT2_2}}, *dd));
  const auto expected = value(dd::getVector(dd->conjugate(input)));

  // Cached results are unreferenced and may be collected and reused.
  ASSERT_TRUE(dd->garbageCollect(true));
  const auto replacement = value(makeZeroState(1, *dd));
  EXPECT_EQ(value(dd::getVector(dd->conjugate(input))), expected);
  dd->decRef(input);
  dd->decRef(replacement);
}

TEST(DDPackageTest, AdditionAfterGarbageCollection) {
  auto dd = value(Package::create(1));
  const auto a = value(makeStateFromVector({1., 0.}, *dd));
  const auto b = value(makeStateFromVector({0.6, 0.8}, *dd));
  const auto expected = value(dd::getVector(dd->add(a, b)));

  // Cached results are unreferenced and may be collected and reused.
  ASSERT_TRUE(dd->garbageCollect(true));
  const auto replacement = value(makeStateFromVector({0., 1.}, *dd));
  EXPECT_EQ(value(dd::getVector(dd->add(a, b))), expected);
  dd->decRef(a);
  dd->decRef(b);
  dd->decRef(replacement);
}

TEST(DDPackageTest, VectorConjugate) {
  const auto dd = value(Package::create(2));

  EXPECT_EQ(dd->conjugate(vEdge::zero()), vEdge::zero());

  EXPECT_EQ(dd->conjugate(vEdge::one()), vEdge::one());
  EXPECT_EQ(dd->conjugate(vEdge::terminal(dd->cn.lookup(0., 1.))),
            vEdge::terminal(dd->cn.lookup(0., -1.)));

  CVec vec{
      {0., 0.5},
      {0.5 * SQRT2_2, 0.5 * SQRT2_2},
      {0., -0.5},
      {-0.5 * SQRT2_2, -0.5 * SQRT2_2},
  };

  const auto vecDD = value(makeStateFromVector(vec, *dd));
  const auto conjVecDD = dd->conjugate(vecDD);

  const auto conjVec = value(dd::getVector(conjVecDD));
  for (auto i = 0U; i < vec.size(); ++i) {
    constexpr auto tolerance = 1e-10;
    EXPECT_NEAR(conjVec[i].real(), vec[i].real(), tolerance);
    EXPECT_NEAR(conjVec[i].imag(), -vec[i].imag(), tolerance);
  }
}

TEST(DDPackageTest, WideHadamardMatricesPreserveRootScale) {
  constexpr size_t width = 128;
  auto package = value(Package::create(width + 1));
  auto matrix = mEdge::one();
  package->incRef(matrix);
  for (size_t q = 0; q < width; ++q) {
    matrix = package->applyOperation(
        value(makeGate(*package, H_MAT, {static_cast<Qubit>(q)})), matrix);
  }
  const auto expected = std::ldexp(1., -static_cast<int>(width / 2));
  const auto check = [&](const mEdge& value, size_t n, fp amplitude) {
    ASSERT_FALSE(value.isZeroTerminal());
    const auto actual =
        mqt::test::value(value.getValueByPath(n, std::string(n, '0')));
    EXPECT_NEAR(actual.real() / amplitude, 1., 1e-12);
    EXPECT_EQ(actual.imag(), 0.);
  };
  check(matrix, width, expected);
  // A new identity level must preserve the common scale of its children.
  const auto extended = package->makeDDNode(
      width, std::array{matrix, mEdge::zero(), mEdge::zero(), matrix});
  EXPECT_EQ(extended.p, matrix.p);
  EXPECT_EQ(extended.w, matrix.w);
  check(package->conjugateTranspose(matrix), width, expected);
  check(value(package->partialTrace(matrix, std::vector<bool>(width, false))),
        width, expected);
  auto other = value(Package::create(width));
  std::string streamStorage;
  llvm::raw_string_ostream stream(streamStorage);
  serialize(matrix, stream);
  check(value(other->deserialize<mNode>(stream.str())), width, expected);
  const auto h = value(makeGate(*package, H_MAT, {0}));
  for (size_t repetition = 0; repetition < 2; ++repetition) {
    check(value(package->kronecker(matrix, h, 1)), width + 1,
          expected * SQRT2_2);
    check(value(package->kronecker(h, matrix, width)), width + 1,
          expected * SQRT2_2);
    EXPECT_TRUE(dd::isIdentity(package->multiply(matrix, matrix), false));
  }
  package->garbageCollect(true);
  check(matrix, width, expected);
  for (size_t q = width; q-- > 0;) {
    matrix = package->applyOperation(
        value(makeGate(*package, H_MAT, {static_cast<Qubit>(q)})), matrix);
  }
  EXPECT_TRUE(dd::isIdentity(matrix, false));
  package->decRef(matrix);
}

TEST(DDPackageTest, MatrixRootsRemainDistinctAndSurviveCollection) {
  auto package = value(Package::create(1));
  const auto first = mEdge::terminal(package->cn.lookupRoot(1e-100));
  const auto secondValue = std::nextafter(1e-100, 1.);
  const auto second = mEdge::terminal(package->cn.lookupRoot(secondValue));
  package->incRef(first);
  package->incRef(second);
  EXPECT_EQ(package->numReferencedDDs<mNode>(), 2U);
  package->garbageCollect(true);
  EXPECT_EQ(PackageInternals::cUniqueTable(*package).getStats().numEntries, 2U);
  EXPECT_EQ(first.w.real(), 1e-100);
  EXPECT_EQ(second.w.real(), secondValue);
  package->decRef(first);
  package->garbageCollect(true);
  EXPECT_FALSE(package->holdsReference(first));
  EXPECT_EQ(PackageInternals::cUniqueTable(*package).getStats().numEntries, 1U);
  EXPECT_EQ(second.w.real(), secondValue);
  package->decRef(second);
  package->garbageCollect(true);
  EXPECT_EQ(PackageInternals::cUniqueTable(*package).getStats().numEntries, 0U);
  package->reset();
  EXPECT_EQ(package->cn.lookupRoot(1e-100).real(), 1e-100);

  const auto root = package->cn.lookupRoot(ComplexNumbers::tolerance() / 2.);
  EXPECT_EQ(root.real(), ComplexNumbers::tolerance() / 2.);
  const auto ordinary = package->cn.lookup(1.25 * ComplexNumbers::tolerance());
  EXPECT_EQ(ordinary.real(), 1.25 * ComplexNumbers::tolerance());
  EXPECT_EQ(package->cn.lookup(ordinary), ordinary);
}

TEST(DDPackageTest, PreciseMatricesPreserveSmallWeightsLocally) {
  auto ordinary = value(Package::create(1));
  auto precise = value(Package::create(1, {.exactMatrixWeights = true}));
  const auto tiny = ComplexNumbers::tolerance() / 8.;
  const auto matrix = [tiny](const fp weight) {
    return CMat{{1., weight * tiny}, {0., 1.}};
  };
  const auto operand = value(precise->makeDDFromMatrix(matrix(1.)));
  EXPECT_EQ(value(getMatrix(operand, 1)), matrix(1.));
  EXPECT_EQ(value(getMatrix(precise->multiply(operand, operand), 1)),
            matrix(2.));
  EXPECT_EQ(value(getMatrix(value(ordinary->makeDDFromMatrix(matrix(1.))), 1)),
            matrix(0.));

  const std::array scalar{std::complex<fp>{1. - tiny, tiny}};
  EXPECT_EQ(ComplexValue{value(precise->makeGateDD(scalar, {})).w},
            ComplexValue{scalar.front()});
  EXPECT_EQ(value(ordinary->makeGateDD(scalar, {})).w.real(), 1.);
  EXPECT_EQ(precise->cn.lookup(vCachedEdge::terminal(ComplexValue{tiny})),
            vEdge::zero());
}

TEST(DDPackageTest, MatrixSumSkipsCommonIdentityLevels) {
  auto package = value(Package::create(3, {.exactMatrixWeights = true}));
  const auto project = [&](Qubit wire, mEdge edge) {
    const auto zero = mEdge::zero();
    return package->makeDDNode(wire, std::array{edge, zero, zero, zero});
  };
  const auto a = project(0, mEdge::one());
  // Normalizing two identical complex entries can round their ratio above
  // one. A spurious level 1 in the cache would corrupt the one-wire sum.
  const auto b =
      mEdge::terminal(package->cn.lookupRoot({-37. / 99., 73. / 113.}));
  const auto sum = package->add(project(2, a), project(2, b));
  ASSERT_FALSE(sum.isTerminal());
  EXPECT_EQ(sum.p->e[0].minWidth(), 1U);
  EXPECT_EQ(package->add(a, b).minWidth(), 1U);
}

TEST(DDPackageTest, MatrixRootSerializationPreservesSubnormals) {
  auto package = value(Package::create(1));
  for (const fp value :
       {1e-100, 1e-310, std::numeric_limits<fp>::denorm_min()}) {
    SCOPED_TRACE(value);
    const auto root = mEdge::terminal(package->cn.lookupRoot({value, -value}));
    std::string streamStorage;
    llvm::raw_string_ostream stream(streamStorage);
    serialize(root, stream);
    const auto restored =
        mqt::test::value(package->deserialize<mNode>(stream.str()));
    EXPECT_EQ(restored.w.real(), value);
    EXPECT_EQ(restored.w.imag(), -value);
  }
}

TEST(DDPackageTest, LargeMatrixNormalizationPreservesEntries) {
  auto package = value(Package::create(1));
  const auto scale = std::scalbn(1., 600);
  const GateMatrix matrix{
      std::complex<fp>{scale, scale},
      {scale, -scale},
      {-scale, scale},
      {-scale, -scale},
  };
  std::array<mEdge, NEDGE> edges{};
  for (size_t i = 0; i < NEDGE; ++i) {
    edges[i] = mEdge::terminal(package->cn.lookupRoot(ComplexValue{matrix[i]}));
  }
  for (const auto& result : {
           value(makeGate(*package, matrix, {0})),
           package->makeDDNode(0, edges),
       }) {
    for (size_t i = 0; i < NEDGE; ++i) {
      EXPECT_EQ(value(result.getValueByPath(1, std::to_string(i))), matrix[i]);
    }
  }
}

TEST(DDPackageTest, KroneckerRestoresNormalizationAfterInterningChanges) {
  auto package = value(Package::create(2));
  const auto dominant = 1. / std::sqrt(1.25);
  const auto initial =
      package->cn.lookup(dominant + (.8 * ComplexNumbers::tolerance()));
  ASSERT_GT(initial.real(), dominant);
  const auto raw =
      package->makeDDNode(0, std::array{
                                 vCachedEdge::one(),
                                 vCachedEdge::terminal(ComplexValue{.3, .4}),
                             });
  const auto zero = package->makeDDNode(
      0, std::array{vCachedEdge::one(), vCachedEdge::zero()});
  const vEdge x{.p = raw.p, .w = package->cn.lookup(10.)};
  const vEdge y{.p = zero.p, .w = package->cn.lookup(10.)};
  const auto expected =
      value(dd::getValueByIndex(x, 0)) * value(dd::getValueByIndex(y, 0));
  const auto nearer =
      package->cn.lookup(dominant - (.5 * ComplexNumbers::tolerance()));
  ASSERT_NE(nearer, initial);
  for (size_t repetition = 0; repetition < 2; ++repetition) {
    const auto result = value(package->kronecker(x, y, 1));
    EXPECT_NEAR(std::abs(value(dd::getValueByIndex(result, 0)) - expected), 0.,
                1e-13);
  }
}

TEST(DDPackageTest, ErrorsOwnTheirDiagnostics) {
  auto first = Package::create(Package::MAX_POSSIBLE_QUBITS + 1);
  ASSERT_FALSE(first);
  auto error = first.takeError();
  EXPECT_EQ(errorCode([] { return dd::getValueByIndex(vEdge::one(), 1); }),
            std::errc::result_out_of_range);
  std::error_code code;
  llvm::visitErrors(error, [&](const llvm::ErrorInfoBase& info) {
    code = info.convertToErrorCode();
  });
  EXPECT_EQ(code, std::errc::invalid_argument);
  EXPECT_THAT(llvm::toString(std::move(error)),
              testing::HasSubstr("Requested too many qubits"));
}

TEST(DDPackageTest, RejectsInvalidConfigurationBeforeAllocation) {
  EXPECT_EQ(errorCode([&] {
              return Package::create(Package::MAX_POSSIBLE_QUBITS + 1);
            }),
            std::errc::invalid_argument);
  DDPackageConfig config;
  config.utMatNumBucket = 3;
  EXPECT_EQ(errorCode([&] { return Package::create(1, config); }),
            std::errc::invalid_argument);
  config.utMatNumBucket = 0;
  EXPECT_EQ(errorCode([&] { return Package::create(1, config); }),
            std::errc::invalid_argument);
  config.utMatNumBucket = 1;
  for (const auto member : {
           &DDPackageConfig::utVecInitialAllocationSize,
           &DDPackageConfig::utMatInitialAllocationSize,
       }) {
    config.*member = 0;
    EXPECT_EQ(errorCode([&] { return Package::create(1, config); }),
              std::errc::invalid_argument);
    config.*member = 1;
  }
  auto package = value(Package::create(1));
  EXPECT_EQ(errorCode([&] {
              return package->resize(Package::MAX_POSSIBLE_QUBITS + 1);
            }),
            std::errc::invalid_argument);
  EXPECT_EQ(package->qubits(), 1);
  EXPECT_EQ(value(dd::getVector(value(makeZeroState(1, *package)))),
            (CVec{1., 0.}));
}

TEST(DDPackageTest, BinarySerializationPreservesNulsAndRejectsTrailingBytes) {
  auto package = value(Package::create(0));
  std::string bytes;
  llvm::raw_string_ostream output(bytes);
  serialize(vEdge::one(), output);
  ASSERT_EQ(bytes.size(), sizeof(SERIALIZATION_VERSION) + (2 * sizeof(fp)));
  ASSERT_NE(bytes.find('\0'), std::string::npos);
  ASSERT_EQ(bytes.back(), '\0');
  std::string expected(bytes.size(), '\0');
  std::memcpy(expected.data(), &SERIALIZATION_VERSION,
              sizeof(SERIALIZATION_VERSION));
  const fp real = 1.;
  std::memcpy(std::addressof(expected.at(sizeof(SERIALIZATION_VERSION))), &real,
              sizeof(real));
  EXPECT_EQ(bytes, expected);
  EXPECT_EQ(value(package->deserialize<vNode>(bytes)), vEdge::one());
  bytes.push_back('\0');
  EXPECT_EQ(errorCode([&] { return package->deserialize<vNode>(bytes); }),
            std::errc::state_not_recoverable);
}
} // namespace dd
