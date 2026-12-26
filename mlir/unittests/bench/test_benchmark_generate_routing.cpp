/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/Target.h"
#include "mqt/bench/Generate.h"
#include "mqt/bench/Routing.h"

#include "support/TestSupport.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace mqt::bench {

using namespace mlir;
using ::mqt::test::value;

TEST(GenerateProgramTest, RoutingRespectsSiteIdsAndSeed) {
  using Target = CompilerTarget;
  using Gate = Target::OperationCapability;
  const auto target = value(Target::create(
      {
          value(Target::Site::create(7)),
          value(Target::Site::create(21)),
          value(Target::Site::create(3)),
          value(Target::Site::create(40)),
      },
      Target::Connectivity::fromCouplings({{7, 21}, {21, 3}, {3, 40}}),
      Target::NativeOperations::fromOperations({
          value(Gate::create("xx", 2, 1)),
          value(Gate::create("gpi", 1, 1)),
          value(Gate::create("gpi2", 1, 1)),
          value(Gate::create("measure", 1, 0,
                             {
                                 value(Target::SiteTuple::create({7})),
                                 value(Target::SiteTuple::create({21})),
                                 value(Target::SiteTuple::create({3})),
                             })),
      })));
  auto routing = value(generateRoutingBenchmark(target, 6, 42, 1));
  const auto replay = value(generateRoutingBenchmark(target, 6, 42, 1));
  EXPECT_EQ(routing.initialLayout, replay.initialLayout);
  EXPECT_EQ(routing.swaps, replay.swaps);
  EXPECT_EQ(generate(routing).str(), replay.program.str());
  std::ranges::sort(routing.initialLayout);
  EXPECT_EQ(routing.initialLayout, (std::vector<int64_t>{3, 7, 21}));
  const auto counts = routing.program.inspect().gateCounts;
  EXPECT_EQ(counts.at("rxx"), 3U);
  EXPECT_EQ(counts.at("r"), 9U);
  EXPECT_TRUE(succeeded(std::move(routing.program).intoQCO()));
}

TEST(GenerateProgramTest, RoutingUsesVariadicControls) {
  using Target = CompilerTarget;
  using Gate = Target::OperationCapability;
  const auto target = value(Target::create(
      3, Target::Connectivity::fromCouplings({{0, 1}, {1, 2}, {2, 0}}),
      Target::NativeOperations::fromOperations({
          value(Gate::create("u", 1, 3)),
          value(Gate::create("x", Gate::Arity::variadic(1), 0)),
      })));
  ASSERT_TRUE(target.supports(Target::GateKind::CX));
  const auto routing = value(generateRoutingBenchmark(target, 1));
  EXPECT_EQ(routing.program.inspect().gateCounts.at("cx"), 1U);
  EXPECT_TRUE(routing.swaps.empty());
  auto impossible = generateRoutingBenchmark(target, 6, 42, 1);
  EXPECT_FALSE(impossible);
  llvm::consumeError(impossible.takeError());
}

TEST(GenerateProgramTest, RoutesWideFullyConnectedTarget) {
  using Target = CompilerTarget;
  // Enumerating every ordered pair at this width would take over 1 GiB.
  constexpr size_t width = 8192;
  const auto target = value(
      Target::create(width, Target::Connectivity::allToAll(),
                     Target::NativeOperations::fromOperations({
                         value(Target::OperationCapability::create("u", 1, 3)),
                         value(Target::OperationCapability::create("cx", 2, 0)),
                     })));
  const auto routing = value(generateRoutingBenchmark(target, 2));
  EXPECT_EQ(routing.initialLayout.size(), width);
  EXPECT_EQ(routing.program.inspect().gateCounts.at("cx"), width / 2);
}

TEST(GenerateProgramTest, RoutingRejectsUnsupportedGateSignaturesAndAngles) {
  using Target = CompilerTarget;
  const auto zz = value(Target::OperationCapability::create(
      "rzz", 2, 1, {}, std::nullopt, std::nullopt, {}, std::nullopt,
      {std::pair{0., 0.1}}));
  // A controlled U with three parameters needs the explicit cu3 capability.
  const auto cu = value(Target::OperationCapability::create("cu", 2, 3));
  const auto u = value(Target::OperationCapability::create("u", 1, 3));
  const auto target = value(
      Target::create(2, Target::Connectivity::allToAll(),
                     Target::NativeOperations::fromOperations({u, zz, cu})));
  auto result = generateRoutingBenchmark(target, 1);
  EXPECT_FALSE(result);
  llvm::consumeError(result.takeError());
}

} // namespace mqt::bench
