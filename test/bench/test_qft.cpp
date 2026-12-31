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
#include "bench/JSON.hpp"
#include "bench/QFT.hpp"

#include "JSONTestUtils.hpp"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

#include <bitset>
#include <cmath>
#include <complex>
#include <numbers>
#include <string>
#include <system_error>

namespace mqt::bench {

TEST(QFT, ValidatesTheConfiguredInstance) {
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  constexpr auto invalidMethod = static_cast<QFTMethod>(2);
  test::expectError(QFT::create({.frequency = "1"}),
                    std::errc::invalid_argument);
  test::expectError(QFT::create({.frequency = "10x"}),
                    std::errc::invalid_argument);
  test::expectError(
      QFT::create({.frequency = std::string(QFTOptions::MAX_QUBITS + 1, '0')}),
      std::errc::invalid_argument);
  test::expectError(QFT::create({.frequency = "01", .method = invalidMethod}),
                    std::errc::invalid_argument);
}

TEST(QFT, MatchesDirectFourierSum) {
  // A four-sample tone at bin three, followed by four zeros.
  const auto benchmark = llvm::cantFail(QFT::create({.frequency = "011"}));
  EXPECT_EQ(benchmark.output(), (Output{"result", 3}));
  for (int y = 0; y < 8; ++y) {
    std::complex<double> sum{};
    for (int x = 0; x < 4; ++x) {
      sum += std::polar(1., std::numbers::pi * (y - 3) * x / 4.);
    }
    EXPECT_NEAR(benchmark.probability(std::bitset<3>(y).to_string()),
                std::norm(sum) / 32., 1e-15);
  }
}

TEST(QFT, ResolvesWrappedAndDistantBinsAtLargeWidths) {
  const auto benchmark =
      llvm::cantFail(QFT::create({.frequency = std::string(4096, '0')}));
  const auto neighbor = 2. / (std::numbers::pi * std::numbers::pi);
  EXPECT_DOUBLE_EQ(benchmark.probability(std::string(4096, '1')), neighbor);
  // At distance 2^64 + 1 the probability is still representable.
  auto distant = std::string(4096, '0');
  distant[distant.size() - 65] = '1';
  distant.back() = '1';
  EXPECT_DOUBLE_EQ(benchmark.probability(distant), std::ldexp(neighbor, -128));
  EXPECT_EQ(benchmark.probability("1" + std::string(4094, '0') + "1"), 0.);
}

TEST(QFT, RoundTripsJSON) {
  const auto defaults = test::fromInstanceSpecification<QFT>(
      R"({"schema_version":1,"benchmark":"qft","parameters":{"frequency":"01"}})");
  EXPECT_EQ(defaults.options().method, QFTMethod::Standard);
  EXPECT_EQ(
      toInstanceSpecificationJSON(defaults),
      R"({"benchmark":"qft","parameters":{"frequency":"01","method":"standard"},"schema_version":1})");
  const auto evaluation =
      llvm::cantFail(defaults.evaluate({{"00", 25}, {"01", 50}, {"10", 25}}));
  EXPECT_NEAR(evaluation.totalVariationDistance, 0., 1e-15);
  EXPECT_NEAR(evaluation.squaredHellingerFidelity, 1., 1e-15);
  EXPECT_FALSE(evaluation.successProbability);
  const auto benchmark = llvm::cantFail(
      QFT::create({.frequency = "011", .method = QFTMethod::Semiclassical}));
  const auto manifest = toManifestJSON(benchmark);
  EXPECT_EQ(toManifestJSON(test::fromManifest<QFT>(manifest)), manifest);
}

} // namespace mqt::bench
