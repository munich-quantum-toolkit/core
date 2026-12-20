/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/ModularMultiplier.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Package.hpp"
#include "mqt/bench/Generate.h"

#include "TestUtils.h"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <format>
#include <functional>
#include <numeric>
#include <string>
#include <utility>

namespace mqt::bench {

using namespace mlir;

static void expectCoherentModularMultiplier(const size_t bits,
                                            const size_t multiplier,
                                            const size_t modulus,
                                            std::string pattern = {},
                                            const char controlInput = '+') {
  if (pattern.empty()) {
    pattern = std::string(bits, '+');
  }
  const auto benchmark = llvm::cantFail(ModularMultiplier::create({
      .multiplier = std::format("{:0{}b}", multiplier, bits),
      .modulus = std::format("{:0{}b}", modulus, bits),
      .multiplicand = pattern,
      .control = controlInput,
  }));
  auto program = test::generateQCO(benchmark);
  ASSERT_TRUE(mlir::succeeded(program));

  auto packageOwner = llvm::cantFail(dd::Package::create(0));
  auto& package = *packageOwner;
  auto state = qco::simulateStatevector(
      mlir::mqt::getEntryPoint(program->module()), package);
  ASSERT_TRUE(succeeded(state));
  const auto actual = llvm::cantFail(dd::getVector(*state));
  package.decRef(*state);

  dd::CVec expected(size_t{1} << ((2U * bits) + 3U));
  const auto superposed =
      std::ranges::count(pattern, '+') + (controlInput == '+' ? 1 : 0);
  const auto amplitude =
      std::sqrt(std::ldexp(1., -static_cast<int>(superposed)));
  for (size_t control = 0; control < 2U; ++control) {
    for (size_t multiplicand = 0; multiplicand < (size_t{1} << bits);
         ++multiplicand) {
      if (controlInput != '+' && !std::cmp_equal(control, controlInput - '0')) {
        continue;
      }
      const auto input = std::format("{:0{}b}", multiplicand, bits);
      bool matches = true;
      for (size_t bit = 0; bit < bits; ++bit) {
        matches =
            matches && (pattern[bit] == '+' || pattern[bit] == input[bit]);
      }
      if (!matches) {
        continue;
      }
      const auto product =
          control == 0 ? 0 : (multiplier * multiplicand) % modulus;
      const auto index =
          (product << (bits + 1U)) | (multiplicand << 1U) | control;
      expected[index] = amplitude;
    }
  }

  ASSERT_EQ(actual.size(), expected.size());
  const auto overlap = std::inner_product(
      expected.begin(), expected.end(), actual.begin(), std::complex<double>{},
      std::plus<>(),
      [](const auto& lhs, const auto& rhs) { return std::conj(lhs) * rhs; });
  const auto phase = std::polar(1., std::arg(overlap));
  for (size_t index = 0; index < actual.size(); ++index) {
    EXPECT_NEAR(std::abs(actual[index] - phase * expected[index]), 0., 1e-12)
        << index;
  }
}

TEST(GenerateProgramTest, PreservesModularMultiplierCoherence) {
  expectCoherentModularMultiplier(/*bits=*/2, /*multiplier=*/2,
                                  /*modulus=*/3);
  expectCoherentModularMultiplier(/*bits=*/3, /*multiplier=*/3,
                                  /*modulus=*/5);
  expectCoherentModularMultiplier(/*bits=*/4, /*multiplier=*/6,
                                  /*modulus=*/12);
  expectCoherentModularMultiplier(/*bits=*/5, /*multiplier=*/7,
                                  /*modulus=*/29);
  expectCoherentModularMultiplier(3, 3, 5, "1+0", '+');
  expectCoherentModularMultiplier(3, 2, 4, "0++", '1');
  expectCoherentModularMultiplier(3, 3, 5, "1+1", '0');
}

TEST(GenerateProgramTest, SamplesModularMultiplierBasisInputs) {
  struct BasisCase {
    size_t bits;
    size_t multiplier;
    size_t modulus;
    size_t input;
    size_t control;
  };
  for (const auto& [bits, multiplier, modulus, input, control] : {
           BasisCase{
               .bits = 2,
               .multiplier = 1,
               .modulus = 2,
               .input = 3,
               .control = 0,
           },
           {.bits = 2, .multiplier = 1, .modulus = 2, .input = 3, .control = 1},
           {.bits = 2, .multiplier = 2, .modulus = 3, .input = 2, .control = 1},
           {.bits = 3, .multiplier = 1, .modulus = 7, .input = 0, .control = 1},
           {.bits = 3, .multiplier = 3, .modulus = 5, .input = 7, .control = 1},
           {.bits = 3, .multiplier = 2, .modulus = 4, .input = 3, .control = 1},
       }) {
    const auto benchmark = llvm::cantFail(ModularMultiplier::create({
        .multiplier = std::format("{:0{}b}", multiplier, bits),
        .modulus = std::format("{:0{}b}", modulus, bits),
        .multiplicand = std::format("{:0{}b}", input, bits),
        .control = control == 0 ? '0' : '1',
    }));
    const auto expected =
        std::format("{}{:0{}b}{:0{}b}", control, input, bits,
                    control * multiplier * input % modulus, bits + 1);
    SCOPED_TRACE(expected);
    ASSERT_EQ(benchmark.expectedResult(), expected);
    auto program = test::generateQCO(benchmark);
    ASSERT_TRUE(mlir::succeeded(program));
    auto counts =
        qco::sample(mlir::mqt::getEntryPoint(program->module()), 1, 17);
    ASSERT_TRUE(succeeded(counts));
    EXPECT_EQ(*counts, (Counts{{expected, 1}}));
  }
}

TEST(GenerateProgramTest, BoundsLargestModularMultiplierPayload) {
  constexpr size_t bits = ModularMultiplierOptions::MAX_BITS;
  const auto multiplier = std::string(bits - 1U, '0') + "1";
  const auto modulus = "1" + std::string(bits - 1U, '0');
  auto program = generate(llvm::cantFail(ModularMultiplier::create({
      .multiplier = multiplier,
      .modulus = modulus,
      .multiplicand = std::string(bits, '+'),
      .control = '+',
  })));
  ASSERT_TRUE(mlir::succeeded(program));
  EXPECT_LT(program->str().size(), 16'384U);
}

TEST(GenerateProgramTest, SamplesModularMultiplierAgainstReference) {
  test::expectSamplingMatchesReference(
      llvm::cantFail(ModularMultiplier::create({
          .multiplier = "011",
          .modulus = "101",
          .multiplicand = "+++",
          .control = '+',
      })));
  test::expectSamplingMatchesReference(
      llvm::cantFail(ModularMultiplier::create({
          .multiplier = "010",
          .modulus = "100",
          .multiplicand = "+++",
          .control = '+',
      })));
}

} // namespace mqt::bench
