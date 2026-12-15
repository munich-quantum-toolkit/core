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
#include "dd/ComplexTable.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Export.hpp"
#include "dd/FilteredBucket.hpp"
#include "dd/MemoryManager.hpp"

#include "support/TestSupport.hpp"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <clocale>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <system_error>
#include <tuple>
#include <unordered_set>
#include <vector>

using mqt::test::errorCode;
using mqt::test::value;

using namespace dd;

namespace {

class CNTest : public testing::Test {
protected:
  const fp savedTolerance = ComplexNumbers::tolerance();
  void TearDown() override {
    value(ComplexNumbers::setTolerance(savedTolerance));
  }

  MemoryManager mm{MemoryManager::create<ComplexEntry>()};
  ComplexTable ut{mm};
  ComplexNumbers cn{ut};

  /// Find the table entry that stores the magnitudes of @p c.
  [[nodiscard]] ComplexEntry* entryOf(const Complex& c) const {
    const auto re = std::abs(c.real());
    const auto im = std::abs(c.imag());
    for (const auto& head : ut.getTable()) {
      for (auto* entry = head.head(); entry != nullptr; entry = entry->next()) {
        if (entry->re == re && entry->im == im) {
          return entry;
        }
      }
    }
    return nullptr;
  }
};

} // namespace

TEST_F(CNTest, RejectsInvalidTolerance) {
  for (const fp tolerance : {
           0.,
           -1.,
           std::numeric_limits<fp>::denorm_min(),
           std::numeric_limits<fp>::infinity(),
           std::numeric_limits<fp>::quiet_NaN(),
       }) {
    EXPECT_EQ(
        errorCode([&] { return ComplexNumbers::setTolerance(tolerance); }),
        std::errc::invalid_argument);
    EXPECT_EQ(ComplexNumbers::tolerance(), savedTolerance);
  }
}

TEST_F(CNTest, ComplexNumberCreation) {
  EXPECT_TRUE(cn.lookup(Complex::zero()).exactlyZero());
  EXPECT_TRUE(cn.lookup(Complex::one()).exactlyOne());
  EXPECT_TRUE(cn.lookup(1e-16, 0.).exactlyZero());
  EXPECT_EQ(cn.lookup(1e-16, 1.).real(), 0.);
  EXPECT_EQ(cn.lookup(1e-16, 1.).imag(), 1.);
  EXPECT_EQ(cn.lookup(1e-16, -1.).real(), 0.);
  EXPECT_EQ(cn.lookup(1e-16, -1.).imag(), -1.);
  EXPECT_EQ(cn.lookup(-1., -1.).real(), -1.);
  EXPECT_EQ(cn.lookup(-1., -1.).imag(), -1.);
  auto c = cn.lookup(0., -1.);
  llvm::outs() << c << "\n";
  EXPECT_EQ(cn.lookup(c).real(), 0.);
  EXPECT_EQ(cn.lookup(c).imag(), -1.);
  c = cn.lookup(0., 1.);
  EXPECT_EQ(cn.lookup(c).real(), 0.);
  EXPECT_EQ(cn.lookup(c).imag(), 1.);
  c = cn.lookup(0., -0.5);
  llvm::outs() << c << "\n";
  EXPECT_EQ(cn.lookup(c).real(), 0.);
  EXPECT_EQ(cn.lookup(c).imag(), -0.5);
  c = cn.lookup(-1., -1.);
  EXPECT_EQ(cn.lookup(c).real(), -1.);
  EXPECT_EQ(cn.lookup(c).imag(), -1.);
  llvm::outs() << c << "\n";

  auto const e = cn.lookup(1., -1.);
  llvm::outs() << e << "\n";
  llvm::outs() << ComplexValue{1., 1.} << "\n";
  llvm::outs() << ComplexValue{1., -1.} << "\n";
  llvm::outs() << ComplexValue{1., -0.5} << "\n";
}

TEST_F(CNTest, NearZeroLookup) {
  auto const d = cn.lookup(ComplexNumbers::tolerance() / 10.,
                           ComplexNumbers::tolerance() / 10.);
  EXPECT_TRUE(d.exactlyZero());
}

TEST_F(CNTest, NearestEntriesAcrossCellBoundaries) {
  constexpr fp border = 0.25;
  const auto tolerance = ComplexNumbers::tolerance();
  for (const fp other : {0., 0.375}) {
    SCOPED_TRACE(other);
    for (const bool imaginary : {false, true}) {
      const auto at = [&](const fp value) {
        return imaginary ? cn.lookup(other, value) : cn.lookup(value, other);
      };
      const auto lower = at(border - (0.75 * tolerance));
      const auto upper = at(border + (0.75 * tolerance));
      ASSERT_NE(lower, upper);
      EXPECT_EQ(at(border), lower);
      EXPECT_EQ(at(border + (tolerance / 4)), upper);
      EXPECT_EQ(at(border - (tolerance / 4)), lower);
      EXPECT_EQ(at(-border),
                imaginary ? ComplexNumbers::conj(lower)
                          : ComplexNumbers::conj(ComplexNumbers::neg(lower)));

      // Rounded endpoints must not skip a cell containing an existing match.
      const auto half = at(0.5);
      EXPECT_EQ(at(std::nextafter(0.5, 0.)), half);
      EXPECT_EQ(at(std::nextafter(0.5, 1.)), half);
    }
  }
  EXPECT_EQ(cn.lookup(-0.), Complex::zero());
  EXPECT_EQ(cn.lookup(1. + (tolerance / 2)), Complex::one());
  const auto sqrt2over2 = cn.lookup(SQRT2_2 - (tolerance / 2));
  EXPECT_TRUE(sqrt2over2.isStatic());
  EXPECT_EQ(sqrt2over2.real(), SQRT2_2);
}

TEST_F(CNTest, NearestPairInMaximumNorm) {
  const auto tolerance = ComplexNumbers::tolerance();
  const auto first = cn.lookup(0.3, 0.4);
  const auto second = cn.lookup(0.3 + (1.5 * tolerance), 0.4);
  ASSERT_NE(first, second);
  // Within tolerance of both; nearer to the second in the maximum norm.
  EXPECT_EQ(cn.lookup(0.3 + (0.8 * tolerance), 0.4 + (0.7 * tolerance)),
            second);
  EXPECT_EQ(cn.lookup(0.3 + (0.7 * tolerance), 0.4 - (0.6 * tolerance)), first);
  // Equidistant pairs resolve to the lexicographically smaller one.
  EXPECT_EQ(cn.lookup(0.3 + (0.75 * tolerance), 0.4), first);
  // One part within tolerance does not suffice.
  EXPECT_NE(cn.lookup(0.3, 0.4 + (1.5 * tolerance)), first);
  // A part snapped to a static value only matches exactly.
  const auto snapped = cn.lookup(0.3, 1.);
  EXPECT_EQ(snapped.imag(), 1.);
  EXPECT_EQ(cn.lookup(0.3, 1. + (tolerance / 2)), snapped);
  const auto offset = cn.lookup(0.3, 1. + (1.5 * tolerance));
  EXPECT_NE(offset, snapped);
  EXPECT_EQ(cn.lookup(0.3, 1. + (0.9 * tolerance)), snapped);
}

TEST_F(CNTest, CanonicalQuadrantTags) {
  for (const fp re : {0.3, 1., SQRT2_2, 0.}) {
    for (const fp im : {0.4, 1., SQRT2_2, 0.}) {
      SCOPED_TRACE(::testing::Message() << re << ", " << im);
      for (const fp sr : {1., -1.}) {
        for (const fp si : {1., -1.}) {
          const auto c = cn.lookup(sr * re, si * im);
          // Zero parts are positive zeros in every quadrant.
          EXPECT_EQ(c.real(), re == 0. ? 0. : sr * re);
          EXPECT_EQ(c.imag(), im == 0. ? 0. : si * im);
          EXPECT_FALSE(std::signbit(c.real()) && re == 0.);
          EXPECT_FALSE(std::signbit(c.imag()) && im == 0.);
          // Equal values share a handle, also through negation and
          // conjugation.
          EXPECT_EQ(cn.lookup(c.real(), c.imag()), c);
          EXPECT_EQ(ComplexNumbers::neg(c), cn.lookup(-sr * re, -si * im));
          EXPECT_EQ(ComplexNumbers::conj(c), cn.lookup(sr * re, -si * im));
          EXPECT_EQ(ComplexNumbers::neg(ComplexNumbers::neg(c)), c);
          EXPECT_EQ(ComplexNumbers::conj(ComplexNumbers::conj(c)), c);
          EXPECT_EQ(std::hash<Complex>{}(c),
                    std::hash<Complex>{}(cn.lookup(c.real(), c.imag())));
        }
      }
      std::unordered_set<size_t> hashes;
      for (const auto& c : {
               cn.lookup(re, im),
               cn.lookup(-re, im),
               cn.lookup(re, -im),
               cn.lookup(-re, -im),
           }) {
        hashes.insert(std::hash<Complex>{}(c));
      }
      // Distinct values in different quadrants have distinct hashes.
      auto distinct = 4U;
      if (re == 0. || im == 0.) {
        distinct = re == im ? 1U : 2U;
      }
      EXPECT_EQ(hashes.size(), distinct);
    }
  }
  EXPECT_EQ(cn.lookup(0., -0.), Complex::zero());
  EXPECT_EQ(cn.lookup(-0., 0.5), cn.lookup(0., 0.5));
  EXPECT_EQ(cn.lookup(-0.5, -0.), cn.lookup(-0.5, 0.));
}

TEST_F(CNTest, ReusesLargeFiniteValues) {
  for (const fp value : {2., 1e15, std::numeric_limits<fp>::max()}) {
    const auto entry = cn.lookup(value);
    EXPECT_EQ(entry.real(), value);
    EXPECT_EQ(cn.lookup(value), entry);
    EXPECT_EQ(cn.lookup(-value), ComplexNumbers::neg(entry));
    EXPECT_EQ(cn.lookup(value, value), cn.lookup(value, value));
  }
}

TEST_F(CNTest, GrowthPreservesEntriesAndCollectionFlags) {
  const auto initialBuckets = ut.getTable().size();
  std::vector<Complex> retained;
  const auto growthSize =
      FilteredBucket<ComplexEntry>::MAX_LOAD * initialBuckets;
  for (size_t i = 0; i <= growthSize; ++i) {
    const auto value = 2. + (static_cast<fp>(i) / 1024.);
    const auto entry = cn.lookup(value, value / 2.);
    if (i % 1024 == 0) {
      entry.mark();
      retained.push_back(entry);
    }
  }
  ASSERT_GT(ut.getTable().size(), initialBuckets);
  const auto before = ut.getStats().numEntries;
  for (const auto& entry : retained) {
    EXPECT_TRUE(ComplexEntry::isMarked(entryOf(entry)));
    EXPECT_EQ(cn.lookup(entry.real(), entry.imag()), entry);
  }
  EXPECT_EQ(ut.garbageCollect(true), before - retained.size());
  EXPECT_EQ(ut.getStats().numEntries, retained.size());
  for (const auto& entry : retained) {
    EXPECT_FALSE(ComplexEntry::isMarked(entryOf(entry)));
    EXPECT_EQ(cn.lookup(entry.real(), entry.imag()), entry);
  }
  EXPECT_EQ(ut.garbageCollect(true), retained.size());
  EXPECT_EQ(ut.getStats().numEntries, 0U);
  ut.clear();
  mm.reset();
  EXPECT_EQ(ut.getStats().numEntries, 0U);
  EXPECT_EQ(cn.lookup(0.25).real(), 0.25);
}

TEST_F(CNTest, CollectsSingleEntry) {
  ut.clear();
  mm.reset();
  EXPECT_EQ(ut.getStats().numEntries, 0U);
  EXPECT_EQ(cn.lookup(4.).real(), 4.);
  EXPECT_EQ(ut.garbageCollect(true), 1U);
  EXPECT_EQ(ut.getStats().numEntries, 0U);
}

TEST_F(CNTest, ToleranceChangesPreserveNearestLookup) {
  const auto first = cn.lookup(0.25, 0.125);
  const auto second =
      cn.lookup(0.25 + (4 * ComplexNumbers::tolerance()), 0.125);
  ASSERT_NE(first, second);
  first.mark();
  value(ComplexNumbers::setTolerance(ComplexNumbers::tolerance() * 16));
  EXPECT_EQ(cn.lookup(second.real(), second.imag()), second);
  EXPECT_EQ(cn.lookup(first.real(), first.imag()), first);
  EXPECT_TRUE(ComplexEntry::isMarked(entryOf(first)));

  // Compare against every retained entry, independently of index layout.
  for (const fp tolerance : {
           1e-12,
           savedTolerance,
           1e-6,
           1e-3,
       }) {
    value(ComplexNumbers::setTolerance(tolerance));
    for (const fp imag : {0., 0.125}) {
      for (const fp value : {
               0.25,
               std::nextafter(0.25, 0.),
               std::nextafter(0.25, 1.),
               0.5,
               0.75,
               1.,
               2.,
           }) {
        SCOPED_TRACE(::testing::Message() << tolerance << " " << value);
        const auto actual = cn.lookup(value, imag);
        const auto staticPart = [&](const fp part) {
          for (const fp candidate : {0., 1., SQRT2_2}) {
            if (std::abs(part - candidate) <= tolerance) {
              return candidate;
            }
          }
          return part;
        };
        const auto re = staticPart(value);
        const auto im = staticPart(imag);
        if (re != value) {
          // Snapped parts only match exactly.
          EXPECT_EQ(actual.real(), re);
          EXPECT_EQ(actual.imag(), im);
          continue;
        }
        const ComplexEntry* expected = nullptr;
        auto distance = tolerance;
        for (const auto& head : ut.getTable()) {
          for (const auto* entry = head.head(); entry != nullptr;
               entry = entry->next()) {
            if (entry->im != im) {
              continue;
            }
            const auto difference = std::abs(entry->re - re);
            if (difference <= distance &&
                (expected == nullptr || difference < distance ||
                 entry->re < expected->re)) {
              expected = entry;
              distance = difference;
            }
          }
        }
        EXPECT_EQ(actual.real(), expected == nullptr ? re : expected->re);
        EXPECT_EQ(actual.imag(), im);
      }
    }
  }
  value(ComplexNumbers::setTolerance(savedTolerance));
  const auto before = ut.getStats().numEntries;
  EXPECT_EQ(ut.garbageCollect(true), before - 1U);
  EXPECT_EQ(cn.lookup(first.real(), first.imag()), first);
}

TEST(DDComplexTest, LowestFractions) {
  EXPECT_THAT(ComplexValue::getLowestFraction(0.0), ::testing::Pair(0, 1));
  EXPECT_THAT(ComplexValue::getLowestFraction(0.2), ::testing::Pair(1, 5));
  EXPECT_THAT(ComplexValue::getLowestFraction(0.25), ::testing::Pair(1, 4));
  EXPECT_THAT(ComplexValue::getLowestFraction(0.5), ::testing::Pair(1, 2));
  EXPECT_THAT(ComplexValue::getLowestFraction(0.75), ::testing::Pair(3, 4));
  EXPECT_THAT(ComplexValue::getLowestFraction(1.5), ::testing::Pair(3, 2));
  EXPECT_THAT(ComplexValue::getLowestFraction(2.0), ::testing::Pair(2, 1));
  EXPECT_THAT(ComplexValue::getLowestFraction(2047.0 / 2048.0, 1024U),
              ::testing::Pair(1, 1));
}

TEST_F(CNTest, NumberPrintingToString) {
  auto const imag = cn.lookup(0., 1.);
  auto const imagStr = imag.toString(false);
  EXPECT_STREQ(imagStr.c_str(), "1i");
  auto const imagStrFormatted = imag.toString(true);
  EXPECT_STREQ(imagStrFormatted.c_str(), "+i");

  auto const superposition = cn.lookup(SQRT2_2, SQRT2_2);
  auto const superpositionStr = superposition.toString(false, 3);
  EXPECT_STREQ(superpositionStr.c_str(), "0.707+0.707i");
  auto const superpositionStrFormatted = superposition.toString(true, 3);
  EXPECT_STREQ(superpositionStrFormatted.c_str(), "1/√2(1+i)");
  auto const negSuperposition = cn.lookup(SQRT2_2, -SQRT2_2);
  auto const negSuperpositionStrFormatted = negSuperposition.toString(true, 3);
  EXPECT_STREQ(negSuperpositionStrFormatted.c_str(), "1/√2(1-i)");
}

TEST(DDComplexTest, NumberPrintingFormatted) {
  EXPECT_EQ(ComplexValue::toString(0.123456789, 0., true, 3), "0.123");
  EXPECT_EQ(ComplexValue::toString(0.123456789, 0., false, 0), "0.1");
  using Case = std::tuple<fp, const char*, const char*>;
  constexpr std::array cases{
      Case{0.0, "0", "+0i"},
      Case{-0.0, "-0", "-0i"},
      Case{0.25, "1/4", "+i/4"},
      Case{0.5, "1/2", "+i/2"},
      Case{0.75, "3/4", "+3i/4"},
      Case{1., "1", "+i"},
      Case{1.5, "3/2", "+3i/2"},
      Case{2., "2", "+2i"},
      Case{0.25 * SQRT2_2, "1/(4√2)", "+i/(4√2)"},
      Case{0.5 * SQRT2_2, "1/(2√2)", "+i/(2√2)"},
      Case{0.75 * SQRT2_2, "3/(4√2)", "+3i/(4√2)"},
      Case{SQRT2_2, "1/√2", "+i/√2"},
      Case{1.5 * SQRT2_2, "3/(2√2)", "+3i/(2√2)"},
      Case{2 * SQRT2_2, "2/√2", "+2i/√2"},
      Case{0.25 * PI, "π/4", "+πi/4"},
      Case{0.5 * PI, "π/2", "+πi/2"},
      Case{0.75 * PI, "3π/4", "+3πi/4"},
      Case{PI, "π", "+πi"},
      Case{1.5 * PI, "3π/2", "+3πi/2"},
      Case{2 * PI, "2π", "+2πi"},
      Case{0.1234, "0.1234", "+0.1234i"},
  };

  for (const auto& [value, real, imaginary] : cases) {
    SCOPED_TRACE(value);
    std::string buffer;
    llvm::raw_string_ostream ss(buffer);
    ComplexValue::printFormatted(ss, value, false);
    EXPECT_STREQ(ss.str().c_str(), real);
    buffer.clear();
    ComplexValue::printFormatted(ss, value, true);
    EXPECT_STREQ(ss.str().c_str(), imaginary);
  }
}

TEST_F(CNTest, DoubleHitInFindOrInsert) {
  // insert a number somewhere in a bucket
  constexpr fp num1 = 0.5;
  EXPECT_EQ(cn.lookup(num1).real(), num1);

  // insert a second number that is farther away than the tolerance, but closer
  // than twice the tolerance
  const fp num2 = num1 + (2.1 * ComplexNumbers::tolerance());
  EXPECT_EQ(cn.lookup(num2).real(), num2);

  // insert a third number that is close to both previously inserted numbers,
  // but closer to the second
  const fp num3 = num1 + (2.2 * ComplexNumbers::tolerance());
  EXPECT_EQ(cn.lookup(num3).real(), num2);
}

TEST_F(CNTest, DoubleHitAcrossCells) {
  // insert a number at a lower cell border
  constexpr fp num1 = 0.25;
  EXPECT_EQ(cn.lookup(0.5, num1).imag(), num1);

  // insert a second number that is farther away than the tolerance towards the
  // lower cell, but closer than twice the tolerance
  const fp num2 = num1 - (1.5 * ComplexNumbers::tolerance());
  EXPECT_EQ(cn.lookup(0.5, num2).imag(), num2);

  // insert a third number that is close to both previously inserted numbers,
  // but closer to the second
  const fp num3 = num1 - (0.9 * ComplexNumbers::tolerance());
  EXPECT_EQ(cn.lookup(0.5, num3).imag(), num2);

  // insert a third number that is close to both previously inserted numbers,
  // but closer to the first
  const fp num4 = num1 - (0.6 * ComplexNumbers::tolerance());
  EXPECT_EQ(cn.lookup(0.5, num4).imag(), num1);
}

TEST_F(CNTest, exactlyZeroComparison) {
  const auto notZero = cn.lookup(0, 2 * ComplexNumbers::tolerance());
  const auto zero = cn.lookup(0, 0);
  EXPECT_TRUE(!notZero.exactlyZero());
  EXPECT_TRUE(zero.exactlyZero());
}

TEST_F(CNTest, exactlyOneComparison) {
  const auto notOne = cn.lookup(1 + (2 * ComplexNumbers::tolerance()), 0);
  const auto one = cn.lookup(1, 0);
  EXPECT_TRUE(!notOne.exactlyOne());
  EXPECT_TRUE(one.exactlyOne());
}

TEST_F(CNTest, ExportConditionalFormat) {
  using Case = std::tuple<fp, fp, const char*>;
  constexpr std::array cases{
      Case{1., 0., "1"},
      Case{0., 1., "i"},
      Case{-1., 0., "-1"},
      Case{0., -1., "-i"},
      Case{-SQRT2_2, -SQRT2_2, "ℯ(-iπ 3/4)"},
      Case{-1., -1., "2/√2 ℯ(-iπ 3/4)"},
      Case{-SQRT2_2, 0., "-1/√2"},
  };
  for (const auto& [real, imaginary, expected] : cases) {
    SCOPED_TRACE(::testing::Message() << real << ", " << imaginary);
    EXPECT_STREQ(conditionalFormat(cn.lookup(real, imaginary)).c_str(),
                 expected);
  }
  EXPECT_STREQ(conditionalFormat(cn.lookup(-SQRT2_2, -SQRT2_2), false).c_str(),
               "-1/√2(1+i)");
}

TEST(DDComplexTest, HashesSignedQuantizedWeights) {
  const std::hash<ComplexValue> hash;
  for (const bool imaginary : {false, true}) {
    std::unordered_set<size_t> hashes;
    for (const fp value : {-0.125, -0.25, -0.5, -0.75}) {
      const ComplexValue weight =
          imaginary ? ComplexValue{0., value} : ComplexValue{value, 0.};
      hashes.insert(hash(weight));
      auto nearby = weight;
      (imaginary ? nearby.i : nearby.r) += ComplexNumbers::tolerance() / 4.;
      EXPECT_EQ(hash(weight), hash(nearby));
    }
    EXPECT_GT(hashes.size(), 1U);
  }
  const auto quarter = ComplexNumbers::tolerance() / 4.;
  for (const fp zero : {0., -0., quarter, -quarter}) {
    EXPECT_EQ(hash({zero, zero}), hash({0., 0.}));
    EXPECT_EQ(hash({zero, 0.}), hash({0., 0.}));
    EXPECT_EQ(hash({0., zero}), hash({0., 0.}));
    EXPECT_EQ(hash({zero, 0.5}), hash({0., 0.5}));
    EXPECT_EQ(hash({0.5, zero}), hash({0.5, 0.}));
  }
}

TEST_F(CNTest, CollectionLeavesSharedConstantsUnmarked) {
  for (const fp re : {0., SQRT2_2, 1.}) {
    for (const fp im : {0., -SQRT2_2, -1.}) {
      const auto shared = cn.lookup(re, im);
      EXPECT_TRUE(shared.isStatic());
      shared.mark();
    }
  }
  for (const auto& entry : constants::staticEntries) {
    EXPECT_FALSE(ComplexEntry::isMarked(&entry));
  }
  EXPECT_EQ(ut.getStats().numEntries, 0U);
}

TEST(DDComplexTest, PreservesFlagsWhenRelinkingNumbers) {
  ComplexEntry entry{};
  ComplexEntry neighbor{};
  ComplexEntry::mark(&entry);
  entry.setNext(&neighbor);
  EXPECT_EQ(entry.next(), &neighbor);
  EXPECT_TRUE(ComplexEntry::isMarked(&entry));
  entry.setNext(nullptr);
  EXPECT_EQ(entry.next(), nullptr);
  EXPECT_TRUE(ComplexEntry::isMarked(&entry));
  ComplexEntry::unmark(&entry);
  EXPECT_FALSE(ComplexEntry::isMarked(&entry));
}

TEST_F(CNTest, ClearsFlagsWhenReusingNumbers) {
  auto* entry = mm.get<ComplexEntry>();
  ComplexEntry::mark(entry);
  mm.returnEntry(*entry);
  const auto reused = cn.lookup(0.123, 0.5);
  ASSERT_EQ(entryOf(reused), entry);
  EXPECT_FALSE(ComplexEntry::isMarked(entry));

  ut.clear();
  mm.reset();
  EXPECT_FALSE(ComplexEntry::isMarked(entryOf(cn.lookup(0.321))));
}

TEST(DDComplexTest, ScalarComplexDivisorsPreserveRange) {
  for (const fp scale : {1e-200, 1e200}) {
    for (const ComplexValue divisor : {ComplexValue{scale, 0.}, {0., scale}}) {
      const auto quotient = (divisor * 2.) / divisor;
      EXPECT_EQ(quotient.r, 2.);
      EXPECT_EQ(quotient.i, 0.);
    }
  }
  const ComplexValue mixed{1e300, 1e-300};
  EXPECT_EQ(mixed / ComplexValue{1.}, mixed);
}

TEST(DDComplexTest, PrintedNumbersIgnoreNumericLocale) {
  const auto originalLocale = std::string(std::setlocale(LC_NUMERIC, nullptr));
  const llvm::scope_exit restoreLocale(
      [&] { std::setlocale(LC_NUMERIC, originalLocale.c_str()); });
  if (std::setlocale(LC_NUMERIC, "de_DE.UTF-8") == nullptr &&
      std::setlocale(LC_NUMERIC, "de_DE.utf8") == nullptr) {
    GTEST_SKIP() << "A comma-decimal numeric locale is unavailable";
  }
  EXPECT_EQ(ComplexValue::toString(0.125, -0.375, false), "0.125-0.375i");
}
