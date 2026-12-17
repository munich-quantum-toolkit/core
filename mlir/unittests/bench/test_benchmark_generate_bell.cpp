/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/Bell.hpp"

#include "PortableExecution.h"
#include "TestUtils.h"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

namespace mqt::bench {

TEST(GenerateProgramTest,
     SamplesIndependentBellPairsThroughJeffAndAdaptiveQIR) {
  test::expectPortableExecution(llvm::cantFail(Bell::create({.pairs = 2})),
                                2048);
}

TEST(GenerateProgramTest, KeepsBellStructured) {
  test::expectStructuredCircuit(llvm::cantFail(Bell::create({.pairs = 256})));
}

} // namespace mqt::bench
