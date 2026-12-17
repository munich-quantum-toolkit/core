/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "bench/SuperdenseCoding.hpp"

#include "PortableExecution.h"
#include "TestUtils.h"

#include "gtest/gtest.h"

#include "llvm/Support/Error.h"

namespace mqt::bench {

TEST(GenerateProgramTest, RecoversTwoBitAndMultipartiteSuperdenseMessages) {
  for (const auto* message : {"01", "1010", "0111"}) {
    SCOPED_TRACE(message);
    test::expectPortableExecution(
        llvm::cantFail(SuperdenseCoding::create({.message = message})), 1);
  }
}

TEST(GenerateProgramTest, KeepsSuperdenseCodingStructured) {
  test::expectStructuredCircuit(llvm::cantFail(
      SuperdenseCoding::create({.message = test::alternatingBits()})));
}

} // namespace mqt::bench
