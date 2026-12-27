/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/bench/CXBenchmarkData.h"

#include "mqt/Compiler/Target.h"
#include "mqt/Support/RandomSeed.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <utility>

namespace mqt::bench::detail {

using namespace mlir;

llvm::Expected<CXBenchmarkData>
CXBenchmarkData::create(llvm::ArrayRef<CompilerTarget::Coupling> edges,
                        uint64_t seed) {
  if (edges.empty()) {
    return llvm::createStringError("A tree needs at least one edge");
  }
  // With n-1 edges, the target's connectivity check also excludes cycles.
  using Op = CompilerTarget::OperationCapability;
  auto target = CompilerTarget::create(
      edges.size() + 1, CompilerTarget::Connectivity::fromCouplings(edges),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Op::create("u", 1, 3)),
          llvm::cantFail(Op::create("h", 1, 0)),
          llvm::cantFail(Op::create("rx", 1, 1)),
          llvm::cantFail(Op::create("rz", 1, 1)),
          llvm::cantFail(Op::create("cx", 2, 0)),
          llvm::cantFail(Op::create("gphase", 0, 1)),
      }));
  if (!target) {
    return target.takeError();
  }
  auto rng = makeMt19937(seed);
  auto layout = target->siteIds().vec();
  llvm::shuffle(layout.begin(), layout.end(), rng);
  const double angle = 0.5 + static_cast<double>(rng()) * 0x1p-33;
  return CXBenchmarkData{*target, seed, std::move(layout), angle};
}

} // namespace mqt::bench::detail
