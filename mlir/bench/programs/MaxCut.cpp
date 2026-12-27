/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/bench/MaxCut.h"

#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Support/RandomSeed.h"
#include "mqt/bench/CXBenchmarkData.h"

#include "Programs.h"

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>

namespace mqt::bench {

using namespace mlir;

llvm::Expected<MaxCut> MaxCut::create(ArrayRef<CompilerTarget::Coupling> edges,
                                      uint64_t seed) {
  auto data = detail::CXBenchmarkData::create(edges, seed);
  if (!data) {
    return data.takeError();
  }
  // Keep the normalized trace of the cost layer above 1/sqrt(2) at any width.
  data->angle *= 1. / std::sqrt(static_cast<double>(edges.size()));
  return MaxCut(std::move(*data));
}

void maxCut(qc::QCProgramBuilder& builder, const MaxCut& benchmark,
            ArrayRef<Value> wires, bool reference) {
  for (auto wire : wires) {
    builder.h(wire);
  }
  auto order = llvm::to_vector(benchmark.target().couplings());
  llvm::shuffle(order.begin(), order.end(), makeMt19937(benchmark.seed()));
  auto costAngle = builder.floatConstant(-benchmark.angle());
  for (const auto& [a, c] : order) {
    auto x = wires[static_cast<size_t>(a)];
    auto y = wires[static_cast<size_t>(c)];
    if (reference) {
      builder.cx(x, y).rz(costAngle, y).cx(x, y);
    } else {
      builder.rzz(costAngle, x, y);
    }
  }
  auto mixerAngle = builder.floatConstant(std::numbers::pi / 4);
  for (auto wire : wires) {
    builder.rx(mixerAngle, wire);
  }
}

} // namespace mqt::bench
