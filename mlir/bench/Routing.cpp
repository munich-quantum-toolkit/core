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
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"
#include "mqt/Support/RandomSeed.h"
#include "mqt/bench/Generate.h"

#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <optional>
#include <utility>
#include <vector>

namespace mqt::bench {
namespace {

using namespace mlir;

struct Gate {
  qc::StandardGate gate;
  bool controlled;
  SmallVector<double> angles;
};

struct Placement {
  size_t gate;
  size_t first;
  size_t last; // Equals first for a one-qubit gate.
};

} // namespace

[[nodiscard]] static std::optional<Gate>
nativeGate(const mlir::CompilerTarget::OperationCapability& op, size_t width) {
  using namespace mlir;
  if (!op.arity().accepts(width)) {
    return std::nullopt;
  }
  auto name = op.canonicalName();
  const bool namedControl = width == 2 && name.consume_front("c");
  const auto* descriptor = qc::lookupStandardGateByOperationSymbol(
      namedControl && name == "u3" ? "u" : name);
  if (descriptor == nullptr || descriptor->operationName.empty() ||
      descriptor->gate == qc::StandardGate::Id ||
      descriptor->parameterCount != op.numParameters()) {
    return std::nullopt;
  }
  // A variadic one-qubit operation also permits a leading control.
  using Arity = CompilerTarget::OperationCapability::Arity;
  const bool controlled =
      namedControl || (width == 2 && descriptor->targetCount == 1 &&
                       op.arity().kind() == Arity::Kind::Variadic);
  if (descriptor->targetCount + static_cast<size_t>(controlled) != width) {
    return std::nullopt;
  }

  // The target has already expanded native aliases into fixed parameters.
  Gate gate{descriptor->gate, controlled, {}};
  auto fixed = op.fixedParameters();
  for (size_t i = 0; i < op.numParameters(); ++i) {
    const double angle = fixed.empty()
                             ? std::numbers::pi / 4.
                             : fixed[i].value_or(std::numbers::pi / 4.);
    if (!op.acceptsParameter(i, angle)) {
      return std::nullopt;
    }
    gate.angles.push_back(angle);
  }
  return gate;
}

llvm::Expected<RoutingBenchmark>
generateRoutingBenchmark(const mlir::CompilerTarget& target, int64_t depth,
                         uint64_t seed) {
  using namespace mlir;
  if (depth <= 0) {
    return llvm::createStringError("Routing depth must be positive");
  }
  if (target.numSites() < 2) {
    return llvm::createStringError(
        "Routing requires at least two target sites");
  }

  std::vector<Gate> gates;
  std::vector<Placement> placements;
  for (const auto& op : target.operations()) {
    for (size_t width = 1; width <= 2; ++width) {
      auto gate = nativeGate(op, width);
      if (!gate) {
        continue;
      }
      const auto index = gates.size();
      gates.push_back(std::move(*gate));
      if (!op.siteTuples().empty()) {
        for (const auto& tuple : op.siteTuples()) {
          auto sites = tuple.sites();
          placements.push_back({
              .gate = index,
              .first = *target.vertexForSite(sites.front()),
              .last = *target.vertexForSite(sites.back()),
          });
        }
        continue;
      }
      for (size_t v = 0; v < target.numSites(); ++v) {
        if (width == 1) {
          placements.push_back({.gate = index, .first = v, .last = v});
        } else {
          target.forEachNeighbour(v, [&](size_t other) {
            placements.push_back({.gate = index, .first = v, .last = other});
          });
        }
      }
    }
  }

  auto rng = makeMt19937(seed);
  llvm::shuffle(placements.begin(), placements.end(), rng);
  auto start = llvm::find_if(
      placements, [](const Placement& p) { return p.first != p.last; });
  if (start == placements.end()) {
    return llvm::createStringError(
        "Routing requires a supported two-qubit gate");
  }
  const auto anchor = rng() % 2 == 0 ? start->first : start->last;

  auto context = createCompilerContext();
  qc::QCProgramBuilder builder(context.get());
  builder.initialize();
  auto qubits =
      builder.allocQubitRegister(static_cast<int64_t>(target.numSites()), "q");
  auto ids = target.siteIds();
  std::vector<int64_t> layout(ids.begin(), ids.end());
  llvm::shuffle(layout.begin(), layout.end(), rng);
  SmallVector<Value> wires(layout.size());
  for (auto [i, id] : llvm::enumerate(layout)) {
    wires[*target.vertexForSite(id)] = qubits[i];
  }

  SmallVector<bool> used(layout.size());
  for (int64_t layer = 0; layer < depth; ++layer) {
    if (layer != 0) {
      llvm::shuffle(placements.begin(), placements.end(), rng);
      start = llvm::find_if(placements, [&](const Placement& p) {
        return p.first == anchor || p.last == anchor;
      });
    }
    // A gate on the same qubit in every layer proves the lower bound.
    std::iter_swap(placements.begin(), start);
    llvm::fill(used, false);
    for (const auto& p : placements) {
      if (used[p.first] || used[p.last]) {
        continue;
      }
      used[p.first] = true;
      used[p.last] = true;
      const auto& gate = gates[p.gate];
      SmallVector<Value> parameters;
      for (double angle : gate.angles) {
        parameters.push_back(builder.floatConstant(angle));
      }
      SmallVector<Value, 2> operands{wires[p.first]};
      if (p.last != p.first) {
        operands.push_back(wires[p.last]);
      }
      auto args = ValueRange(operands);
      const size_t controls = gate.controlled ? 1 : 0;
      auto result = failure();
      builder.withGateModifiers(
          args.take_front(controls), args.drop_front(controls), {}, false,
          [&](ValueRange targets) {
            result = qc::emitStandardGate(builder, builder.getLoc(), gate.gate,
                                          parameters, targets);
          });
      if (failed(result)) {
        return llvm::createStringError("Failed to emit native routing gate");
      }
    }
  }
  auto program = QCProgram::fromModule(context, builder.finalize());
  if (failed(program)) {
    return llvm::createStringError("Failed to build routing benchmark");
  }
  return RoutingBenchmark{std::move(*program), std::move(layout)};
}

} // namespace mqt::bench
