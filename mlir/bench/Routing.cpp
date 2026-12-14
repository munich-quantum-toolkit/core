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

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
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

struct Placements {
  SmallVector<size_t> singles;
  SmallVector<size_t> pairs;
  std::vector<Placement> local;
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
  if (descriptor->targetCount + static_cast<size_t>(controlled) != width ||
      (namedControl && qc::controlledGateName(descriptor->operationSymbol, 1) !=
                           op.canonicalName())) {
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

// Draw from the legal gate placements without enumerating all ordered pairs.
// A shuffled site list supplies uniform endpoints as the layer fills up.
static SmallVector<Placement> sampleLayer(Placements& choices, size_t numSites,
                                          std::optional<size_t> anchor,
                                          std::mt19937& rng) {
  using namespace mlir;
  SmallVector<Placement> layer;
  SmallVector<bool> used(numSites);
  SmallVector<size_t> sites;
  if (!choices.singles.empty() || !choices.pairs.empty()) {
    sites.resize(numSites);
    std::iota(sites.begin(), sites.end(), size_t{0});
    llvm::shuffle(sites.begin(), sites.end(), rng);
  }
  auto nextSite = [&] {
    while (used[sites.back()]) {
      sites.pop_back();
    }
    return sites.pop_back_val();
  };

  // Start with a two-qubit gate, then start each later layer on the anchor.
  MutableArrayRef<Placement> local(choices.local);
  auto rest = std::ranges::partition(local, [&](const Placement& p) {
    return anchor ? p.first == *anchor || p.last == *anchor : p.first != p.last;
  });
  const auto starts = local.size() - rest.size();
  size_t available = numSites;
  while (available != 0) {
    const auto eligible = layer.empty() ? starts : local.size();
    const bool pinned = layer.empty() && anchor.has_value();
    const auto singles =
        layer.empty() && !anchor
            ? 0
            : choices.singles.size() * (pinned ? 1 : available);
    // The pinned site can be either endpoint of an ordered pair.
    const auto pairs =
        choices.pairs.size() * (pinned ? 2 : available) * (available - 1);
    const auto total = eligible + singles + pairs;
    if (total == 0) {
      break;
    }
    const auto pick = std::uniform_int_distribution<size_t>(0, total - 1)(rng);
    Placement p{};
    if (pick < eligible) {
      // Discard blocked local placements lazily, each at most once.
      p = local[pick];
      std::swap(local[pick], local.back());
      local = local.drop_back();
      if (used[p.first] || used[p.last]) {
        continue;
      }
    } else {
      p.first = pinned ? *anchor : nextSite();
      if (pick < eligible + singles) {
        p.gate = choices.singles[(pick - eligible) % choices.singles.size()];
        p.last = p.first;
      } else {
        p.gate =
            choices.pairs[(pick - eligible - singles) % choices.pairs.size()];
        used[p.first] = true;
        p.last = nextSite();
        if (pinned && rng() % 2 == 0) {
          std::swap(p.first, p.last);
        }
      }
    }
    used[p.first] = used[p.last] = true;
    available -= p.first == p.last ? 1 : 2;
    layer.push_back(p);
  }
  return layer;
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
  Placements choices;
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
          choices.local.push_back({
              .gate = index,
              .first = *target.vertexForSite(sites.front()),
              .last = *target.vertexForSite(sites.back()),
          });
        }
        continue;
      }
      if (width == 1) {
        choices.singles.push_back(index);
      } else if (target.connectivityKind() ==
                 CompilerTarget::Connectivity::Kind::AllToAll) {
        choices.pairs.push_back(index);
      } else {
        for (size_t v = 0; v < target.numSites(); ++v) {
          target.forEachNeighbour(v, [&](size_t other) {
            choices.local.push_back({.gate = index, .first = v, .last = other});
          });
        }
      }
    }
  }

  auto rng = makeMt19937(seed);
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

  std::optional<size_t> anchor;
  for (int64_t layer = 0; layer < depth; ++layer) {
    auto placements = sampleLayer(choices, layout.size(), anchor, rng);
    if (placements.empty()) {
      return llvm::createStringError(
          "Routing requires a supported two-qubit gate");
    }
    if (!anchor) {
      // A gate on the same qubit in every layer proves the lower bound.
      const auto& start = placements.front();
      anchor = rng() % 2 == 0 ? start.first : start.last;
    }
    for (const auto& p : placements) {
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
