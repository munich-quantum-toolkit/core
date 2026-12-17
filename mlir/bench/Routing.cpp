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
#include "mqt/Compiler/TargetCompilation.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Support/RandomSeed.h"
#include "mqt/bench/Generate.h"

#include "mlir/IR/Value.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace mqt::bench {

using namespace mlir;
using Gate = CompilerTarget::GateKind;
using Basis = CompilerTarget::SingleQubitBasis;

// Binary fractions in [0.25, 1.25) fit bounded entanglers and replay exactly.
static double angle(std::mt19937& rng) {
  return 0.25 + static_cast<double>(rng()) * 0x1p-32;
}

static void rotate(qc::QCProgramBuilder& b,
                   const CompilerTarget::SynthesisBasis& basis, Value q,
                   std::mt19937& rng) {
  const double theta = angle(rng);
  const bool first = rng() % 2 == 0;
  switch (basis.singleQubit) {
  case Basis::U: {
    const double phi = angle(rng);
    b.u(theta, phi, angle(rng), q);
    return;
  }
  case Basis::GPI:
    b.r(std::numbers::pi / 2., theta, q);
    return;
  case Basis::R:
    b.r(theta, angle(rng), q);
    return;
  case Basis::XYX:
    first ? b.rx(theta, q) : b.ry(theta, q);
    return;
  case Basis::ZYZ:
  case Basis::XZX:
  case Basis::ZXZ:
  case Basis::ZSXX:
    if (first) {
      basis.phaseRotation ? b.p(theta, q) : b.rz(theta, q);
    } else if (basis.singleQubit == Basis::ZYZ) {
      b.ry(theta, q);
    } else if (basis.singleQubit != Basis::ZSXX) {
      basis.xRotationViaHadamard ? b.h(q) : b.rx(theta, q);
    } else if (const auto& turns = basis.quarterTurnGates) {
      if (turns->gate == Gate::R) {
        b.r(turns->quarterTurnAngle, 0., q);
      } else if (turns->gate == Gate::RY) {
        b.ry(turns->quarterTurnAngle, q);
      } else {
        b.rx(turns->quarterTurnAngle, q);
      }
    } else {
      basis.useSXdg ? b.sxdg(q) : b.sx(q);
    }
    return;
  }
}

static void entangle(qc::QCProgramBuilder& b, CompilerTarget::Entangler gate,
                     Value x, Value y, std::mt19937& rng) {
  const double theta =
      gate.parameterized() ? angle(rng) : std::numbers::pi / 2.;
  switch (gate.gate) {
  case Gate::CX:
    b.cx(x, y);
    return;
  case Gate::CZ:
    b.cz(x, y);
    return;
  case Gate::ECR:
    b.ecr(x, y);
    return;
  case Gate::ISWAP:
    b.iswap(x, y);
    return;
  case Gate::SQRTISWAP:
    b.xx_plus_yy(-std::numbers::pi / 2., 0., x, y);
    return;
  case Gate::CP:
    b.cp(std::numbers::pi, x, y);
    return;
  case Gate::RXX:
    b.rxx(theta, x, y);
    return;
  case Gate::RYY:
    b.ryy(theta, x, y);
    return;
  case Gate::RZX:
    b.rzx(theta, x, y);
    return;
  case Gate::RZZ:
    b.rzz(theta, x, y);
    return;
  default:
    llvm_unreachable("expected a synthesis entangler");
  }
}

llvm::Expected<RoutingBenchmark>
generateRoutingBenchmark(const mlir::CompilerTarget& target, int64_t depth,
                         uint64_t seed, int64_t swaps) {
  if (depth <= 0 || swaps < 0 || swaps > depth / 6) {
    return llvm::createStringError(
        "Routing requires positive depth and six layers per requested SWAP");
  }
  auto placement = getPlacementTarget(target);
  if (!placement) {
    return placement.takeError();
  }
  const auto& device = *placement;
  const auto& basis = device.synthesisBasis();
  if (device.numSites() < 2 || !basis || !basis->entangler ||
      device.nativeOperationsKind() !=
          CompilerTarget::NativeOperations::Kind::Explicit) {
    return llvm::createStringError(
        "Routing requires at least two placeable sites and a common native "
        "synthesis basis with an entangler");
  }

  auto rng = makeMt19937(seed);
  auto ids = device.siteIds();
  std::vector<int64_t> layout(ids.begin(), ids.end());
  llvm::shuffle(layout.begin(), layout.end(), rng);
  const bool complete =
      device.connectivityKind() == CompilerTarget::Connectivity::Kind::AllToAll;
  SmallVector<size_t> vertices(ids.size());
  std::iota(vertices.begin(), vertices.end(), size_t{0});
  llvm::shuffle(vertices.begin(), vertices.end(), rng);
  size_t center = vertices.front();
  if (swaps > 0) {
    if (complete || ids.size() < 3 ||
        llvm::any_of(device.couplings(), [&](auto edge) {
          const auto a = *device.vertexForSite(edge.first);
          const auto b = *device.vertexForSite(edge.second);
          return llvm::any_of(device.explicitNeighbours(a), [&](size_t c) {
            return device.areAdjacent(b, c);
          });
        })) {
      return llvm::createStringError(
          "Positive SWAP costs require a triangle-free graph with at least "
          "three sites");
    }
    center = *llvm::find_if(vertices, [&](size_t v) {
      return device.explicitNeighbours(v).size() >= 2;
    });
  }

  auto context = createCompilerContext();
  qc::QCProgramBuilder builder(context.get());
  builder.initialize();
  auto reg = builder.allocQubitRegister(static_cast<int64_t>(ids.size()), "q");
  SmallVector<Value> wires(ids.size());
  for (auto [i, id] : llvm::enumerate(layout)) {
    wires[*device.vertexForSite(id)] = reg[i];
  }

  std::vector<std::tuple<size_t, int64_t, int64_t>> route;
  size_t emitted = 0;
  size_t left = 0;
  size_t right = 0;
  for (int64_t layer = 0; layer < depth; ++layer) {
    if (depth != 1 && layer % 2 == 0) {
      for (auto wire : reg.qubits) {
        rotate(builder, *basis, wire, rng);
      }
      emitted += wires.size();
      continue;
    }

    // Keep the center paired even on an odd number of fully connected sites.
    llvm::shuffle(vertices.begin() + (complete ? 1 : 0), vertices.end(), rng);
    SmallVector<bool> used(ids.size());
    const auto pair = [&](size_t a, size_t b) {
      used[a] = used[b] = true;
      auto gates = device.synthesisEntanglers();
      const auto gate = gates[rng() % gates.size()];
      if (rng() % 2 == 0) {
        std::swap(a, b);
      }
      if (!device.supports(gate, std::array{ids[a], ids[b]})) {
        std::swap(a, b);
      }
      entangle(builder, gate, wires[a], wires[b], rng);
      ++emitted;
    };
    if (complete) {
      for (size_t i = 1; i < vertices.size(); i += 2) {
        pair(vertices[i - 1], vertices[i]);
      }
      continue;
    }

    // AB, BC, AC force a move on a triangle-free graph. Exchanging A and B
    // before AC suffices. Successive triples share the wire now at B.
    auto neighbours = device.explicitNeighbours(center);
    if (layer / 6 < swaps) {
      if (layer % 6 == 1) {
        const auto i = rng() % neighbours.size();
        left = neighbours[i];
        right = neighbours[(i + 1 + rng() % (neighbours.size() - 1)) %
                           neighbours.size()];
      } else if (layer % 6 == 5) {
        route.emplace_back(emitted, ids[left], ids[center]);
        std::swap(wires[left], wires[center]);
      }
      pair(center, layer % 6 == 1 ? left : right);
    } else {
      pair(center, neighbours[rng() % neighbours.size()]);
    }
    for (auto v : vertices) {
      if (used[v]) {
        continue;
      }
      auto adjacent = device.explicitNeighbours(v);
      const auto* it =
          llvm::find_if(adjacent, [&](size_t u) { return !used[u]; });
      if (it != adjacent.end()) {
        pair(v, *it);
      }
    }
  }
  return RoutingBenchmark{
      QCProgram::fromBuiltModule(context, builder.finalize()),
      target,
      depth,
      seed,
      std::move(layout),
      std::move(route),
  };
}

} // namespace mqt::bench
