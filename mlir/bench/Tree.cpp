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
#include "mqt/Support/RandomSeed.h"
#include "mqt/bench/Generate.h"

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>
#include <vector>

namespace mqt::bench {

using namespace mlir;
using Edge = CompilerTarget::Coupling;
using Builder = qc::QCProgramBuilder;

static llvm::Expected<CompilerTarget>
makeTreeTarget(const std::vector<Edge>& edges) {
  if (edges.empty()) {
    return llvm::createStringError("A tree needs at least one edge");
  }
  // With n-1 edges, the target's connectivity check also excludes cycles.
  using Op = CompilerTarget::OperationCapability;
  return CompilerTarget::create(
      edges.size() + 1, CompilerTarget::Connectivity::fromCouplings(edges),
      CompilerTarget::NativeOperations::fromOperations({
          llvm::cantFail(Op::create("u", 1, 3)),
          llvm::cantFail(Op::create("h", 1, 0)),
          llvm::cantFail(Op::create("rx", 1, 1)),
          llvm::cantFail(Op::create("rz", 1, 1)),
          llvm::cantFail(Op::create("cx", 2, 0)),
          llvm::cantFail(Op::create("gphase", 0, 1)),
      }));
}

TreeBenchmark::TreeBenchmark(const CompilerTarget& target, uint64_t seed,
                             double scale)
    : target_(target), seed_(seed), initialLayout_(target.siteIds().vec()) {
  auto rng = makeMt19937(seed);
  llvm::shuffle(initialLayout_.begin(), initialLayout_.end(), rng);
  angle_ = (0.5 + static_cast<double>(rng()) * 0x1p-33) * scale;
}

static QCProgram
buildTreeProgram(const TreeBenchmark& tree,
                 function_ref<void(Builder&, ArrayRef<Value>)> emit) {
  auto context = createCompilerContext();
  Builder b(context.get());
  const auto n = tree.initialLayout().size();
  auto reg = b.allocQubitRegister(static_cast<int64_t>(n), "q");
  SmallVector<Value> wires(n);
  for (auto [i, site] : llvm::enumerate(tree.initialLayout())) {
    wires[static_cast<size_t>(site)] = reg[i];
  }
  emit(b, wires);
  return QCProgram::fromBuiltModule(context, b.finalize());
}

llvm::Expected<Hopping> Hopping::create(const std::vector<Edge>& edges,
                                        uint64_t seed, HoppingMethod method) {
  auto tree = makeTreeTarget(edges);
  if (!tree) {
    return tree.takeError();
  }
  return Hopping{*tree, seed, method};
}

// Rotate X or Y into Z at both endpoints and phase the entire string parity.
static void emitString(Builder& b, ArrayRef<Value> q, size_t x, size_t y,
                       double theta, bool useY) {
  constexpr double halfPi = std::numbers::pi / 2;
  for (auto i : {x, y}) {
    useY ? b.rx(halfPi, q[i]) : b.h(q[i]);
  }
  auto chain = llvm::zip_equal(q.drop_front(), q.drop_back());
  for (auto [control, target] : llvm::reverse(chain)) {
    b.cx(control, target);
  }
  b.rz(theta, q.front());
  for (auto [control, target] : chain) {
    b.cx(control, target);
  }
  for (auto i : {x, y}) {
    useY ? b.rx(-halfPi, q[i]) : b.h(q[i]);
  }
}

static QCProgram hoppingProgram(const Hopping& instance, bool reference) {
  return buildTreeProgram(instance, [&](Builder& b, ArrayRef<Value> q) {
    const auto& tree = instance.target();
    const double theta = instance.angle();
    size_t leaf = 0;
    while (tree.explicitNeighbours(leaf).size() != 1) {
      ++leaf;
    }
    const auto root = tree.explicitNeighbours(leaf).front();
    if (!reference && instance.method() == HoppingMethod::Separate) {
      emitString(b, q, root, leaf, theta, false);
      emitString(b, q, root, leaf, theta, true);
      return;
    }

    // Grow the tree from the endpoint pair. The grouped input uses a star.
    using Link = std::pair<size_t, size_t>;
    SmallVector<Link> links{{leaf, root}};
    links.reserve(q.size() - 1);
    if (reference) {
      for (size_t i = 0; i < links.size(); ++i) {
        const auto [parent, v] = links[i];
        for (auto child : tree.explicitNeighbours(v)) {
          if (child != parent) {
            links.emplace_back(v, child);
          }
        }
      }
    } else {
      for (size_t v = 0; v < q.size(); ++v) {
        if (v != root && v != leaf) {
          links.emplace_back(root, v);
        }
      }
    }
    // Accumulate each branch's parity. A CZ into the root attaches its Z
    // string to both endpoint rotations.
    const auto parity = [&](Link edge) {
      auto [parent, child] = edge;
      if (parent == root) {
        b.h(q[child]).cx(q[root], q[child]).h(q[child]);
      } else {
        b.cx(q[child], q[parent]);
      }
    };
    auto branches = ArrayRef(links).drop_front();
    llvm::for_each(llvm::reverse(branches), parity);
    // CX conjugates RX and RZ into XX and ZZ. Rotate ZZ into YY.
    constexpr double halfPi = std::numbers::pi / 2;
    auto x = q[root];
    auto y = q[leaf];
    b.rx(-halfPi, x).rx(-halfPi, y);
    b.cx(x, y).rx(theta, x).rz(theta, y).cx(x, y);
    b.rx(halfPi, x).rx(halfPi, y);
    llvm::for_each(branches, parity);
  });
}

QCProgram Hopping::generate() const { return hoppingProgram(*this, false); }

QCProgram Hopping::generateReference() const {
  return hoppingProgram(*this, true);
}

llvm::Expected<MaxCut> MaxCut::create(const std::vector<Edge>& edges,
                                      uint64_t seed) {
  auto tree = makeTreeTarget(edges);
  if (!tree) {
    return tree.takeError();
  }
  // Keep the normalized trace of the cost layer above 1/sqrt(2) at any width.
  return MaxCut(*tree, seed, 1. / std::sqrt(static_cast<double>(edges.size())));
}

static QCProgram maxCutProgram(const MaxCut& instance, bool reference) {
  return buildTreeProgram(instance, [&](Builder& b, ArrayRef<Value> q) {
    for (auto wire : q) {
      b.h(wire);
    }
    auto order = llvm::to_vector(instance.target().couplings());
    llvm::shuffle(order.begin(), order.end(), makeMt19937(instance.seed()));
    auto costAngle = b.floatConstant(-instance.angle());
    for (const auto& [a, c] : order) {
      auto x = q[static_cast<size_t>(a)];
      auto y = q[static_cast<size_t>(c)];
      if (reference) {
        b.cx(x, y).rz(costAngle, y).cx(x, y);
      } else {
        b.rzz(costAngle, x, y);
      }
    }
    auto mixerAngle = b.floatConstant(std::numbers::pi / 4);
    for (auto wire : q) {
      b.rx(mixerAngle, wire);
    }
  });
}

QCProgram MaxCut::generate() const { return maxCutProgram(*this, false); }

QCProgram MaxCut::generateReference() const {
  return maxCutProgram(*this, true);
}

} // namespace mqt::bench
