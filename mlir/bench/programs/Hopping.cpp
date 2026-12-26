/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/bench/Hopping.h"

#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/bench/CXBenchmarkData.h"

#include "Programs.h"

#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>

namespace mqt::bench {

using namespace mlir;

llvm::Expected<Hopping>
Hopping::create(ArrayRef<CompilerTarget::Coupling> edges, uint64_t seed,
                HoppingMethod method) {
  auto data = detail::CXBenchmarkData::create(edges, seed);
  if (!data) {
    return data.takeError();
  }
  return Hopping{std::move(*data), method};
}

// Rotate X or Y into Z at both endpoints and phase the entire string parity.
static void emitString(qc::QCProgramBuilder& b, ArrayRef<Value> q, size_t x,
                       size_t y, double theta, bool useY) {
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

void hopping(qc::QCProgramBuilder& builder, const Hopping& benchmark,
             ArrayRef<Value> wires, bool reference) {
  const auto& tree = benchmark.target();
  const double theta = benchmark.angle();
  size_t leaf = 0;
  while (tree.explicitNeighbours(leaf).size() != 1) {
    ++leaf;
  }
  const auto root = tree.explicitNeighbours(leaf).front();
  if (!reference && benchmark.method() == HoppingMethod::Separate) {
    emitString(builder, wires, root, leaf, theta, false);
    emitString(builder, wires, root, leaf, theta, true);
    return;
  }

  // Grow the tree from the endpoint pair. The grouped input uses a star.
  using Link = std::pair<size_t, size_t>;
  SmallVector<Link> links{{leaf, root}};
  links.reserve(wires.size() - 1);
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
    for (size_t v = 0; v < wires.size(); ++v) {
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
      builder.h(wires[child]).cx(wires[root], wires[child]).h(wires[child]);
    } else {
      builder.cx(wires[child], wires[parent]);
    }
  };
  auto branches = ArrayRef(links).drop_front();
  llvm::for_each(llvm::reverse(branches), parity);
  // CX conjugates RX and RZ into XX and ZZ. Rotate ZZ into YY.
  constexpr double halfPi = std::numbers::pi / 2;
  auto x = wires[root];
  auto y = wires[leaf];
  builder.rx(-halfPi, x).rx(-halfPi, y);
  builder.cx(x, y).rx(theta, x).rz(theta, y).cx(x, y);
  builder.rx(halfPi, x).rx(halfPi, y);
  llvm::for_each(branches, parity);
}

} // namespace mqt::bench
