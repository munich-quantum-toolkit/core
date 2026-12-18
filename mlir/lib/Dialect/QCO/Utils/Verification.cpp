/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Utils/Verification.h"

#include "dd/CachedEdge.hpp"
#include "dd/Complex.hpp"
#include "dd/ComplexValue.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"
#include "mqt/Dialect/MQT/Utils/DenseUnitary.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"

#include "DDGateWalk.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <optional>
#include <stop_token>
#include <utility>

namespace mlir::qco {
constexpr double NUMERICAL_GUARD = 1e-12;
using Verdict = VerificationVerdict;
using Weight = std::complex<long double>;

static Weight weight(dd::MatrixDD edge) {
  return static_cast<std::complex<double>>(edge.w);
}

namespace {
// A recorded gate owns a DD root and a place on each wire it touches.
struct Gate {
  dd::MatrixDD matrix;
  SmallVector<dd::Qubit, 2> wires;
};

// The registered root protects the data block while the other side runs.
struct Circuit {
  dd::Package& package;
  dd::MatrixDD root = dd::MatrixDD::one();
  dd::mNode* data = nullptr;
  Weight scale = 1.L;

  SmallVector<Gate> gates;
  SmallVector<SmallVector<size_t, 4>> pending;
  size_t remaining = 0;

  explicit Circuit(dd::Package& dd) : package(dd) {}
  ~Circuit() {
    for (const auto& gate : gates) {
      if (!gate.wires.empty()) {
        package.decRef(gate.matrix);
      }
    }
    package.decRef(root);
  }
  Circuit(const Circuit&) = delete;
  Circuit& operator=(const Circuit&) = delete;

  LogicalResult apply(DDGate op, func::FuncOp func) {
    auto gate = op.getDD(package);
    if (!gate) {
      return func.emitError(llvm::toString(gate.takeError()));
    }
    if (pending.empty()) {
      root = package.applyOperation(*gate, root);
    } else if (op.targets.empty() && op.controls.empty()) {
      scale *= weight(*gate);
    } else {
      auto& stored =
          gates.emplace_back(*gate, SmallVector<dd::Qubit, 2>(op.targets));
      stored.wires.append(op.controls.begin(), op.controls.end());
      for (auto wire : stored.wires) {
        pending[wire].push_back(gates.size() - 1);
      }
      package.incRef(*gate);
      ++remaining;
    }
    return success();
  }

  // Fuse backwards on one or two wires. Gates can only pass disjoint
  // operations because each must lead all its wire stacks.
  dd::MatrixDD take(ArrayRef<dd::Qubit> zone, const std::stop_token& stop) {
    auto block = dd::MatrixDD::one();
    while (!stop.stop_requested()) {
      const auto* ready = llvm::find_if(zone, [&](auto wire) {
        if (pending[wire].empty()) {
          return false;
        }
        const auto i = pending[wire].back();
        const auto& wires = gates[i].wires;
        return llvm::all_of(wires, [&](auto q) {
          return pending[q].back() == i && llvm::is_contained(zone, q);
        });
      });
      if (ready == zone.end()) {
        break;
      }
      auto& gate = gates[pending[*ready].back()];
      block = block.isOneTerminal() ? gate.matrix
                                    : package.multiply(block, gate.matrix);
      for (auto wire : gate.wires) {
        pending[wire].pop_back();
      }
      package.decRef(gate.matrix);
      gate.wires.clear();
      --remaining;
      while (!gates.empty() && gates.back().wires.empty()) {
        gates.pop_back();
      }
      if (zone.size() > 2) {
        break;
      }
    }
    return block;
  }
};

struct Comparison {
  const VerificationOptions& options;
  std::optional<size_t> inputs;
  llvm::SmallBitVector zero;
  FailureOr<VerificationResult> unfinished =
      VerificationResult{Verdict::Unsupported};
  double uncertainty = 0.;

  LogicalResult interrupt() {
    unfinished = VerificationResult{Verdict::Inconclusive};
    return failure();
  }

  LogicalResult prepare(Circuit& circuit, func::FuncOp func,
                        const DDArgumentBindings& bindings) {
    SmallVector<dd::Qubit> logical;
    SmallVector<dd::Qubit> destination;
    auto& package = circuit.package;
    const bool alternating = options.method == VerificationMethod::Alternating;
    const auto permute = [&]() -> LogicalResult {
      // Fix one destination per swap, including any workspace moved by routing.
      for (size_t i = 0; i < destination.size(); ++i) {
        while (destination[i] != i) {
          const auto j = destination[i];
          const std::array pair{static_cast<dd::Qubit>(i), j};
          if (options.limits.stop.stop_requested() ||
              failed(circuit.apply(
                  {
                      .matrix = SWAPOp::getUnitaryMatrix().data,
                      .targets = pair,
                  },
                  func))) {
            return interrupt();
          }
          std::swap(destination[i], destination[j]);
        }
      }
      return success();
    };
    const auto initialize = [&](ArrayRef<DDWireRoot> origins) -> LogicalResult {
      auto layout = resolveDDWireLayout(func, origins);
      if (failed(layout)) {
        return failure();
      }
      const auto width = layout->inputWires.size();
      if (width > options.limits.maxQubits) {
        return interrupt();
      }
      if (inputs && *inputs != layout->numInputs) {
        return func.emitError("different numbers of program inputs");
      }
      if (!inputs) {
        inputs = layout->numInputs;
        zero.resize(*inputs);
        for (auto wire : options.zeroInputs) {
          if (wire >= *inputs || zero[wire]) {
            unfinished = failure();
            return func.emitError("expected distinct zero inputs in range");
          }
          zero.set(wire);
        }
      }
      if (alternating) {
        if (width != *inputs) {
          return func.emitError(
              "alternating verification cannot check clean workspace");
        }
        circuit.pending.resize(width);
      }
      if (width > package.qubits()) {
        if (auto error = package.resize(width)) {
          func.emitError(llvm::toString(std::move(error)));
          return interrupt();
        }
      }
      logical.resize(width);
      destination.resize(width);
      const auto empty = dd::MatrixDD::zero();
      for (auto [i, wire] : llvm::enumerate(layout->inputWires)) {
        const auto slot = static_cast<dd::Qubit>(i);
        logical[wire] = slot;
        if (i >= *inputs || zero[i]) {
          circuit.root = package.makeDDNode(
              slot, std::array{circuit.root, empty, empty, empty});
        }
      }
      package.incRef(circuit.root);
      for (auto [i, wire] : llvm::enumerate(layout->outputWires)) {
        const auto output = static_cast<dd::Qubit>(i);
        destination[logical[wire]] = output;
        if (alternating) {
          logical[wire] = output;
        }
      }
      // Walk backwards from aligned outputs. Relabeling the gates moves
      // the same permutation P to the input since P U = (P U P†) P.
      return alternating ? permute() : success();
    };

    const auto visit = [&](DDGate gate) -> LogicalResult {
      // A power can amplify the rounding error of a valid dense operand.
      if (!gate.matrix.empty()) {
        const auto dimension = size_t{1} << gate.targets.size();
        auto defect = mqt::checkDenseUnitary(gate.matrix, dimension);
        if (failed(defect)) {
          return func.emitError("resolved gate is not unitary");
        }
        // For total Gram row-sum error e << 1, ||B†B-I|| <= exp(e)-1.
        // Multiplication by B† also distorts ||A-zB|| by O(e). Reserve
        // 3e for both effects before treating the adjoint as the inverse.
        if (alternating && !gate.targets.empty()) {
          uncertainty += 3. * static_cast<double>(dimension) * *defect;
          if (uncertainty > NUMERICAL_GUARD / 2.) {
            return interrupt();
          }
        }
      }
      const auto remap = [&](dd::Qubit wire) { return logical[wire]; };
      const auto targets = llvm::map_to_vector(gate.targets, remap);
      const auto controls = llvm::map_to_vector(gate.controls, remap);
      gate.targets = targets;
      gate.controls = controls;
      if (failed(circuit.apply(gate, func))) {
        return interrupt();
      }
      return success();
    };
    GateWalk walk{visit, options.limits, initialize, {}};
    if (failed(walk.run(func, bindings))) {
      return walk.interrupted ? interrupt() : failure();
    }

    if (alternating) {
      return success();
    }
    if (failed(permute())) {
      return failure();
    }
    // Each high workspace level must have only its 00 block. A skipped
    // level is an identity, not a projection onto zero.
    auto edge = circuit.root;
    if (!std::isnormal(std::abs(weight(edge)))) {
      return interrupt();
    }
    for (size_t i = destination.size(); i > *inputs; --i) {
      if (edge.minWidth() != i || !edge.p->e[1].isZeroTerminal() ||
          !edge.p->e[2].isZeroTerminal() || !edge.p->e[3].isZeroTerminal()) {
        return func.emitError("workspace does not return to zero");
      }
      circuit.scale *= weight(edge);
      edge = edge.p->e[0];
    }
    circuit.data = edge.p;
    circuit.scale *= weight(edge);
    return std::isnormal(std::abs(circuit.scale)) ? success() : interrupt();
  }
};

struct CompressedBlock {
  dd::MatrixDD matrix = dd::MatrixDD::one();
  double norm = 1.;
  double error = 0.;
};

} // namespace

// Round only normalized internal weights. Bound the change to each child
// wN by |w-v| ||N|| + |v| ||N-Q|| for its replacement vQ. The children
// occupy disjoint blocks, so their squared Frobenius errors add.
static dd::MatrixDD compress(dd::Package& package, dd::MatrixDD root,
                             Comparison& comparison, double amplification) {
  DenseMap<dd::mNode*, CompressedBlock> cache;
  const auto scale = [&](dd::MatrixDD edge, Complex factor) {
    return package.cn.lookup(dd::mCachedEdge{
        edge.p, dd::ComplexValue{static_cast<Complex>(edge.w) * factor}});
  };
  const auto visit = [&](const auto& self, dd::mNode* node) -> CompressedBlock {
    if (dd::mNode::isTerminal(node) ||
        comparison.options.limits.stop.stop_requested()) {
      return {};
    }
    if (auto it = cache.find(node); it != cache.end()) {
      return it->second;
    }
    auto children = node->e;
    double norm = 0.;
    double error = 0.;
    for (auto& edge : children) {
      if (edge.w.exactlyZero()) {
        continue;
      }
      const auto child = self(self, edge.p);
      const auto w = static_cast<Complex>(edge.w);
      const auto v = static_cast<Complex>(package.cn.lookup(edge.w));
      norm += std::norm(w) * child.norm * child.norm;
      if (w != v || child.error != 0.) {
        const auto delta =
            std::abs(w - v) * child.norm + std::abs(v) * child.error;
        error += std::max(delta * delta, std::numeric_limits<double>::min());
        edge = scale(child.matrix, v);
      }
    }
    // An underflowed norm cannot justify rounding an ancestor.
    CompressedBlock block{
        {node, dd::Complex::one()},
        std::isnormal(norm) ? std::sqrt(norm * .5)
                            : std::numeric_limits<double>::infinity(),
    };
    if (std::isnormal(error) && std::isfinite(block.norm)) {
      block.matrix = package.makeDDNode(node->v, children);
      block.error = std::sqrt(error * .5);
    }
    cache.try_emplace(node, block);
    return block;
  };
  const auto block = visit(visit, root.p);
  const auto w = static_cast<Complex>(root.w);
  const auto error =
      comparison.uncertainty + amplification * std::abs(w) * block.error;
  if (block.error != 0. && error <= NUMERICAL_GUARD / 2.) {
    comparison.uncertainty = error;
    return scale(block.matrix, w);
  }
  return root;
}

// Build B† A from the output backwards, so we can restrict the
// input columns P and compare B† A P with P even for fixed inputs.
static LogicalResult alternate(Circuit& a, Circuit& b, Comparison& comparison) {
  auto& package = a.package;
  const auto& stop = comparison.options.limits.stop;
  const auto left = a.remaining;
  const auto right = b.remaining;
  // Restricting to 2^-k of the columns can amplify RMS error by 2^(k/2).
  const auto amplification =
      std::exp2(.5 * static_cast<double>(comparison.zero.count()));
  Circuit relative(package);
  auto& miter = relative.root;
  while (a.remaining != 0 || b.remaining != 0) {
    // Favor the side with the larger fraction left after synthesis.
    const bool preferLeft = a.remaining * right >= b.remaining * left;
    const auto& anchor =
        b.gates.empty() || (!a.gates.empty() && preferLeft) ? a : b;
    const auto zone = anchor.gates.back().wires;
    // Neither block needs a root until the next collection below.
    const auto lhs = a.take(zone, stop);
    const auto rhs = b.take(zone, stop);
    if (stop.stop_requested()) {
      return failure();
    }
    // Identical blocks cancel around a scalar, preserving its phase.
    if (!dd::isIdentity(miter) || lhs.p != rhs.p || lhs.w != rhs.w) {
      auto next = package.multiply(package.conjugateTranspose(rhs),
                                   package.multiply(miter, lhs));
      if ((a.remaining != 0 || b.remaining != 0) && !next.isTerminal() &&
          std::isfinite(amplification)) {
        next = compress(package, next, comparison, amplification);
      }
      package.incRef(next);
      package.decRef(miter);
      miter = next;
    }
    package.garbageCollect();
  }
  if (stop.stop_requested()) {
    return failure();
  }
  a.root = package.applyOperation(miter, a.root);
  a.data = a.root.p;
  b.data = b.root.p;
  a.scale *= weight(a.root);
  b.scale *= weight(b.root);
  return success(std::isnormal(std::abs(a.scale)) &&
                 std::isnormal(std::abs(b.scale)));
}

namespace {
// For each pair of unweighted blocks, write A = c B + R with R orthogonal
// to B. Accumulate squared residuals directly. Subtracting nearly equal
// squared norms would lose distances below sqrt(machine epsilon).
struct Projection {
  long double norm = 0.L;
  Weight coefficient = 0.L;
  long double residual = 0.L;

  [[nodiscard]] long double squared(Weight x, Weight y) const {
    return std::norm(x * coefficient - y) * norm + std::norm(x) * residual;
  }
};

class Distance {
public:
  explicit Distance(const Comparison& comparison) : comparison_(comparison) {}

  FailureOr<Projection> project(dd::mNode* a, dd::mNode* b) {
    if (comparison_.options.limits.stop.stop_requested()) {
      return failure();
    }
    if (dd::mNode::isTerminal(a) && dd::mNode::isTerminal(b)) {
      return Projection{1.L, 1.L, 0.L};
    }
    const auto key = std::pair{a, b};
    if (auto it = cache_.find(key); it != cache_.end()) {
      return it->second;
    }
    const auto level = std::max(dd::mNode::isTerminal(a) ? dd::Qubit{0} : a->v,
                                dd::mNode::isTerminal(b) ? dd::Qubit{0} : b->v);
    std::array<Projection, dd::NEDGE> children{};
    std::array<Weight, dd::NEDGE> x{};
    std::array<Weight, dd::NEDGE> y{};
    Projection result;
    for (size_t i = 0; i < children.size(); ++i) {
      const auto left = branch(a, level, i);
      const auto right = branch(b, level, i);
      x[i] = weight(left);
      y[i] = weight(right);
      if (x[i] == Weight{} && y[i] == Weight{}) {
        continue;
      }
      // A zero incoming weight makes that child arbitrary. Use the other
      // block to get its norm through the same cache.
      auto child = project(x[i] == Weight{} ? right.p : left.p,
                           y[i] == Weight{} ? left.p : right.p);
      if (failed(child)) {
        return failure();
      }
      children[i] = *child;
      result.norm += std::norm(y[i]) * child->norm;
      result.coefficient +=
          std::conj(y[i]) * x[i] * child->coefficient * child->norm;
    }
    if (!std::isnormal(result.norm)) {
      return failure();
    }
    result.coefficient /= result.norm;
    for (size_t i = 0; i < children.size(); ++i) {
      result.residual += children[i].squared(x[i], result.coefficient * y[i]);
    }
    // A fixed input has only one allowed column. Skipped identity levels
    // are free and already normalized.
    if (!comparison_.zero[level]) {
      result.norm /= 2.L;
      result.residual /= 2.L;
    }
    cache_.try_emplace(key, result);
    return result;
  }

private:
  static dd::MatrixDD branch(dd::mNode* node, dd::Qubit level, size_t i) {
    if (!dd::mNode::isTerminal(node) && node->v == level) {
      return node->e[i];
    }
    return (i == 0 || i == 3) ? dd::MatrixDD{node, dd::Complex::one()}
                              : dd::MatrixDD::zero();
  }

  const Comparison& comparison_;
  DenseMap<std::pair<dd::mNode*, dd::mNode*>, Projection> cache_;
};

} // namespace

static VerificationResult compare(const Circuit& left, const Circuit& right,
                                  const Comparison& comparison) {
  if (comparison.options.limits.stop.stop_requested()) {
    return {Verdict::Inconclusive};
  }
  const auto tolerance = comparison.options.tolerance;
  const double guard = NUMERICAL_GUARD + comparison.uncertainty;
  const auto classify = [&](long double squared,
                            Verdict accepted) -> VerificationResult {
    const auto distance = static_cast<double>(std::sqrt(squared));
    if (!std::isfinite(distance)) {
      return {Verdict::Inconclusive};
    }
    if (distance < tolerance - guard) {
      return {accepted, distance};
    }
    return {
        distance > tolerance + guard ? Verdict::NotEquivalent
                                     : Verdict::Inconclusive,
        distance,
    };
  };
  if (left.data == right.data && left.scale == right.scale) {
    return classify(0.L, Verdict::Equivalent);
  }
  auto projection = Distance(comparison).project(left.data, right.data);
  if (failed(projection)) {
    return {Verdict::Inconclusive};
  }
  const auto fixed = classify(projection->squared(left.scale, right.scale),
                              Verdict::Equivalent);
  if (fixed.verdict != Verdict::NotEquivalent) {
    return fixed;
  }
  const auto delta =
      std::abs(left.scale * projection->coefficient) - std::abs(right.scale);
  return classify(delta * delta * projection->norm +
                      std::norm(left.scale) * projection->residual,
                  Verdict::EquivalentUpToGlobalPhase);
}

FailureOr<VerificationResult> verify(func::FuncOp left, func::FuncOp right,
                                     const VerificationOptions& options,
                                     const DDArgumentBindings& leftBindings,
                                     const DDArgumentBindings& rightBindings) {
  if (!left || !right || !std::isfinite(options.tolerance) ||
      options.tolerance < 0.) {
    return failure();
  }
  if (options.limits.stop.stop_requested()) {
    return VerificationResult{Verdict::Inconclusive};
  }
  const auto valid = [](ModuleOp moduleOp) {
    return moduleOp && succeeded(mlir::verify(moduleOp)) &&
           succeeded(verifyLinearity(moduleOp));
  };
  auto lhs = left->getParentOfType<ModuleOp>();
  auto rhs = right->getParentOfType<ModuleOp>();
  if (!valid(lhs) || (lhs != rhs && !valid(rhs))) {
    return failure();
  }
  auto package = dd::Package::create(0, {.exactMatrixWeights = true});
  if (!package) {
    left.emitError(llvm::toString(package.takeError()));
    return VerificationResult{Verdict::Inconclusive};
  }
  Circuit a(**package);
  Circuit b(**package);
  Comparison comparison{options, {}, {}};
  if (failed(comparison.prepare(a, left, leftBindings)) ||
      failed(comparison.prepare(b, right, rightBindings))) {
    return comparison.unfinished;
  }
  if (options.method == VerificationMethod::Alternating &&
      failed(alternate(a, b, comparison))) {
    return VerificationResult{Verdict::Inconclusive};
  }
  return compare(a, b, comparison);
}

} // namespace mlir::qco
