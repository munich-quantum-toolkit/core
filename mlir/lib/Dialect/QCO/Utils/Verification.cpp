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

#include "dd/Complex.hpp"
#include "dd/DDDefinitions.hpp"
#include "dd/Edge.hpp"
#include "dd/Node.hpp"
#include "dd/Package.hpp"
#include "mqt/Dialect/MQT/Utils/DenseUnitary.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/DDAdapter.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"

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
#include <optional>
#include <utility>

namespace mlir::qco {
using Verdict = VerificationVerdict;
using Weight = std::complex<long double>;

static Weight weight(dd::MatrixDD edge) {
  return static_cast<std::complex<double>>(edge.w);
}

namespace {
// The registered root protects the data block while the other side runs.
struct Circuit {
  dd::Package& package;
  dd::MatrixDD root = dd::MatrixDD::one();
  dd::mNode* data = nullptr;
  Weight scale = 1.L;

  explicit Circuit(dd::Package& dd) : package(dd) {}
  ~Circuit() { package.decRef(root); }
  Circuit(const Circuit&) = delete;
  Circuit& operator=(const Circuit&) = delete;

  LogicalResult apply(llvm::Expected<dd::MatrixDD> gate, func::FuncOp func) {
    if (!gate) {
      return func.emitError(llvm::toString(gate.takeError()));
    }
    root = package.applyOperation(*gate, root);
    return success();
  }
};

struct Comparison {
  const VerificationOptions& options;
  std::optional<size_t> inputs;
  llvm::SmallBitVector zero;
  FailureOr<VerificationResult> unfinished =
      VerificationResult{Verdict::Unsupported};

  LogicalResult interrupt() {
    unfinished = VerificationResult{Verdict::Inconclusive};
    return failure();
  }

  LogicalResult construct(Circuit& circuit, func::FuncOp func,
                          const DDArgumentBindings& bindings) {
    SmallVector<dd::Qubit> logical;
    SmallVector<dd::Qubit> destination;
    auto& package = circuit.package;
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
        destination[logical[wire]] = static_cast<dd::Qubit>(i);
      }
      return success();
    };

    const auto visit = [&](DDGate gate) -> LogicalResult {
      // A power can amplify the rounding error of a valid dense operand.
      if (!gate.matrix.empty() &&
          !mqt::isDenseUnitary(gate.matrix, size_t{1} << gate.targets.size())) {
        return func.emitError("resolved gate is not unitary");
      }
      const auto remap = [&](dd::Qubit wire) { return logical[wire]; };
      const auto targets = llvm::map_to_vector(gate.targets, remap);
      const auto controls = llvm::map_to_vector(gate.controls, remap);
      gate.targets = targets;
      gate.controls = controls;
      if (failed(circuit.apply(gate.getDD(package), func))) {
        return interrupt();
      }
      return success();
    };
    GateWalk walk{visit, options.limits, initialize, {}};
    if (failed(walk.run(func, bindings))) {
      return walk.interrupted ? interrupt() : failure();
    }

    // Fix one destination per swap, including any workspace moved by routing.
    for (size_t i = 0; i < destination.size(); ++i) {
      while (destination[i] != i) {
        const auto j = destination[i];
        if (options.limits.stop.stop_requested() ||
            failed(circuit.apply(makeGateDD(package, SWAPOp::getUnitaryMatrix(),
                                            {static_cast<dd::Qubit>(i), j}),
                                 func))) {
          return interrupt();
        }
        std::swap(destination[i], destination[j]);
      }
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
  constexpr double guard = 1e-12;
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
  if (failed(comparison.construct(a, left, leftBindings)) ||
      failed(comparison.construct(b, right, rightBindings))) {
    return comparison.unfinished;
  }
  return compare(a, b, comparison);
}

} // namespace mlir::qco
