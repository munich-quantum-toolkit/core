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
#include "dd/WorkerBudget.hpp"
#include "mqt/Conversion/QCOToZX/QCOToZX.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/Utils/DenseUnitary.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Utils/DDFunctionality.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Dialect/ZX/Verification/Verification.h"

#include "DDGateWalk.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stop_token>
#include <utility>
#include <variant>
#include <vector>

namespace mlir::qco {
constexpr double NUMERICAL_GUARD = 1e-12;
using Verdict = VerificationVerdict;
using Relation = VerificationRelation;
using Method = VerificationMethod;
using Basis = dd::BasisStates;
using Weight = std::complex<long double>;

static Weight weight(dd::MatrixDD edge) {
  return static_cast<std::complex<double>>(edge.w);
}

static DDGate swapGate(ArrayRef<dd::Qubit> pair) {
  static const auto SWAP = SWAPOp::getUnitaryMatrix();
  return {
      .matrix = SWAP.data,
      .targets = pair,
  };
}

static bool sameLabels(ArrayRef<DDReadoutBit> a, ArrayRef<DDReadoutBit> b) {
  return std::ranges::equal(a, b, [](const auto& x, const auto& y) {
    return x.resultIndex == y.resultIndex && x.bitIndex == y.bitIndex &&
           x.name == y.name;
  });
}

// Two additional source indices encode the constants zero and one.
static unsigned bitSource(const DDReadoutBit& bit, unsigned width) {
  if (const auto* wire = bit.wire()) {
    return *wire;
  }
  return width + static_cast<unsigned>(std::get<bool>(bit.source));
}

static LogicalResult markZeroInputs(func::FuncOp func, ArrayRef<size_t> inputs,
                                    llvm::SmallBitVector& zero) {
  for (auto wire : inputs) {
    if (wire >= zero.size() || zero[wire]) {
      return func.emitError("expected distinct zero inputs in range");
    }
    zero.set(wire);
  }
  return success();
}

static LogicalResult checkOutputs(func::FuncOp func,
                                  ArrayRef<DDReadoutBit> outputs,
                                  const VerificationOptions& options) {
  if (!options.observedOutputs.empty() &&
      outputs.size() != options.observedOutputs.size()) {
    return func.emitError("expected distinct readout destinations in range");
  }
  return success();
}

constexpr size_t MIN_PARALLEL_GATES = 64;
constexpr size_t MAX_BLOCK_QUBITS = 3;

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

  SmallVector<DDReadoutBit> outputs;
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

  void replace(dd::MatrixDD next) {
    package.incRef(next);
    package.decRef(root);
    root = next;
  }

  void initialize(size_t width, const llvm::SmallBitVector& zero,
                  bool project) {
    const auto empty = dd::MatrixDD::zero();
    if (project) {
      for (size_t i = 0; i < width; ++i) {
        if (i >= zero.size() || zero[i]) {
          root = package.makeDDNode(static_cast<dd::Qubit>(i),
                                    std::array{root, empty, empty, empty});
        }
      }
    }
    package.incRef(root);
  }

  LogicalResult apply(DDGate op, func::FuncOp func) {
    auto gate =
        package.makeControlledGateDD(op.matrix, op.targets, op.controls);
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
      package.incRef(*gate);
    }
    return success();
  }

  [[nodiscard]] llvm::SmallBitVector measuredWires() const {
    llvm::SmallBitVector measured(pending.size());
    for (const auto& bit : outputs) {
      if (const auto* wire = bit.wire()) {
        measured.set(*wire);
      }
    }
    return measured;
  }

  void schedule() {
    remaining = gates.size();
    for (auto [i, gate] : llvm::enumerate(gates)) {
      for (auto wire : gate.wires) {
        pending[wire].push_back(i);
      }
    }
  }

  [[nodiscard]] auto blockWires() const {
    // Include adjacent interactions on up to three wires so a decomposed
    // Toffoli can cancel before either side touches the full miter.
    auto zone = llvm::to_vector<MAX_BLOCK_QUBITS>(gates.back().wires);
    for (const auto& gate : llvm::reverse(gates)) {
      if (zone.size() >= MAX_BLOCK_QUBITS || gate.wires.size() > 2) {
        break;
      }
      if (gate.wires.empty()) {
        continue;
      }
      const auto touches = [&](auto q) { return llvm::is_contained(zone, q); };
      if (llvm::none_of(gate.wires, touches)) {
        break;
      }
      for (auto wire : gate.wires) {
        if (!touches(wire)) {
          zone.push_back(wire);
        }
      }
    }
    return zone;
  }

  // A gate can only pass disjoint gates. It must lead all its wire stacks.
  dd::MatrixDD take(ArrayRef<dd::Qubit> zone, const std::stop_token& stop,
                    bool forward) {
    auto block = dd::MatrixDD::one();
    while (!stop.stop_requested()) {
      // A gate is ready when it leads one stack for each of its wires.
      // Scan backwards so the first ready wire in the zone wins.
      llvm::SmallDenseMap<size_t, unsigned> hits;
      auto ready = gates.size();
      for (const auto wire : llvm::reverse(zone)) {
        if (!pending[wire].empty()) {
          const auto i = pending[wire].back();
          if (++hits[i] == gates[i].wires.size()) {
            ready = i;
          }
        }
      }
      if (ready == gates.size()) {
        break;
      }
      auto& gate = gates[ready];
      if (block.isOneTerminal()) {
        block = gate.matrix;
      } else {
        block = forward ? package.multiply(gate.matrix, block)
                        : package.multiply(block, gate.matrix);
      }
      for (auto wire : gate.wires) {
        pending[wire].pop_back();
      }
      package.decRef(gate.matrix);
      gate.wires.clear();
      --remaining;
      while (!gates.empty() && gates.back().wires.empty()) {
        gates.pop_back();
      }
      if (zone.size() > MAX_BLOCK_QUBITS) {
        break;
      }
    }
    return block;
  }
};

struct Checker {
  std::unique_ptr<dd::Package> package;
  Circuit left{*package};
  Circuit right{*package};
};

struct Comparison {
  dd::MatrixDD compress(dd::Package& package, dd::MatrixDD root,
                        double amplification);

  const VerificationOptions& options;
  std::optional<size_t> inputs;
  llvm::SmallBitVector zero;
  FailureOr<VerificationResult> unfinished =
      VerificationResult{Verdict::Unsupported};
  double uncertainty = 0.;

  // Only unrestricted coherent miters preserve normalized Frobenius error.
  // Reserve half the margin above the guard for the final verdict and cap
  // the accumulated error even for loose tolerances.
  [[nodiscard]] double budget(double amplification = 1.) const {
    if (amplification != 1. || !options.zeroInputs.empty() ||
        options.relation != Relation::Coherent ||
        (options.method != Method::Auto &&
         options.method != Method::Alternating)) {
      return NUMERICAL_GUARD / 2.;
    }
    return std::clamp((options.tolerance - NUMERICAL_GUARD) * .5,
                      NUMERICAL_GUARD / 2., 4 * NUMERICAL_GUARD);
  }

  LogicalResult interrupt() {
    unfinished = VerificationResult{Verdict::Inconclusive};
    return failure();
  }

  LogicalResult prepare(Circuit& circuit, func::FuncOp func,
                        const DDArgumentBindings& bindings) {
    SmallVector<dd::Qubit> logical;
    SmallVector<dd::Qubit> destination;
    auto& package = circuit.package;
    const bool readout = options.relation == Relation::TerminalProbabilities;
    const bool alternating = options.method == Method::Alternating;
    const bool automatic = options.method == Method::Auto && !readout;
    bool sampling = false;
    const auto permute = [&]() -> LogicalResult {
      // Fix one destination per swap, including ancillas moved by routing.
      for (size_t i = 0; i < destination.size(); ++i) {
        while (destination[i] != i) {
          const auto j = destination[i];
          const std::array pair{static_cast<dd::Qubit>(i), j};
          if (options.limits.stop.stop_requested() ||
              failed(circuit.apply(swapGate(pair), func))) {
            return interrupt();
          }
          std::swap(destination[i], destination[j]);
        }
      }
      return success();
    };
    DenseMap<Value, dd::Qubit> scratch;
    const auto initialize = [&](ArrayRef<DDWireRoot> origins) -> LogicalResult {
      auto layout = resolveDDWireLayout(func, origins, readout);
      if (failed(layout)) {
        return failure();
      }
      // Resolve program positions first, including absent wires in a layout.
      // Each iteration must restore its scratch before the next allocation.
      const auto limit =
          std::min(options.limits.maxQubits, dd::Package::MAX_POSSIBLE_QUBITS);
      SmallVector<dd::Qubit> available;
      auto planned = func.walk([&](Operation* op) {
        if (auto sink = dyn_cast<SinkOp>(op)) {
          if (auto it = scratch.find(sink.getQubit()); it != scratch.end()) {
            available.push_back(it->second);
          }
          return WalkResult::advance();
        }
        auto alloc = dyn_cast<AllocOp>(op);
        if (!alloc || alloc->getBlock() == &func.front()) {
          return WalkResult::advance();
        }
        auto [sink, clean] = findScratchSink(alloc);
        if (!clean) {
          return WalkResult::advance();
        }
        if (available.empty()) {
          if (layout->inputWires.size() >= limit) {
            return WalkResult::interrupt();
          }
          const auto wire = static_cast<dd::Qubit>(layout->inputWires.size());
          layout->inputWires.push_back(wire);
          layout->outputWires.push_back(wire);
          available.push_back(wire);
        }
        // Record both ends so the wire stays reserved until the sink.
        const auto wire = available.pop_back_val();
        scratch.try_emplace(alloc.getResult(), wire);
        scratch.try_emplace(sink.getQubit(), wire);
        return WalkResult::advance();
      });
      const auto width = layout->inputWires.size();
      if (planned.wasInterrupted() || width > limit) {
        return interrupt();
      }
      if (inputs && *inputs != layout->numInputs) {
        return func.emitError("different numbers of program inputs");
      }
      if (!inputs) {
        inputs = layout->numInputs;
        zero.resize(*inputs);
        if (failed(markZeroInputs(func, options.zeroInputs, zero))) {
          unfinished = failure();
          return failure();
        }
      }
      // With a single allowed input construction is already rank one.
      sampling = options.method == Method::Simulation && !zero.all();
      // Prefer streaming construction for tiny circuits and for projections
      // onto at most four columns. Alternation builds the full miter first.
      const bool useMiter = automatic && width == *inputs && width > 3 &&
                            width - zero.count() > 2;
      const bool alignOutputs =
          (alternating && !readout) || sampling || useMiter;
      if (alignOutputs || readout) {
        if (alignOutputs && width != *inputs) {
          return func.emitError(
              "this verification method cannot check ancilla restoration");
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
      for (auto [i, wire] : llvm::enumerate(layout->inputWires)) {
        logical[wire] = static_cast<dd::Qubit>(i);
      }
      circuit.initialize(width, zero, !sampling);
      // Measurements already name physical wires. Applying the routing
      // permutation again would move the gates away from their readout.
      if (readout) {
        return success();
      }
      destination.resize(width);
      for (auto [i, wire] : llvm::enumerate(layout->outputWires)) {
        const auto output = static_cast<dd::Qubit>(i);
        destination[logical[wire]] = output;
        if (alignOutputs) {
          logical[wire] = output;
        }
      }
      // Align recorded gates at the outputs. Relabeling moves the
      // permutation P to the input since P U = (P U P†) P.
      return alignOutputs ? permute() : success();
    };

    // Ancilla inputs fix the high bits. Undo their contribution to the
    // normalized Frobenius error when compressing the projected operator.
    const auto compressAncillas = [&] {
      if (destination.size() > *inputs) {
        const auto fixed = destination.size() - *inputs + zero.count();
        circuit.replace(compress(package, circuit.root,
                                 std::exp2(.5 * static_cast<double>(fixed))));
      }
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
        // 3e before using unitarity for an inverse or discarding outputs.
        if ((automatic && !circuit.pending.empty()) || readout || sampling ||
            (alternating && !gate.targets.empty())) {
          uncertainty += 3. * *defect;
          if (!automatic && uncertainty > budget()) {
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
      // Collapse roundoff when an ancilla is disentangled.
      const auto isAncilla = [&](dd::Qubit q) { return q >= *inputs; };
      if (destination.size() > *inputs && (llvm::any_of(targets, isAncilla) ||
                                           llvm::any_of(controls, isAncilla))) {
        compressAncillas();
      }
      return success();
    };
    GateWalk walk{
        .visit = visit,
        .options = options.limits,
        .initialize = initialize,
        .scratch = &scratch,
        .observed = options.observedOutputs,
        .readout = readout ? &circuit.outputs : nullptr,
    };
    if (failed(walk.run(func, bindings))) {
      return walk.interrupted ? interrupt() : failure();
    }

    if (readout) {
      if (failed(checkOutputs(func, circuit.outputs, options))) {
        unfinished = failure();
        return failure();
      }
      for (auto& bit : circuit.outputs) {
        if (const auto* wire = bit.wire()) {
          bit.source = logical[*wire];
        }
      }
      return success();
    }
    if (!circuit.pending.empty() || alternating) {
      return success();
    }
    if (failed(permute())) {
      return failure();
    }
    // Each ancilla level must have only its 00 block. A skipped
    // level is an identity, not a projection onto zero.
    compressAncillas();
    auto edge = circuit.root;
    if (!std::isnormal(std::abs(weight(edge)))) {
      return interrupt();
    }
    for (size_t i = destination.size(); i > *inputs; --i) {
      if (edge.minWidth() != i || !edge.p->e[1].isZeroTerminal() ||
          !edge.p->e[2].isZeroTerminal() || !edge.p->e[3].isZeroTerminal()) {
        return func.emitError("an ancilla does not return to zero");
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
dd::MatrixDD Comparison::compress(dd::Package& package, dd::MatrixDD root,
                                  double amplification) {
  const auto limit = budget(amplification);
  if (root.isTerminal() || uncertainty >= limit) {
    return root;
  }
  DenseMap<dd::mNode*, CompressedBlock> cache;
  const auto scale = [&](dd::MatrixDD edge, Complex factor) {
    return package.cn.lookup(dd::mCachedEdge{
        edge.p, dd::ComplexValue{static_cast<Complex>(edge.w) * factor}});
  };
  const auto visit = [&](const auto& self, dd::mNode* node) -> CompressedBlock {
    if (dd::mNode::isTerminal(node) || options.limits.stop.stop_requested()) {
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
  const auto error = uncertainty + amplification * std::abs(w) * block.error;
  if (block.error != 0. && error <= limit) {
    uncertainty = error;
    return scale(block.matrix, w);
  }
  return root;
}

static void applyBlock(Circuit& circuit, dd::MatrixDD block, bool compressible,
                       Comparison& comparison, double amplification) {
  auto next = circuit.package.multiply(block, circuit.root);
  // Single-wire layers rarely repay a traversal of the whole DD.
  if (compressible && !next.isTerminal() && std::isfinite(amplification)) {
    next = comparison.compress(circuit.package, next, amplification);
  }
  circuit.replace(next);
  circuit.package.garbageCollect();
}

// A gate preserves the selected bits when no nonzero matrix entry
// connects different values of those bits.
static bool preservesBits(const dd::mNode* root,
                          const llvm::SmallBitVector& bits) {
  SmallVector<const dd::mNode*, 8> stack{root};
  while (!stack.empty()) {
    const auto* node = stack.pop_back_val();
    if (dd::mNode::isTerminal(node)) {
      continue;
    }
    if (bits[node->v] &&
        (!node->e[1].w.exactlyZero() || !node->e[2].w.exactlyZero())) {
      return false;
    }
    for (const auto& edge : node->e) {
      if (!dd::mNode::isTerminal(edge.p)) {
        stack.push_back(edge.p);
      }
    }
  }
  return true;
}

// A common suffix preserves distance on every input.
static void cancelSuffix(Circuit& a, Circuit& b) {
  while (!a.gates.empty() && !b.gates.empty() &&
         a.gates.back().matrix == b.gates.back().matrix) {
    for (auto* circuit : {&a, &b}) {
      circuit->package.decRef(circuit->gates.pop_back_val().matrix);
    }
  }
}

// An input prefix must preserve the subspace selected by the fixed bits.
static void cancelPrefix(Circuit& a, Circuit& b, Comparison& comparison,
                         const llvm::SmallBitVector& fixed) {
  auto& package = a.package;
  const auto& stop = comparison.options.limits.stop;
  const bool restricted = fixed.any();
  const auto take = [&](ArrayRef<Gate>& gates) {
    const auto& wires = gates.front().wires;
    auto matrix = gates.front().matrix;
    gates = gates.drop_front();
    while (!gates.empty() && gates.front().wires == wires &&
           !stop.stop_requested()) {
      matrix = package.multiply(gates.front().matrix, matrix);
      gates = gates.drop_front();
    }
    return matrix;
  };
  ArrayRef<Gate> left = a.gates;
  ArrayRef<Gate> right = b.gates;
  while (!left.empty() && !right.empty() && !stop.stop_requested()) {
    const auto& x = left.front();
    const auto& y = right.front();
    if (x.matrix == y.matrix &&
        (!restricted || preservesBits(x.matrix.p, fixed))) {
      left = left.drop_front();
      right = right.drop_front();
      continue;
    }
    // Cancel equivalent input bases before they spread a localized
    // difference. Charge any rounding to the final distance bound.
    if (restricted || comparison.options.relation != Relation::Coherent ||
        x.wires.size() != 1 || x.wires != y.wires) {
      break;
    }
    auto lhs = left;
    auto rhs = right;
    const auto relative =
        package.multiply(take(lhs), package.conjugateTranspose(take(rhs)));
    const auto prior = comparison.uncertainty;
    const auto phase = comparison.compress(package, relative, 1.);
    if (!phase.isTerminal() || phase.isZeroTerminal()) {
      comparison.uncertainty = prior;
      break;
    }
    a.scale *= weight(phase);
    left = lhs;
    right = rhs;
  }
  const auto trim = [&](Circuit& circuit, ArrayRef<Gate> remaining) {
    auto& gates = circuit.gates;
    auto* end = gates.end() - remaining.size();
    for (const auto& gate : ArrayRef<Gate>(gates.begin(), end)) {
      package.decRef(gate.matrix);
    }
    gates.erase(gates.begin(), end);
  };
  trim(a, left);
  trim(b, right);
}

// Work backwards for coherent checks to compare B† A P with P on the
// input columns P. For readout, build A P B† from the inputs instead.
// Aligned, unrestricted readout only needs its off-block weight.
static LogicalResult alternate(Circuit& a, Circuit& b, Comparison& comparison,
                               bool effects = false) {
  auto& package = a.package;
  const auto& stop = comparison.options.limits.stop;
  const bool forward =
      comparison.options.relation == Relation::TerminalProbabilities;
  if (!forward) {
    cancelPrefix(a, b, comparison, comparison.zero);
  }
  // Only interchange the sides if they share the same output projectors.
  if (!effects && a.gates.empty()) {
    a.gates.swap(b.gates);
    std::swap(a.scale, b.scale);
  }
  a.schedule();
  b.schedule();
  const auto left = a.remaining;
  const auto right = b.remaining;
  // Restricting to 2^-k of the columns can amplify RMS error by 2^(k/2).
  const auto amplification =
      std::exp2(.5 * static_cast<double>(comparison.zero.count()));
  Circuit relative(package);
  if (effects) {
    // Keep the input projector between the two circuits. Compression of
    // this product would also perturb its support projector.
    relative.replace(a.root);
  }
  auto& miter = relative.root;
  while (a.remaining != 0 || b.remaining != 0) {
    // Favor the side with the larger fraction left after synthesis.
    const bool preferLeft = a.remaining * right >= b.remaining * left;
    const auto& anchor =
        b.gates.empty() || (!a.gates.empty() && preferLeft) ? a : b;
    const auto zone = anchor.blockWires();
    // Neither block needs a root until the next collection below.
    const auto lhs = a.take(zone, stop, forward);
    const auto rhs = b.take(zone, stop, forward);
    if (stop.stop_requested()) {
      return failure();
    }
    // Identical blocks cancel around a scalar, preserving its phase.
    if (!miter.isTerminal() || lhs != rhs) {
      const auto adjoint = package.conjugateTranspose(rhs);
      auto next =
          forward ? package.multiply(lhs, miter) : package.multiply(miter, lhs);
      if (stop.stop_requested()) {
        return failure();
      }
      next = forward ? package.multiply(next, adjoint)
                     : package.multiply(adjoint, next);
      if (!effects && (a.remaining != 0 || b.remaining != 0) &&
          !next.isTerminal() && std::isfinite(amplification)) {
        next = comparison.compress(package, next, amplification);
      }
      relative.replace(next);
    }
    package.garbageCollect();
  }
  if (stop.stop_requested()) {
    return failure();
  }
  if (effects) {
    // M = A B† and M† M = B B† for the two input isometries A and B.
    // Conjugating both sets of measurement effects by B preserves distance.
    a.replace(miter);
    b.replace(package.multiply(package.conjugateTranspose(miter), miter));
    // The second Gram matrix uses each input map twice.
    comparison.uncertainty *= 2.;
    return success();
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
      if (a != b) {
        result.coefficient +=
            std::conj(y[i]) * x[i] * child->coefficient * child->norm;
      }
    }
    if (!std::isnormal(result.norm)) {
      return failure();
    }
    // The incoming weights can differ even when the block is shared.
    if (a == b) {
      result.coefficient = 1.L;
    } else {
      result.coefficient /= result.norm;
      for (size_t i = 0; i < children.size(); ++i) {
        result.residual += children[i].squared(x[i], result.coefficient * y[i]);
      }
    }
    // A fixed input has only one allowed column. Skipped identity levels
    // are free and already normalized.
    if (comparison_.options.relation == Relation::TerminalProbabilities ||
        !comparison_.zero[level]) {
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

static VerificationResult classify(const Comparison& comparison,
                                   long double squared,
                                   Verdict accepted = Verdict::Equivalent) {
  if (comparison.options.limits.stop.stop_requested()) {
    return {Verdict::Inconclusive};
  }
  const auto tolerance = comparison.options.tolerance;
  const double guard = NUMERICAL_GUARD + comparison.uncertainty;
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
}

// Outside the support of retained gates, only the original computational
// basis projectors matter. This includes controls with discarded targets.
static void prune(Circuit& circuit, bool paired) {
  const auto measured = circuit.measuredWires();
  auto live = paired ? measured : llvm::SmallBitVector(measured.size());
  for (auto& gate : llvm::reverse(circuit.gates)) {
    if (llvm::none_of(gate.wires, [&](auto q) { return live[q]; }) &&
        (paired || preservesBits(gate.matrix.p, measured))) {
      circuit.package.decRef(gate.matrix);
      gate.wires.clear();
      continue;
    }
    for (auto q : gate.wires) {
      live.set(q);
    }
  }
  llvm::erase_if(circuit.gates,
                 [](const Gate& gate) { return gate.wires.empty(); });
}

// Construct a permutation only when every pair of sources can be aligned.
static bool alignReadout(const Circuit& a, const Circuit& b,
                         SmallVectorImpl<std::array<dd::Qubit, 2>>& swaps) {
  const size_t width = b.pending.size();
  SmallVector<dd::Qubit> position(width);
  std::iota(position.begin(), position.end(), dd::Qubit{0});
  auto source = position;
  llvm::SmallBitVector fixed(width);
  for (const auto& [x, y] : llvm::zip_equal(a.outputs, b.outputs)) {
    if (x.wire() == nullptr || y.wire() == nullptr) {
      if (x.source != y.source) {
        return false;
      }
      continue;
    }
    const auto to = *x.wire();
    const auto from = position[*y.wire()];
    if (from != to && (fixed[to] || fixed[from])) {
      return false;
    }
    fixed.set(to);
    if (from != to) {
      swaps.push_back({from, to});
      std::swap(position[source[from]], position[source[to]]);
      std::swap(source[from], source[to]);
    }
  }
  return true;
}

// With unrestricted inputs and aligned projectors the squared distance
// is the normalized mass of A B† outside equal-outcome blocks.
static VerificationResult offBlock(dd::MatrixDD matrix, const Circuit& a,
                                   const Comparison& comparison) {
  const auto measured = a.measuredWires();
  struct Mass {
    long double total;
    long double outside;
  };
  DenseMap<dd::mNode*, Mass> cache;
  const auto visit = [&](const auto& self, dd::mNode* node) -> Mass {
    if (dd::mNode::isTerminal(node) ||
        comparison.options.limits.stop.stop_requested()) {
      return {.total = 1.L, .outside = 0.L};
    }
    if (auto it = cache.find(node); it != cache.end()) {
      return it->second;
    }
    Mass result{};
    for (auto [i, edge] : llvm::enumerate(node->e)) {
      if (edge.w.exactlyZero()) {
        continue;
      }
      const auto child = self(self, edge.p);
      const auto factor = std::norm(weight(edge)) / 2.L;
      const bool differs = measured[node->v] && (i == 1 || i == 2);
      result.total += factor * child.total;
      result.outside += factor * (differs ? child.total : child.outside);
    }
    cache.try_emplace(node, result);
    return result;
  };
  const auto mass = visit(visit, matrix.p);
  if (!std::isnormal(std::norm(weight(matrix)) * mass.total)) {
    return {Verdict::Inconclusive};
  }
  return classify(comparison, std::norm(weight(matrix)) * mass.outside);
}

// Keep a spanning forest of the equalities between the programs' bit
// sources. Each omitted label is determined by the others on both sides.
static bool addOutcomeLabel(llvm::IntEqClasses& groups, unsigned lhs,
                            unsigned rhs) {
  if (groups.findLeader(lhs) == groups.findLeader(rhs)) {
    return false;
  }
  groups.join(lhs, rhs);
  return true;
}

static auto outcomeLabels(const Circuit& a, const Circuit& b) {
  const auto n = static_cast<unsigned>(a.pending.size());
  const auto stride = n + 2;
  llvm::IntEqClasses groups(2 * stride);
  SmallVector<unsigned> degree(size_t{2} * stride);
  SmallVector<std::pair<unsigned, size_t>> labels;
  for (auto [i, x, y] : llvm::enumerate(a.outputs, b.outputs)) {
    if (x.wire() == nullptr && x.source == y.source) {
      continue;
    }
    const auto lhs = bitSource(x, n);
    const auto rhs = stride + bitSource(y, n);
    if (addOutcomeLabel(groups, lhs, rhs)) {
      ++degree[lhs];
      ++degree[rhs];
      labels.emplace_back(0, i);
    }
  }
  // Place a copied bit near the less shared source to limit live wires.
  for (auto& [anchor, i] : labels) {
    const auto lhs = bitSource(a.outputs[i], n);
    const auto rhs = bitSource(b.outputs[i], n);
    anchor = lhs >= n || rhs >= n
                 ? std::min({n, lhs, rhs})
                 : std::min(std::pair{degree[lhs], lhs},
                            std::pair{degree[stride + rhs], rhs})
                       .second;
  }
  llvm::sort(labels);
  return labels;
}

namespace {
// Rebuild a matrix in a new package or insert identity levels for labels.
struct MatrixCopy {
  dd::Package& package;
  const std::stop_token& stop;
  ArrayRef<dd::Qubit> data;
  DenseMap<dd::mNode*, dd::mCachedEdge> cache;

  MatrixCopy(dd::Package& dd, const std::stop_token& token,
             ArrayRef<dd::Qubit> labels = {})
      : package(dd), stop(token), data(labels) {}

  dd::mCachedEdge operator()(dd::MatrixDD edge) {
    const auto w = static_cast<dd::ComplexValue>(edge.w);
    if (edge.isTerminal() || stop.stop_requested()) {
      return dd::mCachedEdge::terminal(w);
    }
    if (auto it = cache.find(edge.p); it != cache.end()) {
      return {it->second.p, it->second.w * w};
    }
    std::array<dd::mCachedEdge, dd::NEDGE> children;
    llvm::transform(edge.p->e, children.begin(),
                    [&](auto child) { return (*this)(child); });
    const auto slot = data.empty() ? edge.p->v : data[edge.p->v];
    const auto block = package.makeDDNode(slot, children);
    cache.try_emplace(edge.p, block);
    return {block.p, block.w * w};
  }

  LogicalResult copyGates(const Circuit& source, Circuit& dest,
                          const llvm::SmallBitVector& fixed) {
    dest.initialize(package.qubits(), fixed, true);
    dest.scale = source.scale;
    dest.pending.resize(source.pending.size());
    dest.gates.reserve(source.gates.size());
    for (const auto& gate : source.gates) {
      if (stop.stop_requested()) {
        return failure();
      }
      const auto matrix = package.cn.lookup((*this)(gate.matrix));
      dest.gates.emplace_back(matrix, gate.wires);
      package.incRef(matrix);
    }
    return success();
  }
};
} // namespace

// Insert identity levels for the labels, then select the rows of A P
// matching each joint outcome y. The Gram matrix stores all effects
// P A† Π_y A P as diagonal blocks without enumerating outcomes.
static LogicalResult stackEffects(Circuit& circuit, ArrayRef<dd::Qubit> data,
                                  ArrayRef<std::pair<unsigned, size_t>> labels,
                                  const std::stop_token& stop) {
  auto& package = circuit.package;
  MatrixCopy transfer{package, stop, data};
  auto lifted = package.cn.lookup(transfer(circuit.root));
  const auto zero = dd::MatrixDD::zero();
  auto guard = dd::MatrixDD::one();
  for (const auto& [level, index] : labels) {
    if (stop.stop_requested()) {
      return failure();
    }
    const auto label = static_cast<dd::Qubit>(level);
    const auto& bit = circuit.outputs[index];
    const auto* source = bit.wire();
    const auto wire = source != nullptr ? data[*source] : label;
    const auto [low, high] = std::minmax(label, wire);
    const bool append = guard.minWidth() <= low;
    const auto base = append ? guard : dd::MatrixDD::one();
    const auto first =
        source != nullptr
            ? package.makeDDNode(low, std::array{base, zero, zero, zero})
        : std::get<bool>(bit.source) ? zero
                                     : base;
    const auto last =
        source != nullptr
            ? package.makeDDNode(low, std::array{zero, zero, zero, base})
        : std::get<bool>(bit.source) ? base
                                     : zero;
    const auto tag =
        package.makeDDNode(high, std::array{first, zero, zero, last});
    guard = append ? tag : package.multiply(tag, guard);
  }
  const auto tagged = package.multiply(guard, lifted);
  if (stop.stop_requested()) {
    return failure();
  }
  circuit.replace(package.multiply(package.conjugateTranspose(tagged), tagged));
  package.garbageCollect();
  return success(std::isnormal(std::abs(weight(circuit.root))));
}

static VerificationResult compareEffects(Circuit& a, Circuit& b,
                                         Comparison& comparison) {
  const size_t width = a.pending.size();
  auto labels = outcomeLabels(a, b);
  const auto size = width + labels.size();
  const auto free = *comparison.inputs - comparison.zero.count();
  // Leave enough exponent range for squared errors down to the guard.
  if (!std::isnormal(std::ldexp(static_cast<long double>(NUMERICAL_GUARD) *
                                    NUMERICAL_GUARD,
                                -static_cast<int>(size - free)))) {
    return {Verdict::Inconclusive};
  }
  if (auto error = a.package.resize(size)) {
    llvm::consumeError(std::move(error));
    return {Verdict::Inconclusive};
  }
  SmallVector<dd::Qubit> data;
  unsigned next = 0;
  auto* it = labels.begin();
  for (size_t i = 0; i <= width; ++i) {
    if (i < width) {
      data.push_back(static_cast<dd::Qubit>(next++));
    }
    while (it != labels.end() && it->first == i) {
      it->first = next++;
      ++it;
    }
  }
  for (auto* circuit : {&a, &b}) {
    if (failed(stackEffects(*circuit, data, labels,
                            comparison.options.limits.stop))) {
      return {Verdict::Inconclusive};
    }
  }
  // Distance divides by the full tagged dimension, even for skipped
  // identity levels. Restore the normalization by 2 times the input rank.
  auto projection = Distance(comparison).project(a.root.p, b.root.p);
  if (failed(projection)) {
    return {Verdict::Inconclusive};
  }
  const auto squared = projection->squared(weight(a.root) * std::norm(a.scale),
                                           weight(b.root) * std::norm(b.scale));
  return classify(comparison,
                  std::ldexp(squared, static_cast<int>(size - free) - 1));
}

static VerificationResult compareReadout(Circuit& a, Circuit& b,
                                         Comparison& comparison,
                                         func::FuncOp func) {
  if (!sameLabels(a.outputs, b.outputs)) {
    return {Verdict::NotEquivalent};
  }
  const auto& options = comparison.options;
  const bool alternating = options.method == Method::Alternating;
  const auto width = a.package.qubits();
  auto fixed = comparison.zero;
  fixed.resize(width, true); // Ancillas also start in zero.
  const bool unrestricted = fixed.none();
  cancelPrefix(a, b, comparison, fixed);
  // Keep the relative DD small when alternating two nonempty circuits.
  // Removing a phase from only one decomposition can spoil cancellation.
  const bool paired = unrestricted && !a.gates.empty() && !b.gates.empty();
  for (auto* circuit : {&a, &b}) {
    const auto zero = dd::MatrixDD::zero();
    for (size_t i = circuit->pending.size(); i < width; ++i) {
      circuit->replace(
          a.package.makeDDNode(static_cast<dd::Qubit>(i),
                               std::array{circuit->root, zero, zero, zero}));
    }
    circuit->pending.resize(width);
    prune(*circuit, paired);
  }
  SmallVector<std::array<dd::Qubit, 2>> swaps;
  const bool aligned = unrestricted && alignReadout(a, b, swaps);
  if (aligned) {
    if (a.gates.empty() && b.gates.empty()) {
      // Each swap joins two independent bits in the identity comparison.
      const auto independent = static_cast<long double>(swaps.size());
      return classify(comparison, 1.L - std::exp2(-independent));
    }
    for (const auto& pair : swaps) {
      if (options.limits.stop.stop_requested() ||
          failed(b.apply(swapGate(pair), func))) {
        return {Verdict::Inconclusive};
      }
    }
  }
  std::ranges::reverse(a.gates);
  std::ranges::reverse(b.gates);
  if (aligned || alternating) {
    if (failed(alternate(a, b, comparison, /*effects=*/!aligned))) {
      return {Verdict::Inconclusive};
    }
    return aligned ? offBlock(a.root, a, comparison)
                   : compareEffects(a, b, comparison);
  }
  // Bound the change of the stacked Gram matrix by
  // (2 ||A||_op + ||E||_op) ||E||_F for perturbation E. Charge the full
  // Frobenius error, undoing the DD normalization by sqrt(2^width).
  const auto amplification = 3. * std::exp2(.5 * static_cast<double>(width));
  for (auto* circuit : {&a, &b}) {
    circuit->schedule();
    while (circuit->remaining != 0) {
      const auto zone = circuit->gates.back().wires;
      const auto block = circuit->take(zone, options.limits.stop, true);
      if (options.limits.stop.stop_requested()) {
        return {Verdict::Inconclusive};
      }
      applyBlock(*circuit, block, zone.size() > 1 && circuit->remaining != 0,
                 comparison, amplification);
    }
  }
  return compareEffects(a, b, comparison);
}

static VerificationResult compare(const Circuit& left, const Circuit& right,
                                  const Comparison& comparison) {
  if (left.data == right.data && left.scale == right.scale) {
    return classify(comparison, 0.L, Verdict::Equivalent);
  }
  auto projection = Distance(comparison).project(left.data, right.data);
  if (failed(projection)) {
    return {Verdict::Inconclusive};
  }
  auto fixed =
      classify(comparison, projection->squared(left.scale, right.scale),
               Verdict::Equivalent);
  if (fixed.verdict != Verdict::NotEquivalent) {
    return fixed;
  }
  const auto delta =
      std::abs(left.scale * projection->coefficient) - std::abs(right.scale);
  return classify(comparison,
                  delta * delta * projection->norm +
                      std::norm(left.scale) * projection->residual,
                  Verdict::EquivalentUpToGlobalPhase);
}

// Retain the identity on common idle free wires. Their contribution cancels
// in Distance. On all other wires store one column |s><0|.
static dd::MatrixDD sampleInput(dd::Package& package,
                                const llvm::SmallBitVector& used,
                                ArrayRef<Basis> input) {
  const auto empty = dd::mCachedEdge::zero();
  auto state = dd::mCachedEdge::one();
  for (auto i : used.set_bits()) {
    if (input[i] == Basis::plus) {
      state.w *= dd::SQRT2_2;
    }
    const auto low = input[i] == Basis::one ? empty : state;
    const auto high = input[i] == Basis::zero ? empty : state;
    state = package.makeDDNode(static_cast<dd::Qubit>(i),
                               std::array{low, empty, high, empty});
  }
  return package.cn.lookup(state);
}

// Fuse once and retain the blocks across probes.
static LogicalResult fuse(Circuit& circuit, const std::stop_token& stop) {
  std::ranges::reverse(circuit.gates);
  circuit.schedule();
  Circuit fused(circuit.package);
  while (circuit.remaining != 0) {
    auto zone = circuit.gates.back().wires;
    auto block = circuit.take(zone, stop, true);
    if (stop.stop_requested()) {
      return failure();
    }
    circuit.package.incRef(block);
    fused.gates.emplace_back(block, std::move(zone));
  }
  circuit.gates = std::move(fused.gates);
  return success();
}

static VerificationResult simulate(Circuit& a, Circuit& b,
                                   Comparison& comparison,
                                   bool uniformOnly = false) {
  const auto& options = comparison.options;
  const auto& stop = options.limits.stop;
  if (options.maxSimulationSamples == 0) {
    return {Verdict::Inconclusive};
  }
  cancelSuffix(a, b);
  llvm::SmallBitVector used(comparison.zero.size());
  for (const auto& gate : llvm::concat<const Gate>(a.gates, b.gates)) {
    for (auto wire : gate.wires) {
      used.set(wire);
    }
  }
  used.reset(comparison.zero);
  const auto free = llvm::to_vector(used.set_bits());
  used |= comparison.zero;
  // Orthogonal outputs give the largest phase-aligned separation, sqrt(2).
  const auto maximum = std::exp2(.5 * (1. - static_cast<double>(free.size())));
  if (maximum <= options.tolerance + NUMERICAL_GUARD || failed(fuse(a, stop)) ||
      failed(fuse(b, stop))) {
    return {Verdict::Inconclusive};
  }

  const auto amplification =
      std::exp2(.5 * static_cast<double>(comparison.zero.count()));
  const auto initial = comparison.uncertainty;
  const auto split =
      std::ranges::mismatch(a.gates, b.gates, {}, &Gate::matrix, &Gate::matrix);
  ArrayRef<Gate> prefix(a.gates.begin(), split.in1);
  const auto run = [&](ArrayRef<Gate> gates, Circuit& output, double factor) {
    for (const auto& gate : gates) {
      if (stop.stop_requested()) {
        return failure();
      }
      applyBlock(output, gate.matrix, gate.wires.size() > 1, comparison,
                 factor);
    }
    return success();
  };
  const auto finish = [&](const Circuit& circuit, Circuit& output) {
    if (failed(run(ArrayRef<Gate>(circuit.gates).drop_front(prefix.size()),
                   output, amplification))) {
      return failure();
    }
    output.data = output.root.p;
    output.scale = circuit.scale * weight(output.root);
    return success(std::isnormal(std::abs(output.scale)));
  };
  // With one active wire, the only adjacent pair is already probed by |+>.
  constexpr std::array uniform{Basis::zero, Basis::one, Basis::plus};
  auto limit = options.maxSimulationSamples;
  if (uniformOnly || free.size() <= 1) {
    limit = std::min(limit, free.empty() ? size_t{1} : uniform.size());
  }
  std::mt19937_64 random(0);
  std::vector<Basis> input(*comparison.inputs, Basis::zero);
  for (size_t sample = 0; sample < limit; ++sample) {
    if (sample < uniform.size()) {
      for (auto wire : free) {
        input[wire] = uniform[sample];
      }
    } else {
      // Probe relative phases on adjacent basis states. Start at the
      // all-ones corner to activate gates with many controls.
      for (auto wire : free) {
        input[wire] = sample == uniform.size() || random() % 2 != 0
                          ? Basis::one
                          : Basis::zero;
      }
      input[free[random() % free.size()]] = Basis::plus;
    }
    // Compression errors accumulate within one probe only.
    comparison.uncertainty = initial;
    Circuit left(a.package);
    Circuit right(a.package);
    left.replace(sampleInput(a.package, used, input));
    // Evolve the common prefix once. Compression here affects both outputs.
    if (stop.stop_requested() ||
        failed(run(prefix, left, 2. * amplification))) {
      break;
    }
    right.replace(left.root);
    if (failed(finish(a, left)) || failed(finish(b, right))) {
      break;
    }
    // For every phase z and input projector P, the sample map S satisfies
    // PS = S and ||S|| <= 1. Thus ||(A-zB)S||_F <= ||(A-zB)P||_F.
    const auto result = compare(left, right, comparison);
    if (result.verdict == Verdict::NotEquivalent) {
      return {
          Verdict::NotEquivalent,
          std::nullopt,
          SimulationCounterexample{std::move(input), *result.distance},
      };
    }
  }
  return {Verdict::Inconclusive};
}

static VerificationResult run(Checker& checker, Method method,
                              Comparison& comparison) {
  auto& a = checker.left;
  auto& b = checker.right;
  if (method == Method::Simulation && !comparison.zero.all()) {
    return simulate(a, b, comparison);
  }
  if (method == Method::Alternating) {
    if (failed(alternate(a, b, comparison))) {
      return {Verdict::Inconclusive};
    }
  } else {
    // Replay recorded gates when the other side uses ancillas, the
    // unitarity guard rules out the miter or construction runs alongside it.
    for (auto* circuit : {&a, &b}) {
      if (circuit->pending.empty()) {
        continue;
      }
      for (const auto& gate : circuit->gates) {
        if (comparison.options.limits.stop.stop_requested()) {
          return {Verdict::Inconclusive};
        }
        circuit->root =
            circuit->package.applyOperation(gate.matrix, circuit->root);
      }
      if (!std::isnormal(std::abs(weight(circuit->root)))) {
        return {Verdict::Inconclusive};
      }
      circuit->data = circuit->root.p;
      circuit->scale *= weight(circuit->root);
    }
  }
  return compare(a, b, comparison);
}

// Reuse the DD layout for program order, routed outputs and idle wires.
static std::optional<VerificationResult>
prepareZX(func::FuncOp func, zx::detail::CircuitWires& wires,
          const VerificationLimits& limits, bool readout) {
  if (!func.getBody().hasOneBlock()) {
    return VerificationResult{Verdict::Unsupported};
  }
  if (limits.maxCallDepth == 0 || limits.maxSteps == 0) {
    return VerificationResult{
        .verdict = Verdict::Inconclusive,
        .diagnostic = limits.maxCallDepth == 0 ? "ZX call-depth limit is zero"
                                               : "ZX step limit is zero",
    };
  }
  const auto tooWide = [] {
    return VerificationResult{
        .verdict = Verdict::Inconclusive,
        .diagnostic = "ZX verification exceeds the qubit limit",
    };
  };
  const auto maxWidth =
      std::min(limits.maxQubits, dd::Package::MAX_POSSIBLE_QUBITS);
  SmallVector<DDWireRoot> roots;
  for (auto arg : func.getArguments()) {
    if (isa<QubitType>(arg.getType())) {
      if (roots.size() == maxWidth) {
        return tooWide();
      }
      wires.positions[arg] = roots.size();
      roots.push_back({arg, 0});
    } else if (!arg.getType().isF64()) {
      return VerificationResult{Verdict::Unsupported};
    }
  }
  for (auto& op : func.front().without_terminator()) {
    if (isa<AllocOp, StaticOp, qtensor::AllocOp>(op)) {
      if (!mqt::isEntryPoint(func)) {
        return VerificationResult{Verdict::Unsupported};
      }
      size_t count = 1;
      if (auto alloc = dyn_cast<qtensor::AllocOp>(op)) {
        auto type = alloc.getResult().getType();
        if (!type.hasStaticShape()) {
          return VerificationResult{Verdict::Unsupported};
        }
        count = static_cast<size_t>(type.getDimSize(0));
      }
      if (count > maxWidth - roots.size()) {
        return tooWide();
      }
      auto root = op.getResult(0);
      wires.positions[root] = roots.size();
      for (size_t i = 0; i < count; ++i) {
        roots.push_back({root, i});
      }
    }
  }
  auto layout = resolveDDWireLayout(func, roots, readout);
  if (failed(layout)) {
    return VerificationResult{Verdict::Unsupported};
  }
  if (layout->inputWires.size() > limits.maxQubits) {
    return tooWide();
  }
  llvm::append_range(
      wires.inputs, ArrayRef(layout->inputWires).take_front(layout->numInputs));
  wires.outputs.resize(layout->outputWires.size());
  for (auto [i, wire] : llvm::enumerate(layout->outputWires)) {
    wires.outputs[wire] = i;
  }
  return std::nullopt;
}

static FailureOr<VerificationResult>
verifyZX(func::FuncOp left, func::FuncOp right,
         const VerificationOptions& options,
         const DenseMap<Value, Value>& leftOrigins,
         const DenseMap<Value, Value>& rightOrigins) {
  zx::detail::CircuitWires a{leftOrigins};
  zx::detail::CircuitWires b{rightOrigins};
  const auto& limits = options.limits;
  const bool readout = options.relation == Relation::TerminalProbabilities;
  for (auto [func, wires] : {std::pair{left, &a}, std::pair{right, &b}}) {
    if (auto error = prepareZX(func, *wires, limits, readout)) {
      return std::move(*error);
    }
  }
  if (a.inputs.size() != b.inputs.size()) {
    right.emitError("different numbers of program inputs");
    return VerificationResult{Verdict::Unsupported};
  }
  // Split the budget evenly so identical circuits round the same prefix.
  // Readout uses each map twice but ignores global phase. Centering a
  // phase change d on ±d/2 halves its norm bound, cancelling that factor.
  // A controlled RX already has eigenphases 0 and ±d/2.
  zx::detail::Lowering visit{
      .limits = limits,
      .maxError = std::nextafter(options.tolerance / 2, 0.),
  };
  if (!options.zeroInputs.empty()) {
    visit.zeroInputs.resize(a.inputs.size());
    if (failed(markZeroInputs(left, options.zeroInputs, visit.zeroInputs))) {
      return failure();
    }
  }
  const auto lower = [&](func::FuncOp func, zx::detail::CircuitWires& wires,
                         SmallVectorImpl<DDReadoutBit>& bits) {
    if (!readout) {
      return visit.lower(func, wires);
    }
    OwningOpRef<zx::DiagramOp> graph;
    auto walk = [&](ReadoutVisitor record) {
      graph = visit.lower(func, wires, record);
      return success(graph.get() != nullptr);
    };
    if (failed(resolveReadout(func, bits, options.observedOutputs, walk))) {
      return OwningOpRef<zx::DiagramOp>{};
    }
    // A restored ancilla always measures zero.
    for (auto& bit : bits) {
      if (const auto* wire = bit.wire(); wire && *wire >= wires.inputs.size()) {
        bit.source = false;
      }
    }
    return graph;
  };
  SmallVector<DDReadoutBit> leftBits, rightBits;
  auto lhs = lower(left, a, leftBits);
  const double leftError = std::exchange(visit.error, 0.);
  auto rhs = lhs ? lower(right, b, rightBits) : nullptr;
  if (!rhs) {
    const auto reason =
        visit.interrupted ? Verdict::Inconclusive : Verdict::Unsupported;
    return VerificationResult{reason};
  }
  if (limits.stop.stop_requested()) {
    return VerificationResult{Verdict::Inconclusive};
  }
  zx::detail::Readout mask;
  const bool differentLabels = readout && !sameLabels(leftBits, rightBits);
  if (readout) {
    if (failed(checkOutputs(left, leftBits, options)) ||
        failed(checkOutputs(right, rightBits, options))) {
      return failure();
    }
    mask.fixed = !options.zeroInputs.empty();
    mask.mismatch = differentLabels;
    if (!mask.mismatch) {
      const auto width = static_cast<unsigned>(a.inputs.size());
      const auto stride = width + 2;
      llvm::IntEqClasses groups(2 * stride);
      // Every data bit takes both values on unrestricted inputs.
      for (const auto& [l, r] : llvm::zip_equal(leftBits, rightBits)) {
        const auto x = bitSource(l, width);
        const auto y = bitSource(r, width);
        if (x >= width && x == y) {
          continue;
        }
        if (!mask.fixed && (x >= width || y >= width)) {
          mask.mismatch = true;
        } else if (addOutcomeLabel(groups, x, stride + y)) {
          mask.wires.emplace_back(x, y);
        }
      }
    }
  }
  const bool hasAncillas = a.hasAncillas() || b.hasAncillas();
  auto remaining = options.maxZXRewrites;
  // The coherent trace deficit is half the squared distance. Extend
  // projected maps to isometries with disjoint leakage spaces. Since the
  // original maps are clean, the same rounding bound applies there.
  const double tolerance = options.tolerance;
  const double total = leftError + visit.error;
  const double rounding = total == 0. ? 0. : std::nextafter(total, tolerance);
  double gap = 0.;
  if (tolerance > 0. && !differentLabels) {
    const double limit = std::nextafter(
        tolerance + rounding, std::numeric_limits<double>::infinity());
    // Each map occurs twice in the unrestricted readout overlap.
    // For fixed inputs compare the distance between stacks of effects.
    gap = mask.fixed ? limit
          : readout  ? std::fma(tolerance, tolerance, rounding)
                     : limit * limit / 2;
    gap = std::nextafter(gap, std::numeric_limits<double>::infinity());
  }
  // ZX stores twice the angle. Allow the remaining error in those units.
  const double phaseSlack = std::nextafter(2 * (tolerance - rounding), 0.);
  auto verdict = zx::detail::verifyOverlap(
      *lhs, *rhs, a.inputs.size(), hasAncillas, remaining,
      readout ? &mask : nullptr, limits.stop, gap, phaseSlack);
  // Neither restricted effects nor a nearby circuit prove exact restoration.
  const bool provedClean = !mask.fixed && rounding == 0. &&
                           (verdict == Verdict::Equivalent ||
                            verdict == Verdict::EquivalentUpToGlobalPhase);
  if (hasAncillas && !provedClean && verdict != Verdict::Unsupported &&
      !limits.stop.stop_requested()) {
    visit.maxError = 0.;
    for (auto [func, layout] : {std::pair{left, &a}, std::pair{right, &b}}) {
      if (!layout->hasAncillas()) {
        continue;
      }
      zx::detail::CircuitWires wires{layout->origins};
      if (auto error = prepareZX(func, wires, limits, readout)) {
        return std::move(*error);
      }
      SmallVector<DDReadoutBit> bits;
      auto map = lower(func, wires, bits);
      if (!map) {
        return VerificationResult{Verdict::Inconclusive};
      }
      OwningOpRef<zx::DiagramOp> copy(map->clone());
      auto clean = zx::detail::verifyOverlap(*map, *copy, a.inputs.size(), true,
                                             remaining, nullptr, limits.stop);
      if (clean == Verdict::NotEquivalent) {
        func.emitError("an ancilla does not return to zero");
        return VerificationResult{Verdict::Unsupported};
      }
      if (clean != Verdict::Equivalent) {
        verdict = Verdict::Inconclusive;
        break;
      }
    }
  }
  if (limits.stop.stop_requested()) {
    return VerificationResult{Verdict::Inconclusive};
  }
  if (verdict == Verdict::Inconclusive && remaining == 0) {
    return VerificationResult{
        .verdict = verdict,
        .diagnostic = "ZX verification exhausted the rewrite budget",
    };
  }
  return VerificationResult{verdict};
}

FailureOr<VerificationResult> verify(func::FuncOp left, func::FuncOp right,
                                     const VerificationOptions& options,
                                     const DDArgumentBindings& leftBindings,
                                     const DDArgumentBindings& rightBindings) {
  if ((options.relation == Relation::Coherent &&
       !options.observedOutputs.empty()) ||
      !left || !right || !std::isfinite(options.tolerance) ||
      options.tolerance < 0. || options.workers == 0 ||
      options.maxZXRewrites < 0) {
    return failure();
  }
  if (options.limits.stop.stop_requested()) {
    return VerificationResult{Verdict::Inconclusive};
  }
  const auto valid = [](ModuleOp moduleOp) {
    if (!moduleOp) {
      return false;
    }
    moduleOp.getContext()->getOrLoadDialect<mqt::MQTDialect>();
    return succeeded(mlir::verify(moduleOp));
  };
  auto lhs = left->getParentOfType<ModuleOp>();
  auto rhs = right->getParentOfType<ModuleOp>();
  if (!valid(lhs) || (lhs != rhs && !valid(rhs))) {
    return failure();
  }
  const auto symbolic = [](func::FuncOp func) {
    const auto name = mqt::MQTDialect::InputNameAttrHelper::getNameStr();
    for (auto [i, type] : llvm::enumerate(func.getArgumentTypes())) {
      if (type.isF64() && func.getArgAttr(i, name)) {
        return true;
      }
    }
    return false;
  };
  const bool unbound = leftBindings.empty() && rightBindings.empty();
  const bool useZX = options.method == Method::ZX ||
                     (options.method == Method::Auto && unbound &&
                      (symbolic(left) || symbolic(right)));
  DenseMap<Value, Value> leftOrigins;
  DenseMap<Value, Value> rightOrigins;
  const auto linear = [useZX](ModuleOp moduleOp,
                              DenseMap<Value, Value>& origins) {
    return succeeded(useZX ? verifyLinearity(moduleOp, origins)
                           : verifyLinearity(moduleOp));
  };
  if (!linear(lhs, leftOrigins) || (lhs != rhs && !linear(rhs, rightOrigins))) {
    return failure();
  }
  if (options.method == Method::Simulation &&
      options.relation == Relation::TerminalProbabilities) {
    return VerificationResult{
        .verdict = Verdict::Unsupported,
        .diagnostic = "simulation requires coherent verification",
    };
  }
  if (useZX) {
    if (options.limits.stop.stop_requested()) {
      return VerificationResult{Verdict::Inconclusive};
    }
    if (!unbound) {
      return VerificationResult{
          .verdict = Verdict::Unsupported,
          .diagnostic = "ZX requires unbound inputs",
      };
    }
    return verifyZX(left, right, options, leftOrigins,
                    lhs == rhs ? leftOrigins : rightOrigins);
  }
  Comparison comparison{options, {}, {}};
  auto workers = workerBudget().reserve(1, 0, options.limits.stop);
  if (workers == 0) {
    return VerificationResult{Verdict::Inconclusive};
  }
  const auto release =
      llvm::scope_exit([&] { workerBudget().release(workers); });
  if (options.limits.stop.stop_requested()) {
    return VerificationResult{Verdict::Inconclusive};
  }
  auto package = dd::Package::create(0, {.exactMatrixWeights = true});
  if (!package) {
    left.emitError(llvm::toString(package.takeError()));
    return VerificationResult{Verdict::Inconclusive};
  }
  Checker checker{std::move(*package)};
  auto& a = checker.left;
  auto& b = checker.right;
  if (failed(comparison.prepare(a, left, leftBindings)) ||
      failed(comparison.prepare(b, right, rightBindings))) {
    return comparison.unfinished;
  }
  if (options.relation == Relation::TerminalProbabilities) {
    return compareReadout(a, b, comparison, right);
  }
  const bool useMiter = !a.pending.empty() && !b.pending.empty() &&
                        comparison.uncertainty <= comparison.budget();
  if (options.method == Method::Alternating ||
      (options.method == Method::Auto && useMiter)) {
    cancelSuffix(a, b);
  }
  if (options.method != Method::Auto) {
    return run(checker, options.method, comparison);
  }
  if (!useMiter) {
    // Replaying both sides needs no adjoints. A projected side has
    // already spent part of the guard on compression.
    if (!a.pending.empty() && !b.pending.empty()) {
      comparison.uncertainty = 0.;
    }
    return run(checker, Method::Construction, comparison);
  }
  // Reserve a second worker only if enough gates survive cancellation.
  const auto width = checker.package->qubits();
  if (options.workers > 1 && width >= 7 &&
      (comparison.zero.any() || options.maxSimulationSamples != 0) &&
      a.gates.size() + b.gates.size() >= MIN_PARALLEL_GATES) {
    workers = workerBudget().reserve(2, workers);
  }
  if (workers == 1) {
    return run(checker, Method::Alternating, comparison);
  }
  auto copy = dd::Package::create(width, {.exactMatrixWeights = true});
  if (!copy) {
    left.emitError(llvm::toString(copy.takeError()));
    return VerificationResult{Verdict::Inconclusive};
  }
  Checker helper{std::move(*copy)};
  // Limit the two workers' combined storage only when both will run.
  checker.package->compactMatrixCache(dd::Package::MatrixCache::Multiplication);
  helper.package->compactMatrixCache(dd::Package::MatrixCache::Addition);
  // Copy only the surviving gates. Product witnesses must still start at
  // the original inputs, so keep any common prefix for the helper.
  {
    MatrixCopy transfer{*helper.package, options.limits.stop};
    if (failed(transfer.copyGates(a, helper.left, comparison.zero)) ||
        failed(transfer.copyGates(b, helper.right, comparison.zero))) {
      return VerificationResult{Verdict::Inconclusive};
    }
  }
  std::stop_source stop;
  std::stop_callback forward(options.limits.stop, [&] { stop.request_stop(); });
  auto local = options;
  local.limits.stop = stop.get_token();
  const auto decisive = [](const VerificationResult& result) {
    return result.verdict != Verdict::Inconclusive &&
           result.verdict != Verdict::Unsupported;
  };
  const auto check = [&](Checker& worker, Method method) {
    Comparison state{local, comparison.inputs, comparison.zero};
    state.uncertainty = comparison.uncertainty;
    VerificationResult result{Verdict::Inconclusive};
    // Reuse the fused probe gates if we need both projected maps.
    if (method == Method::Construction) {
      result = simulate(worker.left, worker.right, state, true);
      // Keep the bound for a discarded suffix, drop probe compression error.
      state.uncertainty = comparison.uncertainty;
    }
    if (!decisive(result) && !stop.stop_requested()) {
      result = run(worker, method, state);
    }
    if (decisive(result)) {
      stop.request_stop();
    }
    return result;
  };
  // With fixed inputs, construction only needs the selected columns.
  const auto second =
      comparison.zero.any() ? Method::Construction : Method::Simulation;
  auto task =
      std::async(std::launch::async, [&] { return check(helper, second); });
  auto result = check(checker, Method::Alternating);
  auto other = task.get();
  if (decisive(other)) {
    if (!decisive(result)) {
      return other;
    }
    if (other.verdict != result.verdict) {
      return VerificationResult{Verdict::Inconclusive};
    }
  }
  return result;
}

} // namespace mlir::qco
