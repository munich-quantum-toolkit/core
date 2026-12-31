/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/ZX/Verification/Verification.h"

#include "mqt/Dialect/QCO/Utils/VerificationTypes.h"
#include "mqt/Dialect/ZX/IR/Phase.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"
#include "mqt/Dialect/ZX/Transforms/Simplify.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <optional>
#include <stop_token>
#include <utility>

namespace mlir::zx {
using qco::VerificationVerdict;

static bool sameParameters(ArrayAttr a, ArrayAttr b) {
  if (a == b || (a.empty() && b.empty())) {
    return true;
  }
  auto ids = a.getAsValueRange<StringAttr>();
  llvm::SmallDenseSet<StringRef> names(ids.begin(), ids.end());
  return names.size() == b.size() &&
         llvm::all_of(b.getAsValueRange<StringAttr>(),
                      [&](StringRef id) { return names.contains(id); });
}

namespace {
struct Endpoint {
  Value node;
  bool hadamard = false;
};
} // namespace

// Every boundary has exactly one incident edge, in either orientation.
static std::pair<EdgeOp, Value> incident(Value port) {
  auto& use = *port.use_begin();
  auto edge = cast<EdgeOp>(use.getOwner());
  return {edge, edge->getOperand(1U - use.getOperandNumber())};
}

static Angle scalarAngle(DiagramOp diagram) {
  return {diagram.getScalarCoefficients(), diagram.getScalarRadianOffsetAttr()};
}

// Append the conjugated left graph to the right graph, forming L†R.
// Real, symmetric edge tensors are unchanged by the adjoint.
static LogicalResult appendAdjoint(DiagramOp left, DiagramOp right,
                                   size_t width) {
  int64_t power = 0;
  AngleSum scalar;
  if (llvm::AddOverflow(left.getSqrt2Power(), right.getSqrt2Power(), power) !=
          0 ||
      failed(scalar.add(scalarAngle(right))) ||
      failed(scalar.add(scalarAngle(left), -1))) {
    return failure();
  }
  ImplicitLocOpBuilder builder(right.getLoc(), right.getContext());
  auto phase = scalar.get(builder);
  right.setScalarCoefficientsAttr(phase.terms);
  right.setScalarRadianOffsetAttr(phase.radians);
  right.setScalarPiEighths(
      (right.getScalarPiEighths() % 16 - left.getScalarPiEighths() % 16) % 16);
  right.setSqrt2Power(power);

  auto& body = right.getBody();
  if (body.empty()) {
    builder.createBlock(&body);
  }
  builder.setInsertionPointToEnd(&body.front());
  auto node = NodeType::get(right.getContext());
  // Splice the wires directly. A pair of connected outputs needs one
  // summation index in case joining the diagrams closes a loop.
  SmallVector<Endpoint> outputs(width);
  for (auto out : llvm::make_early_inc_range(body.getOps<OutputOp>())) {
    auto [edge, end] = incident(out.getNode());
    if (end.getDefiningOp<OutputOp>()) {
      auto junction =
          ZSpiderOp::create(builder, node, int64_t{0},
                            builder.getDictionaryAttr({}), Attribute{});
      out.getNode().replaceAllUsesWith(junction.getNode());
      outputs[out.getIndex()] = {junction.getNode()};
    } else {
      outputs[out.getIndex()] = {end, edge.getHadamard()};
      edge.erase();
    }
    out.erase();
  }

  DenseMap<Value, Value> spiders;
  auto& source = left.getBody();
  for (auto spider : source.getOps<ZSpiderOp>()) {
    AngleSum negative;
    const Angle original{
        spider.getCoefficients(),
        spider.getRadianOffsetAttr(),
    };
    if (failed(negative.add(original, -1))) {
      return failure();
    }
    auto angle = negative.get(builder);
    auto adjoint = ZSpiderOp::create(builder, node,
                                     -(spider.getPiEighths() % PHASE_PERIOD),
                                     angle.terms, angle.radians);
    spiders[spider.getNode()] = adjoint.getNode();
  }
  // Only spiders can have multiple uses. Create each new output when
  // visiting its unique edge, even if the edge precedes the input.
  auto endpoint = [&](Value value) -> Endpoint {
    if (auto out = value.getDefiningOp<OutputOp>()) {
      return outputs[out.getIndex()];
    }
    if (auto in = value.getDefiningOp<InputOp>()) {
      return {OutputOp::create(builder, node, in.getIndex()).getNode()};
    }
    return {spiders.at(value)};
  };
  for (auto edge : source.getOps<EdgeOp>()) {
    auto a = endpoint(edge.getLhs());
    auto b = endpoint(edge.getRhs());
    EdgeOp::create(builder, a.node, b.node,
                   edge.getHadamard() != (a.hadamard != b.hadamard));
  }
  return success();
}

// A contraction on k wires is a unit scalar identity iff |tr(U)| = 2^k.
// Pair ports by index. Direct identity wires cancel against normalization.
static void closeTrace(DiagramOp miter, size_t width) {
  auto& body = miter.getBody();
  SmallVector<OutputOp> outputs(width);
  for (auto out : body.getOps<OutputOp>()) {
    outputs[out.getIndex()] = out;
  }
  for (auto in : llvm::make_early_inc_range(body.getOps<InputOp>())) {
    auto out = outputs[in.getIndex()];
    auto [a, end] = incident(in.getNode());
    if (end != out.getNode()) {
      auto b = incident(out.getNode()).first;
      out.getNode().replaceAllUsesWith(end);
      b.setHadamard(a.getHadamard() != b.getHadamard());
    }
    a.erase();
    out.erase();
    in.erase();
  }
}

// Each spider contributes at most 2 to the sum, each H edge 1/√2.
// Saturation for all bindings would require no relative phases or
// interactions, leaving the graph empty after simplification.
static bool traceTooSmall(DiagramOp miter, int64_t target, double minGap) {
  if (minGap >= 0.25) {
    return false;
  }
  if (miter.getBody().getOps().empty()) {
    return miter.getSqrt2Power() < target;
  }
  auto spiders = miter.getBody().getOps<ZSpiderOp>();
  const auto count = static_cast<int64_t>(llvm::range_size(spiders));
  target -= 2 * count;
  for (auto edge : miter.getBody().getOps<EdgeOp>()) {
    if (!edge.getHadamard()) {
      return false; // Phase overflow prevented fusion.
    }
    ++target;
  }
  const auto power = miter.getSqrt2Power();
  if (power < target || (power == target && minGap == 0.)) {
    return true;
  }
  if (power == target) {
    // Summing the endpoints of any H interaction saves a factor of √2.
    if (!miter.getBody().getOps<EdgeOp>().empty()) {
      return true;
    }
    // An isolated spider contributes |cos(phase/2)|. A free phase can
    // reach π. Use the fourth-order Taylor bound on cos(x/2) for 0 <= x <= π.
    return llvm::any_of(spiders, [minGap](ZSpiderOp z) {
      if (!z.getCoefficients().empty()) {
        return true;
      }
      double offset = 0.;
      if (auto attr = z.getRadianOffsetAttr()) {
        auto literal = dyn_cast<FloatAttr>(attr);
        if (!literal) {
          return false;
        }
        offset = literal.getValueAsDouble() / 2;
      }
      constexpr double pi = std::numbers::pi;
      const double phase =
          offset +
          static_cast<double>(z.getPiEighths() % PHASE_PERIOD) * (pi / 8);
      // Allow for rounding the sum, the π constant and the period.
      const double x = std::abs(std::remainder(phase, 2 * pi)) -
                       (std::abs(offset) + 1.) * 0x1p-48;
      return x > 0. && x * x * (48. - x * x) / 384. > minGap;
    });
  }

  if (power > target + count / 2) {
    return false; // Each selected spider needs a distinct outside bit.
  }

  // Reserve a fresh neighbor per selected spider. The triangular cut
  // makes the outside parities uniform, so summing the selected bits
  // saves a factor of √2 each by Parseval. Non-Clifford phases make
  // the bound strict for some binding (see the ZX verification docs).
  llvm::SmallDenseSet<Value> seen;
  llvm::SmallDenseSet<Value> reserved;
  double cutGap = 0.125;
  for (auto z : spiders) {
    auto node = z.getNode();
    if (reserved.contains(node) ||
        (!z.getRadianOffsetAttr() && z.getCoefficients().empty() &&
         z.getPiEighths() % (PI_PHASE / 2) == 0)) {
      continue;
    }
    Value pivot;
    for (auto& use : node.getUses()) {
      auto bit = use.getOwner()->getOperand(1U - use.getOperandNumber());
      if (seen.insert(bit).second && !pivot) {
        pivot = bit;
      }
    }
    if (pivot) {
      seen.insert(node);
      reserved.insert(pivot);
      // The all-bit autocorrelation gives a quantitative deficit when
      // every selected phase is free or an exact non-Clifford eighth.
      if (z.getCoefficients().empty()) {
        cutGap *= z.getRadianOffsetAttr() ? 0. : 1. / 16;
      } else {
        cutGap *= 0.25;
      }
      ++target;
      if (target > power ||
          (target == power && (minGap == 0. || cutGap > minGap))) {
        return true;
      }
    }
  }
  return false;
}

// Keep one solution and a basis for its allowed changes. A parity
// constraint removes one direction unless the parity is already fixed.
static bool constrainParity(uint64_t neighbors, bool negative, uint64_t& state,
                            SmallVectorImpl<uint64_t>& flips) {
  const auto odd = [&](uint64_t bits) {
    return std::popcount(bits & neighbors) % 2 != 0;
  };
  const bool mismatch = odd(state) != negative;
  auto* pivot = llvm::find_if(flips, odd);
  if (pivot == flips.end()) {
    return !mismatch;
  }
  const auto mask = *pivot;
  flips.erase(pivot);
  if (mismatch) {
    state ^= mask;
  }
  for (auto& flip : flips) {
    if (odd(flip)) {
      flip ^= mask;
    }
  }
  return true;
}

// Sum a small closed graph after eliminating independent Pauli spiders.
// Each of them gives twice the indicator of one parity constraint.
static VerificationVerdict parityTrace(DiagramOp trace, int64_t target,
                                       int64_t& remaining,
                                       const std::stop_token& stop,
                                       double minGap) {
  using enum VerificationVerdict;
  struct Label {
    ZSpiderOp spider;
    int64_t phase;
    uint64_t neighbors = 0;
  };
  auto& body = trace.getBody();
  // An isolated pi spider makes the whole trace zero, regardless of width.
  if (llvm::any_of(body.getOps<ZSpiderOp>(), [](ZSpiderOp z) {
        return z.getNode().use_empty() && !z.getRadianOffsetAttr() &&
               z.getCoefficients().empty() &&
               llvm::mod(z.getPiEighths(), PHASE_PERIOD) == PI_PHASE;
      })) {
    return NotEquivalent;
  }
  SmallVector<Label, 32> labels;
  llvm::SmallDenseMap<Value, unsigned, 32> index;
  for (auto z : body.getOps<ZSpiderOp>()) {
    if (labels.size() == 64) {
      return Inconclusive;
    }
    index.try_emplace(z.getNode(), index.size());
    labels.push_back({z, z.getPiEighths() % PHASE_PERIOD});
  }
  for (auto e : body.getOps<EdgeOp>()) {
    if (!e.getHadamard() || e.getLhs() == e.getRhs()) {
      return Inconclusive;
    }
    const auto i = index.at(e.getLhs());
    const auto j = index.at(e.getRhs());
    labels[i].neighbors ^= uint64_t{1} << j;
    labels[j].neighbors ^= uint64_t{1} << i;
    ++target; // H contributes 1/√2 as well as a sign.
  }

  uint64_t variable = 0;
  bool fixedOffset = false;
  uint64_t constantNeighbors = 0;
  uint64_t eliminated = 0;
  SmallVector<uint64_t, 32> flips;
  for (auto [i, label] : llvm::enumerate(labels)) {
    const auto bit = uint64_t{1} << i;
    if (label.spider.getRadianOffsetAttr() ||
        !label.spider.getCoefficients().empty()) {
      variable |= bit;
      fixedOffset |= label.spider.getCoefficients().empty();
    } else if (label.phase % PI_PHASE == 0 &&
               (label.neighbors & eliminated) == 0) {
      eliminated |= bit;
      continue;
    } else {
      constantNeighbors |= label.neighbors;
    }
    flips.push_back(bit);
  }
  if (eliminated == 0 && !labels.empty()) {
    // At either extreme frequency the variable bits are fixed. Independent
    // non-Pauli bits contribute nonzero factors, so both extrema survive.
    if (variable == 0 || (constantNeighbors & ~variable) != 0) {
      return Inconclusive;
    }
    if (minGap == 0.) {
      return NotEquivalent;
    }
    // A fixed radian offset alone is not a free frequency. Each constant
    // factor at either extreme has magnitude at least 2 sin(π/16) > 1/4.
    if (fixedOffset) {
      return Inconclusive;
    }
    const auto constants =
        static_cast<int64_t>(labels.size()) - std::popcount(variable);
    const auto exponent = trace.getSqrt2Power() - target - 4 * constants;
    const double gap = exponent < std::numeric_limits<double>::min_exponent
                           ? 0.
                           : std::ldexp(0.5, static_cast<int>(exponent));
    return gap > minGap ? NotEquivalent : Inconclusive;
  }
  uint64_t state = 0;
  for (; eliminated != 0; eliminated &= eliminated - 1) {
    auto& label = labels[static_cast<unsigned>(std::countr_zero(eliminated))];
    if (!constrainParity(label.neighbors, label.phase != 0, state, flips)) {
      return NotEquivalent;
    }
    target -= 2;
  }
  // Limit exponential work to 4096 assignments, independent of circuit width.
  if (flips.size() > 12 || std::cmp_less(remaining, 1U << flips.size())) {
    return Inconclusive;
  }
  const auto size = 1U << flips.size();
  remaining -= size;
  // Gray order changes one independent direction per step.
  llvm::SmallDenseMap<std::pair<uint64_t, int64_t>, int> paths;
  for (unsigned j = 0; j < size; ++j) {
    if (stop.stop_requested()) {
      return Inconclusive;
    }
    if (j != 0) {
      state ^= flips[static_cast<unsigned>(std::countr_zero(j))];
    }
    int64_t phase = 0;
    for (auto bits = state; bits != 0;) {
      auto& label = labels[static_cast<unsigned>(std::countr_zero(bits))];
      bits &= bits - 1;
      phase += label.phase + PI_PHASE * std::popcount(label.neighbors & bits);
    }
    phase = llvm::mod(phase, PHASE_PERIOD);
    paths[{state & variable, phase % PI_PHASE}] += phase < PI_PHASE ? 1 : -1;
  }

  // Different paths can still cancel once we sum their exact angles.
  Builder builder(trace.getContext());
  using Offset = std::pair<int64_t, Attribute>;
  llvm::SmallDenseMap<std::pair<DictionaryAttr, Offset>, int> counts;
  for (auto& [path, count] : paths) {
    if (count == 0) {
      continue;
    }
    AngleSum angle;
    for (auto bits = path.first; bits != 0; bits &= bits - 1) {
      auto z = labels[static_cast<unsigned>(std::countr_zero(bits))].spider;
      // Bound the size of the affine expressions materialized below.
      auto terms = z.getCoefficients();
      if (std::cmp_greater(terms.size(), remaining) || stop.stop_requested() ||
          failed(angle.add({terms, z.getRadianOffsetAttr()}))) {
        return Inconclusive;
      }
      remaining -= static_cast<int64_t>(terms.size());
    }
    auto a = angle.get(builder);
    counts[{a.terms, {path.second, a.radians}}] += count;
  }

  // The surviving terms need a common offset for the monomial test.
  auto terms = llvm::make_filter_range(
      counts, [](const auto& e) { return e.second != 0; });
  if (!llvm::all_equal(llvm::map_range(
          terms, [](const auto& entry) { return entry.first.second; }))) {
    return Inconclusive;
  }
  // Parseval gives the mean squared normalized trace over all bindings.
  // At most 4096 paths contribute, so their squared counts sum to at most 2^24
  // and a smaller exponent already puts the mean at or below 1/2.
  double sum = 0.;
  for (const auto& entry : terms) {
    sum += entry.second * entry.second;
  }
  const auto exponent = trace.getSqrt2Power() - target;
  if (exponent < -24 || sum == 0.) {
    return NotEquivalent;
  }
  if (exponent > 0) {
    return Inconclusive;
  }
  const double mean = std::ldexp(sum, static_cast<int>(exponent));
  if (mean != 1.) {
    return (1. - mean) / 2 > minGap ? NotEquivalent : Inconclusive;
  }
  // Constant unit magnitude requires a single frequency.
  if (!llvm::hasSingleElement(terms)) {
    return Inconclusive;
  }
  const auto& [key, count] = *terms.begin();
  auto [pi, radians] = key.second;
  AngleSum scalar;
  if (failed(scalar.add(scalarAngle(trace))) ||
      failed(scalar.add({key.first, radians}))) {
    return Inconclusive;
  }
  pi += trace.getScalarPiEighths() % PHASE_PERIOD + (count < 0 ? PI_PHASE : 0);
  return scalar.empty() && pi % PHASE_PERIOD == 0 ? Equivalent
                                                  : EquivalentUpToGlobalPhase;
}

// One strict trace bound refutes a universal claim.
static bool refuteAtBinding(ArrayRef<DiagramOp> traces,
                            std::optional<int64_t> target, int64_t& remaining,
                            const std::stop_token& stop,
                            function_ref<double(int64_t)> minGap) {
  auto first = traces.front();
  if (first.getSignature().empty()) {
    return false;
  }
  uint64_t mask = 0;
  for (auto trace : traces) {
    for (auto spider : trace.getBody().getOps<ZSpiderOp>()) {
      for (auto term : spider.getCoefficients()) {
        mask |= cast<IntegerAttr>(term.getValue()).getValue().getZExtValue();
      }
    }
  }
  if (mask == 0) {
    return false;
  }
  // If every coefficient is divisible by eight, π and π/2 coincide.
  // Keep the old phases and use the duplicate trials for finer angles.
  const auto shift =
      static_cast<unsigned>(std::max(0, std::countr_zero(mask) - 2));
  for (int64_t quarters : {4, 2, 1}) {
    auto power = target;
    for (auto trace : traces) {
      if (remaining == 0 || stop.stop_requested()) {
        return false;
      }
      auto empty = DictionaryAttr::get(trace.getContext());
      OwningOpRef<DiagramOp> sample(trace.clone());
      // Global phase drops out of the magnitude. Keep exact radian offsets.
      sample->setScalarCoefficientsAttr(empty);
      for (auto spider : sample->getBody().getOps<ZSpiderOp>()) {
        auto phase = spider.getPiEighths() % PHASE_PERIOD;
        for (auto term : spider.getCoefficients()) {
          const auto coefficient = cast<IntegerAttr>(term.getValue())
                                       .getValue()
                                       .ashr(shift)
                                       .getSExtValue();
          phase =
              (phase + quarters * (coefficient % PHASE_PERIOD)) % PHASE_PERIOD;
        }
        spider.setPiEighths(phase);
        spider.setCoefficientsAttr(empty);
      }
      if (failed(detail::simplifyWithBudget(*sample, remaining, stop))) {
        return false;
      }
      if (sample->getBody().getOps().empty() && !target) {
        if (power && *power != sample->getSqrt2Power() &&
            minGap(std::max(*power, sample->getSqrt2Power())) < 0.25) {
          return true;
        }
        power = sample->getSqrt2Power();
      } else if (power && traceTooSmall(*sample, *power, minGap(*power))) {
        return true;
      }
    }
  }
  return false;
}

static VerificationVerdict
classify(DiagramOp miter, size_t width, int64_t& remaining,
         const std::stop_token& stop, double minGap = 0.,
         function_ref<VerificationVerdict(int64_t)> residual = {}) {
  using enum VerificationVerdict;
  auto& body = miter.getBody();
  size_t indirect = 0;
  for (auto in : body.getOps<InputOp>()) {
    auto [edge, end] = incident(in.getNode());
    auto out = end.getDefiningOp<OutputOp>();
    if (end.getDefiningOp<ZSpiderOp>()) {
      ++indirect;
    } else if (!out || edge.getHadamard() || out.getIndex() != in.getIndex()) {
      return NotEquivalent;
    }
  }

  // A scalar identity has full rank, so no two inputs or outputs can
  // share a spider. At equality each spider carries one of each.
  int64_t target = 0;
  if ((minGap > 0. && indirect != 0) ||
      indirect != llvm::range_size(body.getOps<ZSpiderOp>())) {
    closeTrace(miter, width);
    if (failed(detail::simplifyWithBudget(miter, remaining, stop))) {
      return Inconclusive;
    }
    target = 2 * static_cast<int64_t>(indirect);
    if (!body.getOps().empty()) {
      return residual ? residual(target) : Inconclusive;
    }
  } else if (indirect != 0) {
    // Up to local Hadamards and a permutation this is a diagonal phase.
    // Each remaining spider has a nonzero phase or a distinct CZ interaction.
    return NotEquivalent;
  }
  if (miter.getSqrt2Power() < target) {
    return NotEquivalent;
  }
  if (miter.getSqrt2Power() != target) {
    return Inconclusive;
  }
  return miter.getScalarPiEighths() % 16 == 0 &&
                 miter.getScalarCoefficients().empty() &&
                 !miter.getScalarRadianOffsetAttr()
             ? Equivalent
             : EquivalentUpToGlobalPhase;
}

static Value attach(ImplicitLocOpBuilder& builder, Value port) {
  auto z = ZSpiderOp::create(builder, port.getType(), int64_t{0},
                             builder.getDictionaryAttr({}), Attribute{})
               .getNode();
  port.replaceAllUsesWith(z);
  EdgeOp::create(builder, port, z, false);
  return z;
}

// Keep one open bit per outcome label in the contraction A† Π_y A.
// Its other indices are the row and column of the effect on the free inputs.
static OwningOpRef<DiagramOp> effects(DiagramOp map, size_t width,
                                      const detail::Readout& readout, bool left,
                                      int64_t& remaining,
                                      const std::stop_token& stop) {
  OwningOpRef<DiagramOp> result(map.clone());
  auto& body = result->getBody();
  ImplicitLocOpBuilder builder(map.getLoc(), map.getContext());
  builder.setInsertionPointToEnd(&body.front());
  auto node = NodeType::get(map.getContext());
  SmallVector<Value> outputs(width);
  for (auto out : body.getOps<OutputOp>()) {
    outputs[out.getIndex()] = out.getNode();
  }
  const auto freeInputs = llvm::range_size(body.getOps<InputOp>());
  auto next = freeInputs;
  for (auto [a, b] : readout.wires) {
    auto wire = left ? a : b;
    auto label = InputOp::create(builder, node, next++).getNode();
    if (wire < width) {
      auto z = attach(builder, outputs[wire]);
      EdgeOp::create(builder, label, z, false);
    } else {
      // H applied to (|0> ± |1>)/√2 supplies the constant bit.
      auto z = ZSpiderOp::create(builder, node, wire == width ? 0 : PI_PHASE,
                                 builder.getDictionaryAttr({}), Attribute{});
      EdgeOp::create(builder, label, z.getNode(), true);
      result->setSqrt2Power(result->getSqrt2Power() - 1);
    }
  }
  if (failed(appendAdjoint(map, *result, width))) {
    return {};
  }
  // Flatten the stack to a vector so its inner product joins all indices.
  for (auto in : llvm::make_early_inc_range(body.getOps<InputOp>())) {
    auto out = OutputOp::create(builder, node, freeInputs + in.getIndex());
    in.getNode().replaceAllUsesWith(out.getNode());
    in.erase();
  }
  if (failed(detail::simplifyWithBudget(*result, remaining, stop))) {
    return {};
  }
  return result;
}

static bool sameAngle(Angle a, int64_t leftPi, Angle b, int64_t rightPi,
                      double& slack) {
  const auto eighths =
      (leftPi % PHASE_PERIOD - rightPi % PHASE_PERIOD) % PHASE_PERIOD;
  if (a.terms == b.terms || (a.terms.empty() && b.terms.empty())) {
    if (a.radians == b.radians) {
      return eighths == 0;
    }
    auto x = dyn_cast_if_present<FloatAttr>(a.radians);
    auto y = dyn_cast_if_present<FloatAttr>(b.radians);
    if (x && y && x.getValue().bitwiseIsEqual(y.getValue())) {
      return eighths == 0;
    }
  }
  AngleSum difference;
  if (failed(difference.add(a)) || failed(difference.add(b, -1))) {
    return false;
  }
  if (difference.empty()) {
    return eighths == 0;
  }
  // Only original circuit diagrams get a positive allowance. A literal
  // offset comes from a wire phase or a parity gadget, so changing it by
  // d changes the map or its readout by at most |d|/2.
  if (slack <= 0. || !a.radians || !b.radians) {
    return false;
  }
  slack = std::nextafter(slack - difference.magnitudeBound(eighths),
                         -std::numeric_limits<double>::infinity());
  return slack >= 0.;
}

// Matching vertices and edges in order suffices. Other orderings fall
// through to the overlap proof.
static bool sameGraph(DiagramOp a, DiagramOp b, double& slack) {
  DenseMap<Value, Value> vertices;
  const auto match = [&](ZSpiderOp x, ZSpiderOp y) {
    vertices[x.getNode()] = y.getNode();
    return sameAngle({x.getCoefficients(), x.getRadianOffsetAttr()},
                     x.getPiEighths(),
                     {y.getCoefficients(), y.getRadianOffsetAttr()},
                     y.getPiEighths(), slack);
  };
  if (!llvm::equal(a.getBody().getOps<ZSpiderOp>(),
                   b.getBody().getOps<ZSpiderOp>(), match)) {
    return false;
  }
  const auto same = [&](Value x, Value y) {
    if (auto in = x.getDefiningOp<InputOp>()) {
      auto other = y.getDefiningOp<InputOp>();
      return other && in.getIndex() == other.getIndex();
    }
    if (auto out = x.getDefiningOp<OutputOp>()) {
      auto other = y.getDefiningOp<OutputOp>();
      return other && out.getIndex() == other.getIndex();
    }
    return vertices.lookup(x) == y;
  };
  return llvm::equal(a.getBody().getOps<EdgeOp>(), b.getBody().getOps<EdgeOp>(),
                     [&](EdgeOp x, EdgeOp y) {
                       return x.getHadamard() == y.getHadamard() &&
                              same(x.getLhs(), y.getLhs()) &&
                              same(x.getRhs(), y.getRhs());
                     });
}

static VerificationVerdict compareEffects(DiagramOp left, DiagramOp right,
                                          size_t width,
                                          const detail::Readout& readout,
                                          double distance, int64_t& remaining,
                                          const std::stop_token& stop) {
  using enum VerificationVerdict;
  auto a = effects(left, width, readout, true, remaining, stop);
  auto b = a && !stop.stop_requested()
               ? effects(right, width, readout, false, remaining, stop)
               : nullptr;
  if (!b) {
    return Inconclusive;
  }
  double exact = 0.;
  // The effects are positive, so a phase cannot distinguish them.
  if (a->getSqrt2Power() == b->getSqrt2Power() && sameGraph(*a, *b, exact)) {
    return Equivalent;
  }
  // The two squared norms and the inner product are real and nonnegative.
  // They agree exactly when the two vectors coincide.
  const auto size = llvm::range_size(a->getBody().getOps<OutputOp>());
  // For a known Gram entry p and relative spread g, Cauchy-Schwarz
  // gives distance >= g sqrt(p/d) / (2 sqrt(2)). Round the required
  // factor up to a power of two. The stack has two indices per free bit.
  const auto twiceFree = static_cast<int64_t>(size - readout.wires.size());
  const auto minGap = [distance, twiceFree](int64_t power) {
    const auto shift = (twiceFree - power + 3) / 4;
    return std::ldexp(distance, 2 + static_cast<int>(shift));
  };
  std::optional<int64_t> power;
  OwningOpRef<DiagramOp> leftNorm(a->clone()), rightNorm(b->clone());
  SmallVector<DiagramOp, 3> residual;
  for (auto [x, scalar] : {
           std::pair{*a, *leftNorm},
           std::pair{*b, *rightNorm},
           std::pair{*a, *b},
       }) {
    if (stop.stop_requested() || failed(appendAdjoint(x, scalar, size)) ||
        failed(detail::simplifyWithBudget(scalar, remaining, stop))) {
      return Inconclusive;
    }
    if (!scalar.getBody().getOps().empty()) {
      residual.push_back(scalar);
    } else if (power && *power != scalar.getSqrt2Power()) {
      return minGap(std::max(*power, scalar.getSqrt2Power())) < 0.25
                 ? NotEquivalent
                 : Inconclusive;
    } else {
      power = scalar.getSqrt2Power();
    }
  }
  if (residual.empty()) {
    return Equivalent;
  }
  if ((power && llvm::any_of(residual,
                             [&](DiagramOp op) {
                               return traceTooSmall(op, *power, minGap(*power));
                             })) ||
      refuteAtBinding(residual, power, remaining, stop, minGap)) {
    return NotEquivalent;
  }
  return Inconclusive;
}

// A plain edge or a shared Z spider already equates two basis bits.
// Only constrain the other pairs and copy the graph if needed.
static OwningOpRef<DiagramOp> maskReadout(DiagramOp map, size_t width,
                                          const detail::Readout& readout,
                                          bool hasAncillas) {
  auto& body = map.getBody();
  SmallVector<Value> inputs(width), outputs(width);
  for (auto in : body.getOps<InputOp>()) {
    inputs[in.getIndex()] = in.getNode();
  }
  for (auto out : body.getOps<OutputOp>()) {
    outputs[out.getIndex()] = out.getNode();
  }
  ImplicitLocOpBuilder builder(map.getLoc(), map.getContext());
  builder.setInsertionPointToEnd(&body.front());
  OwningOpRef<DiagramOp> original;
  for (auto [a, b] : readout.wires) {
    auto [x, u] = incident(outputs[a]);
    auto [y, v] = incident(inputs[b]);
    if (!x.getHadamard() && !y.getHadamard() && (x == y || u == v)) {
      continue;
    }
    if (!original) {
      original = map.clone();
    }
    auto out = attach(builder, outputs[a]);
    EdgeOp::create(builder, out, attach(builder, inputs[b]), false);
  }
  if (!original && hasAncillas) {
    original = map.clone();
  }
  return original;
}

VerificationVerdict detail::verifyOverlap(DiagramOp left, DiagramOp right,
                                          size_t width, bool hasAncillas,
                                          int64_t& remaining,
                                          const Readout* readout,
                                          const std::stop_token& stop,
                                          double minGap, double phaseSlack) {
  using enum VerificationVerdict;
  if (!sameParameters(left.getSignature(), right.getSignature())) {
    left.emitError("ZX verification requires matching parameter IDs");
    return Unsupported;
  }
  // An integer exponent shortfall saves at least 1 - 1/√2. Use a
  // conservative cutoff for structural rejections throughout the proof.
  const auto reject = minGap < 0.25 ? NotEquivalent : Inconclusive;
  if (readout != nullptr) {
    if (readout->mismatch) {
      return reject;
    }
    if (readout->wires.empty() && (!hasAncillas || readout->fixed)) {
      return Equivalent;
    }
  }
  const bool aligned =
      readout == nullptr || llvm::all_of(readout->wires, [](const auto& pair) {
        return pair.first == pair.second;
      });
  // Even identical maps can fail to return an ancilla to zero.
  if (!hasAncillas && aligned &&
      left.getSqrt2Power() == right.getSqrt2Power() &&
      sameGraph(left, right, phaseSlack)) {
    if (readout != nullptr ||
        sameAngle(scalarAngle(left), left.getScalarPiEighths(),
                  scalarAngle(right), right.getScalarPiEighths(), phaseSlack)) {
      return Equivalent;
    }
    return EquivalentUpToGlobalPhase;
  }
  if (readout != nullptr && readout->fixed) {
    return compareEffects(left, right, width, *readout, minGap, remaining,
                          stop);
  }
  const auto compose = [&](DiagramOp adjoint) {
    return succeeded(appendAdjoint(adjoint, right, width)) &&
           succeeded(detail::simplifyWithBudget(right, remaining, stop));
  };
  if (!compose(left)) {
    return Inconclusive;
  }
  OwningOpRef<DiagramOp> original;
  if (readout != nullptr) {
    // M = (R L†)^T. The overlap with its mask is the squared Frobenius
    // norm inside equal-outcome blocks. It reaches 2^width exactly when
    // both maps are clean and all joint effects agree.
    original = maskReadout(right, width, *readout, hasAncillas);
    if (!original) {
      return Equivalent;
    }
    if (!compose(*original)) {
      return Inconclusive;
    }
  }
  auto residual = [&](int64_t target) {
    if (traceTooSmall(right, target, minGap)) {
      return NotEquivalent;
    }
    // A scalar identity suffices for aligned labels. A coherent difference
    // need not affect the measured probabilities.
    if (original && remaining > 0 && !stop.stop_requested() && aligned) {
      auto verdict = classify(*original, width, remaining, stop);
      if (verdict == Equivalent || verdict == EquivalentUpToGlobalPhase) {
        return Equivalent;
      }
    }
    // Reduce the trace once before summing it or cloning it for bindings.
    if (failed(detail::simplifyWithBudget(right, remaining, stop,
                                          /*retry=*/true))) {
      return Inconclusive;
    }
    if (auto result = parityTrace(right, target, remaining, stop, minGap);
        result != Inconclusive) {
      return result;
    }
    if (refuteAtBinding(right, target, remaining, stop,
                        [minGap](int64_t) { return minGap; })) {
      return NotEquivalent;
    }
    return Inconclusive;
  };
  auto result = classify(right, width, remaining, stop, minGap, residual);
  return result == NotEquivalent ? reject : result;
}
} // namespace mlir::zx
