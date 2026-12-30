/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/ZX/Transforms/Simplify.h"

#include "mqt/Dialect/ZX/IR/Phase.h"
#include "mqt/Dialect/ZX/IR/ZXOps.h"

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stop_token>
#include <utility>

namespace mlir::zx {
// The public simplifier adds at most 28 edges per complement or 64 per pivot.
// Only verification can retry on a closed trace with larger neighborhoods.
constexpr size_t MAX_ELIMINATION_DEGREE = 8;
constexpr size_t MAX_TRACE_DEGREE = 64;

static Value otherEnd(Operation* edge, Value node) {
  auto lhs = edge->getOperand(0);
  return lhs == node ? edge->getOperand(1) : lhs;
}

// A diagram has no block arguments. Each node is a spider or port result.
static ZSpiderOp asSpider(Value node) {
  auto* op = cast<OpResult>(node).getOwner();
  return isa<ZSpiderOp>(op) ? ZSpiderOp(op) : ZSpiderOp();
}

static int64_t constantPhase(ZSpiderOp spider) {
  if (spider.getRadianOffsetAttr() || !spider.getCoefficients().empty()) {
    return -1;
  }
  return llvm::mod(spider.getPiEighths(), PHASE_PERIOD);
}

namespace {
// Accumulate the normalization exponent without interning an integer
// attribute per rewrite. Keep completed rewrites on early exit too.
struct Rewriter final : IRRewriter {
  DiagramOp diagram;
  int64_t power;
  size_t limit = MAX_ELIMINATION_DEGREE;
  bool closed;

  explicit Rewriter(DiagramOp op, RewriterBase::Listener* listener, bool trace)
      : IRRewriter(op.getContext(), listener), diagram(op),
        power(op.getSqrt2Power()), closed(trace) {}
  ~Rewriter() override { diagram.setSqrt2Power(power); }

  LogicalResult adjustScalar(int64_t delta, int64_t phaseShift = 0) {
    int64_t next = 0;
    if (llvm::AddOverflow(power, delta, next) != 0) {
      return failure();
    }
    power = next;
    if (phaseShift != 0) {
      diagram.setScalarPiEighths(
          (diagram.getScalarPiEighths() % PHASE_PERIOD + phaseShift) %
          PHASE_PERIOD);
    }
    return success();
  }
};
} // namespace

static void shiftPhase(ZSpiderOp spider, int64_t shift) {
  if (shift != 0) {
    spider.setPiEighths((spider.getPiEighths() % PHASE_PERIOD + shift) %
                        PHASE_PERIOD);
  }
}

// Elimination requires distinct H neighbors. The pivot itself is excluded.
using Neighbors = SmallVector<Value, MAX_TRACE_DEGREE>;
static FailureOr<Neighbors> hadamardNeighbors(ZSpiderOp spider, size_t limit,
                                              EdgeOp excluded = {},
                                              bool allowPorts = false) {
  auto node = spider.getNode();
  Value opposite = excluded ? otherEnd(excluded, node) : Value{};
  // Reject high degrees before checking each neighbor for duplicates.
  if (llvm::hasNItemsOrMore(node.getUses(), limit + (excluded ? 2 : 1))) {
    return failure();
  }
  Neighbors neighbors;
  for (auto* user : node.getUsers()) {
    auto edge = cast<EdgeOp>(user);
    if (edge == excluded) {
      continue;
    }
    auto neighbor = otherEnd(edge, node);
    if (!edge.getHadamardAttr() || neighbor == node ||
        (!allowPorts && neighbor.hasOneUse() && !asSpider(neighbor)) ||
        neighbor == opposite || llvm::is_contained(neighbors, neighbor)) {
      return failure();
    }
    neighbors.push_back(neighbor);
  }
  return neighbors;
}

static void eraseSpider(Rewriter& rewriter, ZSpiderOp spider) {
  auto node = spider.getNode();
  while (!node.use_empty()) {
    rewriter.eraseOp(*node.user_begin());
  }
  rewriter.eraseOp(spider);
}

static Angle angle(ZSpiderOp spider) {
  return {spider.getCoefficients(), spider.getRadianOffsetAttr()};
}

static void setPhase(ZSpiderOp spider, int64_t eighths, Angle phase) {
  spider.setPiEighths(eighths % PHASE_PERIOD);
  spider.setCoefficientsAttr(phase.terms);
  spider.setRadianOffsetAttr(phase.radians);
}

// Move the shorter use-list during fusion.
static void shorterFirst(Value& x, Value& y) {
  auto left = x.use_begin();
  auto right = y.use_begin();
  while (left != x.use_end() && right != y.use_end()) {
    ++left;
    ++right;
  }
  if (left != x.use_end()) {
    std::swap(x, y);
  }
}

// A boundary has one use, so a loop or parallel pair joins only spiders.
static EdgeOp parallelEdge(EdgeOp edge) {
  auto x = edge->getOperand(0);
  auto y = edge->getOperand(1);
  // Stop as soon as either endpoint has no more edges.
  for (auto [a, b] : llvm::zip(x.getUsers(), y.getUsers())) {
    if (a != edge && otherEnd(a, x) == y && cast<EdgeOp>(a).getHadamardAttr()) {
      return cast<EdgeOp>(a);
    }
    if (b != edge && otherEnd(b, y) == x && cast<EdgeOp>(b).getHadamardAttr()) {
      return cast<EdgeOp>(b);
    }
  }
  return {};
}

static LogicalResult simplifyEdge(EdgeOp edge, Rewriter& rewriter) {
  Value x = edge->getOperand(0);
  Value y = edge->getOperand(1);
  if (x == y) {
    // H[x,x] = (-1)^x / sqrt(2). An ordinary loop contributes one.
    if (edge.getHadamardAttr()) {
      if (failed(rewriter.adjustScalar(-1))) {
        return failure();
      }
      shiftPhase(asSpider(x), PI_PHASE);
    }
    rewriter.eraseOp(edge);
    return success();
  }

  if (edge.getHadamardAttr()) {
    // Two parallel H entries contribute 1/2 for all label assignments.
    auto other = parallelEdge(edge);
    if (!other || failed(rewriter.adjustScalar(-2))) {
      return failure();
    }
    rewriter.eraseOp(other);
    rewriter.eraseOp(edge);
    return success();
  }

  shorterFirst(x, y);
  auto lhs = asSpider(x);
  auto rhs = asSpider(y);
  if (!lhs || !rhs) {
    return failure();
  }

  const auto eighths =
      lhs.getPiEighths() % PHASE_PERIOD + rhs.getPiEighths() % PHASE_PERIOD;
  if (constantPhase(lhs) >= 0) {
    rhs.setPiEighths(eighths % PHASE_PERIOD);
  } else if (constantPhase(rhs) >= 0) {
    setPhase(rhs, eighths, angle(lhs));
  } else {
    AngleSum phase;
    if (failed(phase.add(angle(lhs))) || failed(phase.add(angle(rhs)))) {
      return failure();
    }
    setPhase(rhs, eighths, phase.get(rewriter));
  }
  rewriter.eraseOp(edge);
  rewriter.replaceOp(lhs, rhs.getNode());
  return success();
}

static LogicalResult substitute(ZSpiderOp center, EdgeOp join,
                                ZSpiderOp flipped, ZSpiderOp survivor,
                                Rewriter& rewriter) {
  // Substitution adds no edges, so closed traces can use the full limit.
  const auto limit =
      !rewriter.closed ? MAX_ELIMINATION_DEGREE : MAX_TRACE_DEGREE;
  auto targets = hadamardNeighbors(flipped, limit, join);
  if (failed(targets)) {
    return failure();
  }

  // H Z(pi) H is X. Substituting 1-x for the flipped bit contributes
  // its phase to the scalar and a pi shift at each remaining H neighbor.
  auto diagram = rewriter.diagram;
  auto original = angle(flipped);
  AngleSum phase;
  AngleSum scalar;
  if (failed(phase.add(angle(survivor))) || failed(phase.add(original, -1)) ||
      failed(scalar.add({
          diagram.getScalarCoefficients(),
          diagram.getScalarRadianOffsetAttr(),
      })) ||
      failed(scalar.add(original))) {
    return failure();
  }

  const auto eighths = flipped.getPiEighths() % PHASE_PERIOD;
  eraseSpider(rewriter, center);
  rewriter.replaceOp(flipped, survivor.getNode());
  auto updated = scalar.get(rewriter);
  diagram.setScalarPiEighths(
      (diagram.getScalarPiEighths() % PHASE_PERIOD + eighths) % PHASE_PERIOD);
  diagram.setScalarCoefficientsAttr(updated.terms);
  diagram.setScalarRadianOffsetAttr(updated.radians);
  setPhase(survivor, survivor.getPiEighths() % PHASE_PERIOD - eighths,
           phase.get(rewriter));
  // An edge to the survivor becomes an H loop. Its sign cancels the
  // shift below, leaving the normalization to the loop rule.
  for (auto target : *targets) {
    shiftPhase(asSpider(target), PI_PHASE);
  }
  return success();
}

static LogicalResult complement(ZSpiderOp spider, int64_t phase,
                                Rewriter& rewriter) {
  auto neighbors = hadamardNeighbors(spider, rewriter.limit);
  if (failed(neighbors)) {
    return failure();
  }
  const auto degree = static_cast<int64_t>(neighbors->size());
  const int64_t sign = phase == 4 ? 1 : -1;
  // The center contributes sqrt(2) exp(±i pi/4). Account for the d
  // removed and d(d-1)/2 new normalized H edges (arXiv:2403.10964).
  if (failed(
          rewriter.adjustScalar((degree - 1) * (degree - 2) / 2, 2 * sign))) {
    return failure();
  }
  for (auto [index, lhs] : llvm::enumerate(*neighbors)) {
    shiftPhase(asSpider(lhs), -4 * sign);
    for (auto rhs : ArrayRef(*neighbors).drop_front(index + 1)) {
      EdgeOp::create(rewriter, spider.getLoc(), lhs, rhs, true);
    }
  }
  eraseSpider(rewriter, spider);
  return success();
}

static LogicalResult pivot(ZSpiderOp lhs, int64_t lhsPhase,
                           Rewriter& rewriter) {
  const auto limit = rewriter.limit;
  auto node = lhs.getNode();
  if (llvm::hasNItemsOrMore(node.getUses(), limit + 2)) {
    return failure();
  }
  for (auto* user : node.getUsers()) {
    auto edge = cast<EdgeOp>(user);
    auto rhs = asSpider(otherEnd(edge, node));
    if (!edge.getHadamardAttr() || !rhs || lhs == rhs) {
      continue;
    }
    const auto rhsPhase = constantPhase(rhs);
    // A zero-phase leaf fixes the other bit to zero. Its phase drops
    // out of the pivot formula (p = 0), even when symbolic.
    if (rhsPhase != 0 && rhsPhase != PI_PHASE &&
        !(lhsPhase == 0 && node.hasOneUse())) {
      continue;
    }
    auto left = hadamardNeighbors(lhs, limit, edge);
    if (failed(left)) {
      // A non-simple neighborhood rules out every pivot at this endpoint.
      return failure();
    }
    auto right = hadamardNeighbors(rhs, limit, edge);
    if (failed(right)) {
      continue;
    }
    const auto p = static_cast<int64_t>(left->size());
    const auto q = static_cast<int64_t>(right->size());
    // The two labels sum to 2*(-1)^((L+lhsPi)*(R+rhsPi)) for neighbor
    // parities L and R. A shared neighbor contributes a self-loop.
    if (failed(rewriter.adjustScalar(
            (p - 1) * (q - 1),
            lhsPhase == PI_PHASE && rhsPhase == PI_PHASE ? PI_PHASE : 0))) {
      continue;
    }
    for (auto neighbor : *left) {
      shiftPhase(asSpider(neighbor), rhsPhase);
      for (auto target : *right) {
        EdgeOp::create(rewriter, edge.getLoc(), neighbor, target, true);
      }
    }
    for (auto neighbor : *right) {
      shiftPhase(asSpider(neighbor), lhsPhase);
    }
    eraseSpider(rewriter, lhs);
    eraseSpider(rewriter, rhs);
    return success();
  }
  return failure();
}

// A Pauli spider with d H edges enforces even (0) or odd (π) parity,
// scaled by sqrt(2)^(2-d). Try the even constraints first.
static LogicalResult reduceParity(ZSpiderOp center, int64_t phase,
                                  Rewriter& rewriter) {
  const auto limit = rewriter.limit;
  const bool ordered = limit == MAX_TRACE_DEGREE;
  const auto isConstraint = [limit](int64_t angle) {
    return angle == 0 || (limit > MAX_ELIMINATION_DEGREE && angle == PI_PHASE);
  };
  if (!isConstraint(phase)) {
    return failure();
  }
  auto support = hadamardNeighbors(center, limit, {}, !rewriter.closed);
  if (failed(support) || support->size() < 3) {
    return failure();
  }
  auto& bits = *support;
  const auto degree = static_cast<int64_t>(bits.size());
  // With at most one missing bit, any two anchors meet the other row.
  // In the final round, cancel the last bit instead. XOR adds only earlier
  // bits, so the edge set decreases lexicographically even if a row grows.
  if (ordered) {
    auto* last = llvm::max_element(bits, [](Value a, Value b) {
      return a.getDefiningOp()->isBeforeInBlock(b.getDefiningOp());
    });
    std::iter_swap(bits.begin(), last);
  } else {
    llvm::partition(bits, [](Value bit) {
      return !llvm::hasNItemsOrMore(bit.getUses(), MAX_ELIMINATION_DEGREE + 1);
    });
  }
  for (auto anchor : ArrayRef(bits).take_front(ordered ? 1 : 2)) {
    for (auto* op : anchor.getUsers()) {
      auto peer = asSpider(otherEnd(op, anchor));
      if (!peer || peer == center || !isConstraint(constantPhase(peer)) ||
          llvm::is_contained(bits, peer.getNode())) {
        continue;
      }
      auto other = hadamardNeighbors(
          peer, !rewriter.closed ? bits.size() : limit, {}, !rewriter.closed);
      if (failed(other) || other->size() < bits.size()) {
        continue;
      }
      auto missing = llvm::make_filter_range(
          bits, [&](Value v) { return !llvm::is_contained(*other, v); });
      if (!ordered && llvm::hasNItemsOrMore(missing, 2)) {
        continue;
      }
      if (rewriter.closed) {
        const auto added = static_cast<int64_t>(llvm::range_size(missing));
        if (failed(rewriter.adjustScalar(2 * added - degree))) {
          continue;
        }
        shiftPhase(peer, phase);
        auto node = peer.getNode();
        for (auto* edge : llvm::make_early_inc_range(node.getUsers())) {
          if (llvm::is_contained(bits, otherEnd(edge, node))) {
            rewriter.eraseOp(edge);
          }
        }
        for (auto lhs : missing) {
          EdgeOp::create(rewriter, center.getLoc(), lhs, node, true);
        }
        return success();
      }
      if (failed(rewriter.adjustScalar(2 - degree))) {
        return failure();
      }
      eraseSpider(rewriter, peer);
      if (!missing.empty()) {
        auto lhs = *missing.begin();
        auto rhs = *llvm::find_if(
            *other, [&](Value v) { return !llvm::is_contained(bits, v); });
        if (!asSpider(lhs)) {
          // A boundary cannot take a second edge. Split it with a zero spider.
          auto junction = rewriter.clone(*center)->getResult(0);
          rewriter.replaceAllUsesWith(lhs, junction);
          EdgeOp::create(rewriter, center.getLoc(), lhs, junction, false);
          lhs = junction;
        }
        EdgeOp::create(rewriter, center.getLoc(), lhs, rhs, false);
      }
      return success();
    }
  }
  return failure();
}

static LogicalResult simplifySpider(ZSpiderOp spider, int64_t phase,
                                    Rewriter& rewriter) {
  auto node = spider.getNode();
  if (phase == 4 || phase == 12) {
    return complement(spider, phase, rewriter);
  }
  if (phase != 0 && phase != PI_PHASE) {
    return failure();
  }
  if (phase == 0 && node.use_empty()) {
    if (failed(rewriter.adjustScalar(2))) {
      return failure();
    }
    rewriter.eraseOp(spider);
    return success();
  }
  if (node.hasNUses(2)) {
    auto a = cast<EdgeOp>(*node.user_begin());
    auto b = cast<EdgeOp>(*std::next(node.user_begin()));
    auto lhs = otherEnd(a, node);
    auto rhs = otherEnd(b, node);
    if (phase == 0 && a != b) {
      EdgeOp::create(rewriter, spider.getLoc(), lhs, rhs,
                     a.getHadamard() != b.getHadamard());
      eraseSpider(rewriter, spider);
      return success();
    }
    auto left = asSpider(lhs);
    auto right = asSpider(rhs);
    if (phase == PI_PHASE && a.getHadamardAttr() && b.getHadamardAttr() &&
        left && right && left != right) {
      if (succeeded(substitute(spider, a, left, right, rewriter)) ||
          succeeded(substitute(spider, b, right, left, rewriter))) {
        return success();
      }
    }
  }
  if (succeeded(reduceParity(spider, phase, rewriter))) {
    return success();
  }
  return pivot(spider, phase, rewriter);
}

namespace {
// Keep candidates in diagram order. A rewrite can erase any of them,
// and the rewriter appends new operations at the end of the block.
struct Candidates final : RewriterBase::Listener {
  DenseMap<Operation*, unsigned> index;
  SmallVector<Operation*> ops;
  llvm::BitVector active;

  explicit Candidates(Block& block)
      : ops(llvm::make_pointer_range(block)),
        active(static_cast<unsigned>(ops.size()), true) {
    index.reserve(active.size());
    for (auto [i, op] : llvm::enumerate(ops)) {
      index.try_emplace(op, static_cast<unsigned>(i));
    }
  }

  void notifyOperationErased(Operation* op) override {
    active.reset(index.at(op));
    index.erase(op);
  }

  void notifyOperationReplaced(Operation*, ValueRange replacement) override {
    // Fusion and substitution can turn a non-Clifford phase into a Clifford.
    active.set(index.at(replacement.front().getDefiningOp()));
  }

  void notifyOperationModified(Operation* op) override {
    auto edge = dyn_cast<EdgeOp>(op);
    if (!edge || !edge.getHadamardAttr()) {
      return;
    }
    // A changed H edge can form a loop or a parallel pair.
    // Revisit both edges in diagram order.
    auto other = parallelEdge(edge);
    if (other) {
      active.set(index.at(other));
    }
    active[index.at(op)] = other || edge->getOperand(0) == edge->getOperand(1);
  }

  void notifyOperationInserted(Operation* op, OpBuilder::InsertPoint) override {
    index.try_emplace(op, active.size());
    ops.push_back(op);
    active.push_back(true);
    notifyOperationModified(op);
  }
};
} // namespace

LogicalResult simplifyZX(DiagramOp diagram, int64_t maxRewrites) {
  return detail::simplifyWithBudget(diagram, maxRewrites, {});
}

LogicalResult detail::simplifyWithBudget(DiagramOp diagram, int64_t& remaining,
                                         const std::stop_token& stop,
                                         bool retry) {
  if (remaining < 0) {
    return failure();
  }
  auto& body = diagram.getBody();
  if (body.empty() || body.front().empty()) {
    return success();
  }
  Candidates candidates(body.front());
  Rewriter rewriter(diagram, &candidates, retry);
  rewriter.setInsertionPointToEnd(&body.front());
  auto& active = candidates.active;
  while (active.any()) {
    const auto before = remaining;
    // Appending an edge can invalidate bit iterators. Read the next bit
    // after each rewrite so we also visit new edges in this round.
    for (int bit = active.find_first(); bit >= 0;
         bit = active.find_next(static_cast<unsigned>(bit))) {
      const auto i = static_cast<unsigned>(bit);
      if (remaining == 0 || stop.stop_requested()) {
        return failure();
      }
      auto* op = candidates.ops[i];
      if (auto edge = dyn_cast<EdgeOp>(op)) {
        if (failed(simplifyEdge(edge, rewriter))) {
          // A scalar underflow can clear after another rewrite.
          if (edge.getHadamardAttr() &&
              rewriter.power >= std::numeric_limits<int64_t>::min() + 2) {
            active.reset(i);
          }
          continue;
        }
      } else {
        auto spider = dyn_cast<ZSpiderOp>(op);
        // Clifford shifts preserve non-Clifford phases.
        const auto phase = spider ? constantPhase(spider) : -1;
        // An isolated pi spider makes the closed trace zero.
        if (retry && phase == PI_PHASE && spider.getNode().use_empty()) {
          return success();
        }
        if (phase % 4 != 0) {
          active.reset(i);
          continue;
        }
        if (failed(simplifySpider(spider, phase, rewriter))) {
          continue;
        }
      }
      --remaining;
    }
    if (remaining == before) {
      if (!retry || rewriter.limit == MAX_TRACE_DEGREE) {
        break;
      }
      rewriter.limit *= 2;
    }
  }
  return success();
}
} // namespace mlir::zx
