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
constexpr size_t MAX_TRACE_DEGREE = 32;

static Value otherEnd(EdgeOp edge, Value node) {
  return edge.getLhs() == node ? edge.getRhs() : edge.getLhs();
}

static Value otherEnd(OpOperand& use) {
  return use.getOwner()->getOperand(1U - use.getOperandNumber());
}

static int64_t constantPhase(ZSpiderOp spider) {
  if (spider.getRadianOffsetAttr() || !spider.getCoefficients().empty()) {
    return -1;
  }
  return llvm::mod(spider.getPiEighths(), PHASE_PERIOD);
}

static LogicalResult adjustScalar(Operation* anchor, int64_t delta,
                                  int64_t phaseShift = 0) {
  if (delta == 0 && phaseShift == 0) {
    return success();
  }
  auto diagram = cast<DiagramOp>(anchor->getParentOp());
  int64_t power = 0;
  if (llvm::AddOverflow(diagram.getSqrt2Power(), delta, power) != 0) {
    return failure();
  }
  diagram.setSqrt2Power(power);
  if (phaseShift != 0) {
    diagram.setScalarPiEighths(
        (diagram.getScalarPiEighths() % PHASE_PERIOD + phaseShift) %
        PHASE_PERIOD);
  }
  return success();
}

static void shiftPhase(ZSpiderOp spider, int64_t shift) {
  if (shift != 0) {
    spider.setPiEighths((spider.getPiEighths() % PHASE_PERIOD + shift) %
                        PHASE_PERIOD);
  }
}

// Elimination requires distinct H neighbors. The pivot itself is excluded.
using Neighbors = SmallVector<Value, MAX_ELIMINATION_DEGREE>;
static FailureOr<Neighbors> hadamardNeighbors(ZSpiderOp spider, size_t limit,
                                              EdgeOp excluded = {},
                                              bool allowPorts = false) {
  Neighbors neighbors;
  auto node = spider.getNode();
  for (auto& use : node.getUses()) {
    auto edge = cast<EdgeOp>(use.getOwner());
    if (edge == excluded) {
      continue;
    }
    auto neighbor = otherEnd(use);
    if (!edge.getHadamard() || neighbor == node ||
        (!allowPorts && !neighbor.getDefiningOp<ZSpiderOp>()) ||
        (excluded && neighbor == otherEnd(excluded, node)) ||
        neighbors.size() == limit || llvm::is_contained(neighbors, neighbor)) {
      return failure();
    }
    neighbors.push_back(neighbor);
  }
  return neighbors;
}

static void eraseSpider(IRRewriter& rewriter, ZSpiderOp spider) {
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

// Moving or searching the shorter use-list limits work on high-degree spiders.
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

static LogicalResult simplifyEdge(EdgeOp edge, IRRewriter& rewriter) {
  Value x = edge.getLhs();
  Value y = edge.getRhs();
  shorterFirst(x, y);
  auto lhs = x.getDefiningOp<ZSpiderOp>();
  auto rhs = y.getDefiningOp<ZSpiderOp>();
  if (!lhs || !rhs) {
    return failure();
  }

  if (lhs == rhs) {
    // H[x,x] = (-1)^x / sqrt(2). An ordinary loop contributes one.
    if (edge.getHadamard()) {
      if (failed(adjustScalar(edge, -1))) {
        return failure();
      }
      shiftPhase(lhs, PI_PHASE);
    }
    rewriter.eraseOp(edge);
    return success();
  }

  if (edge.getHadamard()) {
    // Two parallel H entries contribute 1/2 for all label assignments.
    for (auto& use : x.getUses()) {
      auto other = cast<EdgeOp>(use.getOwner());
      if (other != edge && otherEnd(use) == y && other.getHadamard() &&
          succeeded(adjustScalar(edge, -2))) {
        rewriter.eraseOp(other);
        rewriter.eraseOp(edge);
        return success();
      }
    }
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
                                bool retry, IRRewriter& rewriter) {
  // Substitution adds no edges, so the retry can use its full limit.
  const auto limit = retry ? MAX_TRACE_DEGREE : MAX_ELIMINATION_DEGREE;
  auto targets = hadamardNeighbors(flipped, limit, join);
  if (failed(targets)) {
    return failure();
  }

  // H Z(pi) H is X. Substituting 1-x for the flipped bit contributes
  // its phase to the scalar and a pi shift at each remaining H neighbor.
  auto diagram = cast<DiagramOp>(center->getParentOp());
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
    shiftPhase(target.getDefiningOp<ZSpiderOp>(), PI_PHASE);
  }
  return success();
}

static LogicalResult complement(ZSpiderOp spider, int64_t phase,
                                IRRewriter& rewriter, size_t limit) {
  auto neighbors = hadamardNeighbors(spider, limit);
  if (failed(neighbors)) {
    return failure();
  }
  const auto degree = static_cast<int64_t>(neighbors->size());
  const int64_t sign = phase == 4 ? 1 : -1;
  // The center contributes sqrt(2) exp(±i pi/4). Account for the d
  // removed and d(d-1)/2 new normalized H edges (arXiv:2403.10964).
  if (failed(adjustScalar(spider, (degree - 1) * (degree - 2) / 2, 2 * sign))) {
    return failure();
  }
  for (auto [index, lhs] : llvm::enumerate(*neighbors)) {
    shiftPhase(lhs.getDefiningOp<ZSpiderOp>(), -4 * sign);
    for (auto rhs : ArrayRef(*neighbors).drop_front(index + 1)) {
      EdgeOp::create(rewriter, spider.getLoc(), lhs, rhs, true);
    }
  }
  eraseSpider(rewriter, spider);
  return success();
}

static LogicalResult pivot(ZSpiderOp lhs, int64_t lhsPhase,
                           IRRewriter& rewriter, size_t limit) {
  auto node = lhs.getNode();
  if (node.hasNUsesOrMore(limit + 2)) {
    return failure();
  }
  for (auto& use : node.getUses()) {
    auto edge = cast<EdgeOp>(use.getOwner());
    auto rhs = otherEnd(use).getDefiningOp<ZSpiderOp>();
    if (!edge.getHadamard() || !rhs || lhs == rhs) {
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
    if (failed(adjustScalar(
            edge, (p - 1) * (q - 1),
            lhsPhase == PI_PHASE && rhsPhase == PI_PHASE ? PI_PHASE : 0))) {
      continue;
    }
    for (auto neighbor : *left) {
      shiftPhase(neighbor.getDefiningOp<ZSpiderOp>(), rhsPhase);
      for (auto target : *right) {
        EdgeOp::create(rewriter, edge.getLoc(), neighbor, target, true);
      }
    }
    for (auto neighbor : *right) {
      shiftPhase(neighbor.getDefiningOp<ZSpiderOp>(), lhsPhase);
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
                                  IRRewriter& rewriter, bool retry,
                                  size_t limit) {
  const auto isConstraint = [limit](int64_t angle) {
    return angle == 0 || (limit > MAX_ELIMINATION_DEGREE && angle == PI_PHASE);
  };
  if (!isConstraint(phase)) {
    return failure();
  }
  auto support = hadamardNeighbors(center, limit, {}, !retry);
  if (failed(support) || support->size() < 3) {
    return failure();
  }
  auto& bits = *support;
  const int64_t delta = 2 - static_cast<int64_t>(bits.size());
  // At least one of any two bits is shared. Prefer short use-lists
  // without measuring the full degree of high fan-out wires.
  llvm::partition(bits, [](Value bit) {
    return !bit.hasNUsesOrMore(MAX_ELIMINATION_DEGREE + 1);
  });
  for (auto anchor : ArrayRef(bits).take_front(2)) {
    for (auto& use : anchor.getUses()) {
      auto peer = otherEnd(use).getDefiningOp<ZSpiderOp>();
      if (!peer || peer == center || !isConstraint(constantPhase(peer)) ||
          llvm::is_contained(bits, peer.getNode())) {
        continue;
      }
      auto other = hadamardNeighbors(peer, limit, {}, !retry);
      if (failed(other) || other->size() < bits.size() ||
          (!retry && other->size() > bits.size())) {
        continue;
      }
      auto missing = llvm::make_filter_range(
          bits, [&](Value v) { return !llvm::is_contained(*other, v); });
      if (!missing.empty() && !llvm::hasSingleElement(missing)) {
        continue;
      }
      auto lhs = missing.empty() ? Value{} : *missing.begin();
      if (retry) {
        // XOR the support and parity into the other constraint. At most one
        // new edge replaces the shared edges, each normalized by 1/√2.
        if (failed(adjustScalar(peer, lhs ? delta : delta - 2))) {
          continue;
        }
        shiftPhase(peer, phase);
        auto node = peer.getNode();
        for (auto* edge : llvm::make_early_inc_range(node.getUsers())) {
          if (llvm::is_contained(bits, otherEnd(cast<EdgeOp>(edge), node))) {
            rewriter.eraseOp(edge);
          }
        }
        if (lhs) {
          EdgeOp::create(rewriter, center.getLoc(), lhs, node, true);
        }
        return success();
      }
      if (failed(adjustScalar(center, delta))) {
        return failure();
      }
      eraseSpider(rewriter, peer);
      if (lhs) {
        auto rhs = *llvm::find_if(
            *other, [&](Value v) { return !llvm::is_contained(bits, v); });
        if (!lhs.getDefiningOp<ZSpiderOp>()) {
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

static LogicalResult simplifySpider(ZSpiderOp spider, IRRewriter& rewriter,
                                    bool retry, size_t limit) {
  auto node = spider.getNode();
  const auto phase = constantPhase(spider);
  if (phase == 4 || phase == 12) {
    return complement(spider, phase, rewriter, limit);
  }
  if (phase != 0 && phase != PI_PHASE) {
    return failure();
  }
  if (phase == 0 && node.use_empty()) {
    if (failed(adjustScalar(spider, 2))) {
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
    auto left = lhs.getDefiningOp<ZSpiderOp>();
    auto right = rhs.getDefiningOp<ZSpiderOp>();
    if (phase == PI_PHASE && a.getHadamard() && b.getHadamard() && left &&
        right && left != right) {
      if (succeeded(substitute(spider, a, left, right, retry, rewriter)) ||
          succeeded(substitute(spider, b, right, left, retry, rewriter))) {
        return success();
      }
    }
  }
  if (succeeded(reduceParity(spider, phase, rewriter, retry, limit))) {
    return success();
  }
  return pivot(spider, phase, rewriter, limit);
}

namespace {
// A rule can erase the next operation as well as its root.
struct Cursor final : RewriterBase::Listener {
  Operation* next = nullptr;

  // A new parallel pair shares both endpoints. Marking one endpoint
  // suffices if we check both when visiting an H edge. Keep the mark for
  // the next sweep as the cursor may already have passed the other edge.
  DenseMap<Value, size_t> recheckThrough;
  size_t sweep = 0;

  void notifyOperationModified(Operation* op) override {
    if (auto edge = dyn_cast<EdgeOp>(op)) {
      recheckThrough[edge.getLhs()] = sweep + 1;
    }
  }

  void notifyOperationInserted(Operation* op, OpBuilder::InsertPoint) override {
    notifyOperationModified(op);
  }

  void notifyOperationErased(Operation* op) override {
    if (op == next) {
      next = op->getNextNode();
    }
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

  Cursor cursor;
  IRRewriter rewriter(diagram.getContext(), &cursor);
  rewriter.setInsertionPointToEnd(&body.front());
  // A rewrite removes a spider or, at equal spider count, removes edges.
  // Ordinary edges can fuse after a phase change even if neither end moves.
  size_t limit = MAX_ELIMINATION_DEGREE;
  bool changed;
  do {
    changed = false;
    cursor.next = &body.front().front();
    while (auto* op = cursor.next) {
      cursor.next = op->getNextNode();
      if (remaining == 0 || stop.stop_requested()) {
        return failure();
      }
      if (auto edge = dyn_cast<EdgeOp>(op)) {
        if (edge.getHadamard() &&
            cursor.recheckThrough.lookup(edge.getLhs()) < cursor.sweep &&
            cursor.recheckThrough.lookup(edge.getRhs()) < cursor.sweep) {
          continue;
        }
        if (failed(simplifyEdge(edge, rewriter))) {
          // A later rewrite may make room for the scalar of an H pair.
          if (diagram.getSqrt2Power() <
              std::numeric_limits<int64_t>::min() + 2) {
            cursor.recheckThrough[edge.getLhs()] = cursor.sweep + 1;
          }
          continue;
        }
      } else {
        auto spider = dyn_cast<ZSpiderOp>(op);
        if (!spider || failed(simplifySpider(spider, rewriter, retry, limit))) {
          continue;
        }
      }
      --remaining;
      changed = true;
    }
    ++cursor.sweep;
    if (!changed && retry && limit < MAX_TRACE_DEGREE) {
      limit *= 2;
      changed = true;
    }
  } while (changed && !body.front().empty());
  return success();
}
} // namespace mlir::zx
