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
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>

namespace mlir::zx {
constexpr int64_t PHASE_PERIOD = 8;
constexpr int64_t SCALAR_PHASE_PERIOD = 16;
constexpr int64_t PI = 4;
// This cap bounds local complementation to 28 new H edges and pivoting to
// 64. The pivot edge itself is excluded from the count at each endpoint.
constexpr size_t MAX_ELIMINATION_DEGREE = 8;

static Value otherEnd(EdgeOp edge, Value node) {
  return edge.getLhs() == node ? edge.getRhs() : edge.getLhs();
}

static int64_t constantPhase(ZSpiderOp spider) {
  if (spider.getRadianOffsetAttr() || !spider.getCoefficients().empty()) {
    return -1;
  }
  return llvm::mod(spider.getPiQuarters(), PHASE_PERIOD);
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
        (diagram.getScalarPiEighths() % SCALAR_PHASE_PERIOD + phaseShift) %
        SCALAR_PHASE_PERIOD);
  }
  return success();
}

static void shiftPhase(ZSpiderOp spider, int64_t shift) {
  if (shift != 0) {
    spider.setPiQuarters((spider.getPiQuarters() % PHASE_PERIOD + shift) %
                         PHASE_PERIOD);
  }
}

// Elimination requires distinct H neighbors. The pivot itself is excluded.
using Neighbors = SmallVector<Value, MAX_ELIMINATION_DEGREE>;
static FailureOr<Neighbors> hadamardNeighbors(ZSpiderOp spider,
                                              EdgeOp excluded = {},
                                              bool allowPorts = false) {
  Neighbors neighbors;
  auto node = spider.getNode();
  for (auto* user : node.getUsers()) {
    auto edge = cast<EdgeOp>(user);
    if (edge == excluded) {
      continue;
    }
    auto neighbor = otherEnd(edge, node);
    if (!edge.getHadamard() || neighbor == node ||
        (!allowPorts && !neighbor.getDefiningOp<ZSpiderOp>()) ||
        (excluded && neighbor == otherEnd(excluded, node)) ||
        neighbors.size() == MAX_ELIMINATION_DEGREE ||
        llvm::is_contained(neighbors, neighbor)) {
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

static void setPhase(ZSpiderOp spider, int64_t quarters, Angle phase) {
  spider.setPiQuarters(quarters % PHASE_PERIOD);
  spider.setCoefficientsAttr(phase.terms);
  spider.setRadianOffsetAttr(phase.radians);
}

// Every parallel edge occurs in both use-lists, in either orientation.
// Stop as soon as the shorter list ends.
static EdgeOp parallelHadamard(EdgeOp edge) {
  for (auto [left, right] :
       llvm::zip(edge.getLhs().getUsers(), edge.getRhs().getUsers())) {
    for (auto [user, opposite] : {
             std::pair{left, edge.getRhs()},
             std::pair{right, edge.getLhs()},
         }) {
      auto other = cast<EdgeOp>(user);
      if (other != edge && other.getHadamard() &&
          (other.getLhs() == opposite || other.getRhs() == opposite)) {
        return other;
      }
    }
  }
  return {};
}

static LogicalResult simplifyEdge(EdgeOp edge, IRRewriter& rewriter) {
  auto lhs = edge.getLhs().getDefiningOp<ZSpiderOp>();
  auto rhs = edge.getRhs().getDefiningOp<ZSpiderOp>();
  if (!lhs || !rhs) {
    return failure();
  }

  if (lhs == rhs) {
    // H[x,x] = (-1)^x / sqrt(2). An ordinary loop contributes one.
    if (edge.getHadamard()) {
      if (failed(adjustScalar(edge, -1))) {
        return failure();
      }
      shiftPhase(lhs, PI);
    }
    rewriter.eraseOp(edge);
    return success();
  }

  if (edge.getHadamard()) {
    // Two parallel H entries contribute 1/2 for all label assignments.
    auto other = parallelHadamard(edge);
    if (!other || failed(adjustScalar(edge, -2))) {
      return failure();
    }
    rewriter.eraseOp(other);
    rewriter.eraseOp(edge);
    return success();
  }

  // An ordinary edge equates the labels. Move the shorter use-list.
  auto left = lhs.getNode().user_begin();
  auto right = rhs.getNode().user_begin();
  while (left != lhs.getNode().user_end() &&
         right != rhs.getNode().user_end()) {
    ++left;
    ++right;
  }
  if (left != lhs.getNode().user_end()) {
    std::swap(lhs, rhs);
  }
  const auto quarters =
      lhs.getPiQuarters() % PHASE_PERIOD + rhs.getPiQuarters() % PHASE_PERIOD;
  if (constantPhase(lhs) >= 0) {
    rhs.setPiQuarters(quarters % PHASE_PERIOD);
  } else if (constantPhase(rhs) >= 0) {
    setPhase(rhs, quarters, angle(lhs));
  } else {
    AngleSum phase;
    if (failed(phase.add(angle(lhs))) || failed(phase.add(angle(rhs)))) {
      return failure();
    }
    setPhase(rhs, quarters, phase.get(rewriter));
  }
  rewriter.eraseOp(edge);
  rewriter.replaceOp(lhs, rhs.getNode());
  return success();
}

static LogicalResult substitute(ZSpiderOp center, EdgeOp join,
                                ZSpiderOp flipped, ZSpiderOp survivor,
                                IRRewriter& rewriter) {
  auto targets = hadamardNeighbors(flipped, join);
  if (failed(targets)) {
    return failure();
  }

  // H Z(pi) H is X. Substituting 1-x for the flipped bit contributes
  // its phase to the scalar and a pi shift at each remaining H neighbor.
  auto diagram = cast<DiagramOp>(center->getParentOp());
  auto original = angle(flipped);
  AngleSum phase;
  AngleSum scalar;
  // Scalar units are half spider units. Add twice so cancellation can
  // keep the result representable even when doubling alone overflows.
  if (failed(phase.add(angle(survivor))) || failed(phase.add(original, -1)) ||
      failed(scalar.add({
          diagram.getScalarCoefficients(),
          diagram.getScalarRadianOffsetAttr(),
      })) ||
      failed(scalar.add(original)) || failed(scalar.add(original))) {
    return failure();
  }

  const auto quarters = flipped.getPiQuarters() % PHASE_PERIOD;
  eraseSpider(rewriter, center);
  rewriter.replaceOp(flipped, survivor.getNode());
  auto updated = scalar.get(rewriter);
  diagram.setScalarPiEighths(
      (diagram.getScalarPiEighths() % SCALAR_PHASE_PERIOD + 2 * quarters) %
      SCALAR_PHASE_PERIOD);
  diagram.setScalarCoefficientsAttr(updated.terms);
  diagram.setScalarRadianOffsetAttr(updated.radians);
  setPhase(survivor, survivor.getPiQuarters() % PHASE_PERIOD - quarters,
           phase.get(rewriter));
  // An edge to the survivor becomes an H loop. Its sign cancels the
  // shift below, leaving the normalization to the loop rule.
  for (auto target : *targets) {
    shiftPhase(target.getDefiningOp<ZSpiderOp>(), PI);
  }
  return success();
}

static LogicalResult complement(ZSpiderOp spider, int64_t phase,
                                IRRewriter& rewriter) {
  auto neighbors = hadamardNeighbors(spider);
  if (failed(neighbors)) {
    return failure();
  }
  const auto degree = static_cast<int64_t>(neighbors->size());
  const int64_t sign = phase == 2 ? 1 : -1;
  // The center contributes sqrt(2) exp(±i pi/4). Account for the d
  // removed and d(d-1)/2 new normalized H edges (arXiv:2403.10964).
  if (failed(adjustScalar(spider, (degree - 1) * (degree - 2) / 2, 2 * sign))) {
    return failure();
  }
  for (auto [index, lhs] : llvm::enumerate(*neighbors)) {
    shiftPhase(lhs.getDefiningOp<ZSpiderOp>(), -2 * sign);
    for (auto rhs : ArrayRef(*neighbors).drop_front(index + 1)) {
      EdgeOp::create(rewriter, spider.getLoc(), lhs, rhs, true);
    }
  }
  eraseSpider(rewriter, spider);
  return success();
}

static LogicalResult pivot(ZSpiderOp lhs, int64_t lhsPhase,
                           IRRewriter& rewriter) {
  auto node = lhs.getNode();
  if (node.hasNUsesOrMore(MAX_ELIMINATION_DEGREE + 2)) {
    return failure();
  }
  for (auto* user : node.getUsers()) {
    auto edge = cast<EdgeOp>(user);
    auto rhs = otherEnd(edge, node).getDefiningOp<ZSpiderOp>();
    if (!edge.getHadamard() || !rhs || lhs == rhs) {
      continue;
    }
    const auto rhsPhase = constantPhase(rhs);
    // A zero-phase leaf fixes the other bit to zero. Its phase drops
    // out of the pivot formula (p = 0), even when symbolic.
    if (rhsPhase != 0 && rhsPhase != PI &&
        !(lhsPhase == 0 && node.hasOneUse())) {
      continue;
    }
    auto left = hadamardNeighbors(lhs, edge);
    if (failed(left)) {
      // A non-simple neighborhood rules out every pivot at this endpoint.
      return failure();
    }
    auto right = hadamardNeighbors(rhs, edge);
    if (failed(right)) {
      continue;
    }
    const auto p = static_cast<int64_t>(left->size());
    const auto q = static_cast<int64_t>(right->size());
    // The two labels sum to 2*(-1)^((L+lhsPi)*(R+rhsPi)) for neighbor
    // parities L and R. A shared neighbor contributes a self-loop.
    if (failed(adjustScalar(edge, (p - 1) * (q - 1),
                            lhsPhase == PI && rhsPhase == PI ? 2 * PI : 0))) {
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

// A zero spider with d H edges enforces even parity, scaled by sqrt(2)^(2-d).
// Two constraints with all but one term in common equate the differing bits.
static LogicalResult reduceParity(ZSpiderOp center, IRRewriter& rewriter) {
  auto support = hadamardNeighbors(center, {}, true);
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
    for (auto* user : anchor.getUsers()) {
      auto peer =
          otherEnd(cast<EdgeOp>(user), anchor).getDefiningOp<ZSpiderOp>();
      if (!peer || peer == center || constantPhase(peer) != 0 ||
          llvm::is_contained(bits, peer.getNode())) {
        continue;
      }
      auto other = hadamardNeighbors(peer, {}, true);
      if (failed(other) || other->size() != bits.size()) {
        continue;
      }
      auto extras = llvm::make_filter_range(
          *other, [&](Value v) { return !llvm::is_contained(bits, v); });
      if (!extras.empty() && !llvm::hasSingleElement(extras)) {
        continue;
      }
      if (failed(adjustScalar(center, delta))) {
        return failure();
      }
      eraseSpider(rewriter, peer);
      if (!extras.empty()) {
        auto lhs = *llvm::find_if(
            bits, [&](Value v) { return !llvm::is_contained(*other, v); });
        if (!lhs.getDefiningOp<ZSpiderOp>()) {
          // A boundary cannot take a second edge. Split it with a zero spider.
          auto junction = rewriter.clone(*center)->getResult(0);
          rewriter.replaceAllUsesWith(lhs, junction);
          EdgeOp::create(rewriter, center.getLoc(), lhs, junction, false);
          lhs = junction;
        }
        EdgeOp::create(rewriter, center.getLoc(), lhs, *extras.begin(), false);
      }
      return success();
    }
  }
  return failure();
}

static LogicalResult simplifySpider(ZSpiderOp spider, IRRewriter& rewriter) {
  auto node = spider.getNode();
  const auto phase = constantPhase(spider);
  if (phase == 2 || phase == 6) {
    return complement(spider, phase, rewriter);
  }
  if (phase != 0 && phase != PI) {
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
    if (phase == PI && a.getHadamard() && b.getHadamard() && left && right &&
        left != right) {
      if (succeeded(substitute(spider, a, left, right, rewriter)) ||
          succeeded(substitute(spider, b, right, left, rewriter))) {
        return success();
      }
    }
  }
  if (phase == 0 && succeeded(reduceParity(spider, rewriter))) {
    return success();
  }
  return pivot(spider, phase, rewriter);
}

namespace {
// A rule can erase the next operation as well as its root.
struct Cursor final : RewriterBase::Listener {
  Operation* next = nullptr;
  void notifyOperationErased(Operation* op) override {
    if (op == next) {
      next = op->getNextNode();
    }
  }
};
} // namespace

LogicalResult simplifyZX(DiagramOp diagram, int64_t maxRewrites) {
  return detail::simplifyWithBudget(diagram, maxRewrites);
}

LogicalResult detail::simplifyWithBudget(DiagramOp diagram,
                                         int64_t& remaining) {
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
  // Rescan for changes to use-lists, including newly created edges.
  bool changed;
  do {
    changed = false;
    cursor.next = &body.front().front();
    while (auto* op = cursor.next) {
      cursor.next = op->getNextNode();
      if (remaining == 0) {
        return failure();
      }
      if (auto edge = dyn_cast<EdgeOp>(op)) {
        if (failed(simplifyEdge(edge, rewriter))) {
          continue;
        }
      } else {
        auto spider = dyn_cast<ZSpiderOp>(op);
        if (!spider || failed(simplifySpider(spider, rewriter))) {
          continue;
        }
      }
      --remaining;
      changed = true;
    }
  } while (changed && !body.front().empty());
  return success();
}
} // namespace mlir::zx
