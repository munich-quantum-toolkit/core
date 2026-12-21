/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Target.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Pauli.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/NativeCost.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Support/Pauli.h"

#include "ControlledGates.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Allocator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>

namespace mlir::qco {
namespace {
// A balanced one-qubit run maps a Pauli to a perpendicular axis.
// A reduction can keep the gate immediately before or after this run.
struct PauliTurn {
  size_t prior = 0;
  bool used = false;
  CtrlOp before{}, after{};
  UnitaryOpInterface first{}, last{};
  Matrix2x2 matrix = Matrix2x2::identity();
};

// Cache the local action between successive controls on one wire. A split
// starts a fresh segment. Only a balanced split can connect the two.
struct PauliInterval {
  OpOperand* next = nullptr;
  bool valid = false;
  bool flip = false;
  bool split = false;
  PauliTurn* turn = nullptr;
};

struct PauliSegment {
  size_t id = 0;
  mqt::PauliAxis axis = mqt::PauliAxis::I;
  bool negative = false;
  PauliTurn* turn = nullptr;
  PauliInterval* edge = nullptr;
};

struct PauliGate {
  CtrlOp op;
  mqt::PauliAxis target;
  bool candidate;
  bool taken = false;
  std::array<bool, 2> negative{};
  size_t control = 0;

  std::array<PauliInterval, 2> edges{};
  std::array<PauliInterval*, 2> previous{};

  // Only the two inputs and outputs of each rewritten gate can change.
  // Leave their storage intact for matches already recorded in this sweep.
  void invalidate() {
    taken = true;
    for (auto& edge : edges) {
      edge.valid = false;
    }
    for (auto* edge : previous) {
      if (edge != nullptr) {
        edge->valid = false;
      }
    }
  }

  void erase(IRRewriter& rewriter) {
    rewriter.replaceOp(op, op.getInputQubits());
    op = {};
    invalidate();
  }
};
} // namespace

/// In the Pauli eigenbases, commuting a CZ past an axis reversal
/// introduces a Z on the opposite wire. Place the two corrections at
/// opposite ends of the interval so even a double flip keeps its phase.
/// For a balanced turn U, applying S before U and U S† U† after the
/// remaining CZ gives U and -i Z U Z. An S on the other wire restores
/// the relative phase.
static bool foldPair(IRRewriter& rewriter, PauliGate* start, PauliGate* end,
                     const CompilerTarget::SynthesisBasis* basis,
                     unsigned wire = 0, PauliTurn* turn = nullptr) {
  const size_t control =
      turn != nullptr && wire == 0 ? turn->prior : end->control;
  unsigned input = start->control == control ? wire : 1 - wire;
  const bool reverse = turn != nullptr && turn->after != end->op;
  if (reverse) {
    std::swap(start, end);
    std::swap(wire, input);
  }
  const bool flip = start->negative[input] != end->negative[wire];
  const bool other = start->negative[1 - input] != end->negative[1 - wire];
  if (!flip && !other && turn == nullptr) {
    start->erase(rewriter);
    end->erase(rewriter);
    return true;
  }
  const auto frame = decomposition::pauliFrame(end->target);
  auto localMatrix = turn != nullptr ? turn->matrix : Matrix2x2::identity();
  if (reverse) {
    // The correction now precedes any diagonal factors skipped on the
    // way to the turn. Include them in the change of basis.
    auto value = turn->first.getInputQubit(0);
    while (value.getDefiningOp() != end->op) {
      auto op = value.getDefiningOp<UnitaryOpInterface>();
      auto matrix = oneQubitRunMemberMatrix(op);
      if (!matrix) {
        return false;
      }
      if (wire != 0 && end->target != mqt::PauliAxis::Z) {
        *matrix = frame.adjoint() * *matrix * frame;
      }
      localMatrix = localMatrix * *matrix;
      value = op.getInputQubit(0);
    }
  }
  double phase = 0;
  const auto emit = [&](UnitaryOpInterface op, unsigned side, bool before,
                        Matrix2x2 matrix) {
    const auto index = op.isSingleQubit() ? 0 : side;
    auto qubit = before ? op.getInputQubit(index) : op.getOutputQubit(index);
    if (before) {
      rewriter.setInsertionPoint(op);
    } else {
      rewriter.setInsertionPointAfter(op);
    }
    auto& use = *qubit.use_begin();
    auto result = decomposition::synthesizeUnitary1QEuler(
        rewriter, end->op.getLoc(), qubit,
        side == 0 || end->target == mqt::PauliAxis::Z
            ? matrix
            : frame * matrix * frame.adjoint(),
        *basis, &phase);
    rewriter.modifyOpInPlace(use.getOwner(), [&] { use.set(result); });
  };
  if (other) {
    emit(start->op, input, !reverse, ZOp::getUnitaryMatrix());
  }
  if (turn != nullptr) {
    const auto s =
        reverse ? SdgOp::getUnitaryMatrix() : SOp::getUnitaryMatrix();
    const auto u = reverse ? localMatrix.adjoint() : localMatrix;
    emit(end->op, 1 - wire, reverse, flip ? s.adjoint() : s);
    emit(reverse ? turn->last : turn->first, wire, !reverse, s);
    emit(end->op, wire, reverse, u * s.adjoint() * u.adjoint());
    end->invalidate();
  } else {
    if (flip) {
      emit(end->op, 1 - wire, reverse, ZOp::getUnitaryMatrix());
    }
    end->erase(rewriter);
  }
  decomposition::emitGPhaseIfNeeded(rewriter, start->op.getLoc(), phase);
  start->erase(rewriter);
  return true;
}

static void scanInterval(PauliInterval& edge, CtrlOp gate, unsigned i,
                         mqt::PauliAxis axis, bool numeric,
                         llvm::SpecificBumpPtrAllocator<PauliTurn>& turns) {
  using enum mqt::PauliAxis;
  edge = {};
  edge.valid = true;
  auto wire = gate.getOutputQubit(i);
  auto* user = *wire.user_begin();
  PauliTurn turn;

  while (user->getBlock() == gate->getBlock() && !isa<CtrlOp>(user)) {
    auto op = dyn_cast<UnitaryOpInterface>(user);
    if (turn.first || getCommutingAxis(user) != axis) {
      const auto matrix = numeric ? oneQubitRunMemberMatrix(op) : std::nullopt;
      if (!matrix) {
        break;
      }
      if (!turn.first) {
        turn.first = op;
      }
      turn.last = op;
      turn.matrix.premultiplyBy(*matrix);
    }
    wire = op.getOutputForInput(wire);
    user = *wire.user_begin();
  }
  if (user->getBlock() != gate->getBlock() || !isa<CtrlOp>(user)) {
    return;
  }
  if (turn.first) {
    if (axis != Z) {
      const auto frame = decomposition::pauliFrame(axis);
      turn.matrix = frame.adjoint() * turn.matrix * frame;
    }
    if (std::abs(turn.matrix(0, 0)) <= MATRIX_TOLERANCE) {
      edge.flip = true;
    } else if (std::abs(turn.matrix(1, 0)) > MATRIX_TOLERANCE) {
      if (std::abs(std::norm(turn.matrix(0, 0)) - 0.5) <= MATRIX_TOLERANCE) {
        turn.before = gate;
        turn.after = cast<CtrlOp>(user);
        edge.turn = std::construct_at(turns.Allocate(), turn);
      }
      edge.split = true;
    }
  }
  edge.next = &*wire.use_begin();
}

/// Give each stretch of wire preserving the same Pauli a distinct ID.
/// Two controlled Paulis on the same segments cancel exactly.
static bool reducePairs(MutableArrayRef<PauliGate> gates,
                        llvm::SpecificBumpPtrAllocator<PauliTurn>& turns,
                        IRRewriter& rewriter, const CompilerTarget* target,
                        const CompilerTarget::SynthesisBasis* basis) {
  using enum mqt::PauliAxis;
  using Key = SmallVector<size_t, 2>;
  struct Fold {
    PauliGate* first;
    PauliGate* last;
    unsigned wire;
    PauliTurn* turn;
  };
  SmallVector<Fold> folds;
  DenseMap<OpOperand*, PauliSegment> active;
  // Pending keys live for one sweep.
  llvm::BumpPtrAllocator keys;
  DenseMap<ArrayRef<size_t>, PauliGate*> pending(gates.size());
  // Preserve fanout for placement. Removing a pair across another edge
  // on a control can break a cheaper joint decomposition.
  const bool routing =
      target != nullptr && target->connectivityKind() !=
                               CompilerTarget::Connectivity::Kind::AllToAll;
  size_t next = 0;
  bool changed = false;
  for (auto& endpoint : gates) {
    auto gate = endpoint.op;
    const auto targetAxis = endpoint.target;
    const bool candidate = endpoint.candidate;
    if (!candidate && active.empty()) {
      continue;
    }
    endpoint.negative = {};
    endpoint.taken = false;
    endpoint.previous = {};
    const bool numeric = basis != nullptr && candidate;
    Key key;
    SmallVector<std::pair<unsigned, PauliTurn*>, 2> incoming;
    bool continues = true;
    bool crossesTurn = false;
    for (auto [i, input] : llvm::enumerate(gate->getOpOperands())) {
      const bool control = i < gate.getNumControls();
      const auto axis = control ? Z : targetAxis;
      PauliSegment segment;
      if (auto it = active.find(&input); it != active.end()) {
        if (it->second.axis == axis) {
          segment = it->second;
        }
        if (numeric) {
          endpoint.previous[i] = it->second.edge;
        }
        active.erase(it);
      }
      if (!candidate && (segment.id == 0 || (routing && control))) {
        continue;
      }
      if (segment.id == 0) {
        segment.id = ++next;
        segment.axis = axis;
      }
      if (candidate) {
        key.push_back(segment.id);
        if (numeric) {
          endpoint.negative[i] = segment.negative;
          if (segment.turn != nullptr) {
            incoming.emplace_back(i, segment.turn);
          }
        }
      }
      PauliInterval scratch;
      auto& edge = numeric ? endpoint.edges[i] : scratch;
      if (!edge.valid) {
        scanInterval(edge, gate, i, axis, numeric, turns);
      }
      if (edge.next == nullptr) {
        continues = false;
        continue;
      }
      segment.edge = numeric ? &edge : nullptr;
      segment.negative = segment.negative != edge.flip;
      if (edge.split) {
        segment.turn = edge.turn;
        if (crossesTurn || segment.turn == nullptr) {
          continues = false;
        }
        crossesTurn = true;
        if (segment.turn != nullptr) {
          segment.turn->prior = segment.id;
          segment.turn->used = false;
        }
        segment.id = ++next;
      }
      active.try_emplace(edge.next, segment);
    }
    if (!candidate) {
      continue;
    }
    // A turn starts a new segment. A match across it requires the
    // other wire to keep its segment, even when the CZ inputs swap.
    endpoint.control = key.front();
    llvm::sort(key.begin(), targetAxis == Z ? key.end() : key.end() - 1);
    if (auto it = pending.find(key); it != pending.end()) {
      auto* first = it->second;
      pending.erase(it);
      changed |= foldPair(rewriter, first, &endpoint, basis);
      continue;
    }
    for (auto& [i, turn] : incoming) {
      Key before = key;
      before[endpoint.control == key.front() ? i : 1 - i] = turn->prior;
      if (targetAxis == Z && before.front() > before.back()) {
        std::swap(before.front(), before.back());
      }
      if (auto* first = pending.lookup(before);
          first != nullptr &&
          (turn->after == gate || turn->before == first->op)) {
        folds.push_back({
            .first = first,
            .last = &endpoint,
            .wire = i,
            .turn = turn,
        });
      }
    }
    if (continues) {
      pending.try_emplace(ArrayRef(key).copy(keys), &endpoint);
    }
  }
  // Prefer exact cancellations. A turn shared by two matches can only be
  // used once because the first correction changes its local matrix.
  for (auto& [first, last, wire, turn] : folds) {
    if (!first->taken && !last->taken && !turn->used &&
        foldPair(rewriter, first, last, basis, wire, turn)) {
      turn->used = true;
      changed = true;
    }
  }
  return changed;
}

static bool simplifyPairs(Block& block, IRRewriter& rewriter, bool multi,
                          const CompilerTarget* target,
                          const CompilerTarget::SynthesisBasis* basis) {
  SmallVector<PauliGate, 0> gates;
  // Reset propagation can reduce a Toffoli to a CX. Match those
  // terms before decomposition obscures their common target.
  const bool foldCX = multi && !block.getOps<ResetOp>().empty();
  for (auto gate : block.getOps<CtrlOp>()) {
    if (multi && !foldCX && gates.empty() && gate.getNumControls() < 2) {
      continue;
    }
    auto* body = getSingleTargetGate(gate);
    const auto axis =
        body != nullptr ? getCommutingAxis(body) : mqt::PauliAxis::I;
    const bool single = gate.getNumControls() == 1;
    const bool cx = foldCX && single && isa_and_present<XOp>(body);
    const bool candidate =
        (multi ? gate.getNumControls() >= 2 || cx : single) &&
        isa_and_present<XOp, YOp, ZOp>(body) &&
        gate->getDiscardableAttrs().empty() &&
        body->getDiscardableAttrs().empty() &&
        (target == nullptr || !target->supports(gate));
    if (candidate || !gates.empty()) {
      gates.push_back({gate, axis, candidate});
    }
  }
  // Corrections and cancellations can join previously separate local runs.
  // Each successful sweep strictly reduces the number of controlled gates.
  bool changed = false;
  // Unchanged intervals keep their turns across sweeps.
  llvm::SpecificBumpPtrAllocator<PauliTurn> turns;
  while (gates.size() > 1 &&
         reducePairs(gates, turns, rewriter, target, basis)) {
    changed = true;
    if (basis == nullptr) {
      break;
    }
    llvm::erase_if(gates, [](const auto& entry) { return !entry.op; });
  }
  return changed;
}

void cancelMultiControlledPairs(Block& block, IRRewriter& rewriter,
                                const CompilerTarget* target) {
  simplifyPairs(block, rewriter, /*multi=*/true, target, nullptr);
}

bool cancelCommutingPairs(ModuleOp moduleOp,
                          const CompilerTarget::SynthesisBasis* basis) {
  if (mqt::usesVirtualCZ(moduleOp)) {
    return false;
  }
  bool changed = false;
  IRRewriter rewriter(moduleOp.getContext());
  for (auto function : moduleOp.getOps<func::FuncOp>()) {
    function.walk<WalkOrder::PreOrder>([&](Block* block) {
      if (isa<CtrlOp, InvOp, PowOp>(block->getParentOp()) ||
          mayBeGraphRegion(*block->getParent())) {
        return WalkResult::skip();
      }
      changed |=
          simplifyPairs(*block, rewriter, /*multi=*/false, nullptr, basis);
      return WalkResult::advance();
    });
  }
  return changed;
}

} // namespace mlir::qco
