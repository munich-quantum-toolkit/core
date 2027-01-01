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
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/GlobalPhaseNormalization.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Euler.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Pauli.h"
#include "mqt/Dialect/QCO/Transforms/Decomposition/Weyl.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/NativeCost.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/SingleQubitFusion.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/Layout.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/Pauli.h"
#include "mqt/Support/RandomSeed.h"

#include "mlir/Dialect/Arith/IR/Arith.h" // IWYU pragma: keep (Passes.h.inc)
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/FoldUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/xxhash.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace mlir::qco {

using decomposition::countUnitary2QWeyl;
using decomposition::decomposeUnitary2QWeyl;
using decomposition::emitUnitary2QWeyl;

#define GEN_PASS_DEF_TARGETNATIVESYNTHESIS
#define GEN_PASS_DEF_VERIFYTARGETCONFORMANCE
#define GEN_PASS_DEF_FUSETWOQUBITGATES
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {

/// Composed unitary and metadata for a fusable two-qubit run.
struct FusableTwoQubitRun {
  SmallVector<UnitaryOpInterface> ops; ///< Members in dependency order.
  Matrix4x4 composed = Matrix4x4::identity();
  size_t numTwoQ = 0; ///< Number of two-qubit members.
  Value tailA;        ///< Current output wires of the run's tail.
  Value tailB;
};

} // namespace

// --- Run membership ------------------------------------------------------- //

/// Rewrite modifier shells at top level and skip the gates inside their bodies.
static bool isWalkableUnitaryShell(Operation* op) {
  return !isa<BarrierOp, GPhaseOp>(op) &&
         op->getParentOfType<CtrlOp, InvOp, PowOp>() == nullptr;
}

static Operation* singleControlledGate(Operation* operation) {
  auto controlled = dyn_cast<CtrlOp>(operation);
  if (!controlled || controlled.getNumControls() != 1 ||
      controlled.getNumTargets() != 1) {
    return nullptr;
  }
  if (auto* gate = getSingleTargetGate(controlled)) {
    return gate;
  }
  return mqt::getSoleBodyUnitary<UnitaryOpInterface>(*controlled.getBody())
      .getOperation();
}

using Coordinates = std::array<double, 3>;
static constexpr double QUARTER_PI = std::numbers::pi / 4.;
// The Weyl chamber vertices have zero to three nonzero coordinates.
// Multiplying by SWAP reflects vertex i to vertex 3 - i.
static constexpr std::array WEYL_VERTICES{
    Coordinates{},
    Coordinates{QUARTER_PI, 0., 0.},
    Coordinates{QUARTER_PI, QUARTER_PI, 0.},
    Coordinates{QUARTER_PI, QUARTER_PI, QUARTER_PI},
};

/// SWAP exchanges the middle two rows or columns of the run matrix.
static void applySwap(Matrix4x4& matrix, WireDirection direction) {
  for (size_t i = 0; i < Matrix4x4::DIM; ++i) {
    if (direction == WireDirection::Forward) {
      std::swap(matrix(1, i), matrix(2, i));
    } else {
      std::swap(matrix(i, 1), matrix(i, 2));
    }
  }
}

/// Local basis changes preserve these interactions. In particular every
/// controlled reflection is locally equivalent to CX.
static std::optional<uint8_t> getWeylVertex(Operation* op, Operation* inner) {
  if (isa<SWAPOp>(op)) {
    return 3;
  }
  if (isa<iSWAPOp>(op)) {
    return 2;
  }
  if (isa<ECROp>(op) || isa_and_present<XOp, YOp, ZOp, HOp>(inner)) {
    return 1;
  }
  return std::nullopt;
}

static std::optional<uint8_t> getWeylVertex(Operation* op) {
  return getWeylVertex(op, singleControlledGate(op));
}

std::optional<Matrix2x2> oneQubitRunMemberMatrix(UnitaryOpInterface unitary) {
  if (!unitary || !unitary.isSingleQubit() ||
      !isWalkableUnitaryShell(unitary.getOperation())) {
    return std::nullopt;
  }
  return unitary.getUnitaryMatrix<Matrix2x2>();
}

/// Return the constant matrix when `unitary` is a two-qubit run member.
static std::optional<Matrix4x4>
twoQubitRunMemberMatrix(UnitaryOpInterface unitary) {
  if (!unitary || !unitary.isTwoQubit() ||
      !isWalkableUnitaryShell(unitary.getOperation())) {
    return std::nullopt;
  }
  return unitary.getUnitaryMatrix<Matrix4x4>();
}

// --- Wire navigation ------------------------------------------------------ //

/// Qubit linearity gives each run tail a single consumer.
static UnitaryOpInterface uniqueUnitaryUser(Value wire) {
  return dyn_cast<UnitaryOpInterface>(*wire.user_begin());
}

// Reject unrelated users before looking up the unitary interface.
static UnitaryOpInterface localGate(Operation* op) {
  if (op == nullptr || op->getNumResults() != 1 ||
      !isa<QubitType>(op->getResult(0).getType()) || isa<BarrierOp>(op)) {
    return {};
  }
  return dyn_cast<UnitaryOpInterface>(op);
}

/// Follow numeric one-qubit gates back to the operation that starts the wire.
static UnitaryOpInterface previousRunBoundary(Value wire) {
  auto gate = wire.getDefiningOp<UnitaryOpInterface>();
  while (oneQubitRunMemberMatrix(gate)) {
    gate = gate.getInputQubit(0).getDefiningOp<UnitaryOpInterface>();
  }
  return gate;
}

// A fixed-cost pair needs another entangler on the same wires for
// fusion to save gates. Check this before composing any matrices.
static bool canRejoin(UnitaryOpInterface head) {
  const auto nextPair = [](Value wire) {
    auto* op = *wire.user_begin();
    while (auto gate = localGate(op)) {
      op = *gate.getOutputQubit(0).user_begin();
    }
    return op;
  };
  auto* next = nextPair(head.getOutputQubit(0));
  return next->getNumResults() == 2 &&
         next == nextPair(head.getOutputQubit(1)) &&
         isa<UnitaryOpInterface>(next);
}

static bool feedsFromSameTwoQubitRun(UnitaryOpInterface op) {
  auto gate = previousRunBoundary(op.getInputQubit(0));
  return gate && gate.isTwoQubit() &&
         gate == previousRunBoundary(op.getInputQubit(1)) &&
         twoQubitRunMemberMatrix(gate).has_value();
}

bool preservesRunCost(UnitaryOpInterface gate, bool& requiresIdentity) {
  auto ctrl = dyn_cast<CtrlOp>(gate.getOperation());
  if (!ctrl || ctrl.getNumControls() != 1) {
    return !feedsFromSameTwoQubitRun(gate);
  }
  Value control = ctrl.getInputControl(0);
  auto prev = control.getDefiningOp<CtrlOp>();
  if (prev && prev == ctrl.getInputTarget(0).getDefiningOp()) {
    // Same-direction neighbours may cancel and join runs on other wires.
    if (prev.getNumControls() != 1 || prev.getOutputControl(0) == control ||
        feedsFromSameTwoQubitRun(prev) || canRejoin(gate)) {
      return false;
    }
    const auto first = twoQubitRunMemberMatrix(prev);
    const auto last = twoQubitRunMemberMatrix(gate);
    if (!first || !last) {
      return false;
    }
    auto product = last->reorderForQubits(1, 0) * *first;
    if (product.isIdentity()) {
      return false;
    }
    // Two controlled gates cost at most two entanglers. With SWAP the
    // largest Weyl coordinate is pi/4, so a second nonzero one rules out
    // a cheaper synthesis on any of the allowed bases.
    applySwap(product, WireDirection::Forward);
    const auto coords =
        decomposition::TwoQubitWeylDecomposition::weylCoordinates(
            product, decomposition::WEYL_DEFAULT_FIDELITY);
    requiresIdentity = true;
    return coords && (*coords)[1] > decomposition::WEYL_TOLERANCE;
  }
  while (isDiagonalSingleQubitGate(control.getDefiningOp())) {
    control = control.getDefiningOp<UnitaryOpInterface>().getInputQubit(0);
  }
  prev = control.getDefiningOp<CtrlOp>();
  return (prev && prev.getNumControls() == 1 &&
          prev.getOutputControl(0) == control) ||
         !feedsFromSameTwoQubitRun(gate);
}

// --- Run scanning --------------------------------------------------------- //

/// Appends a two-qubit gate to `run`, composing its matrix.
///
/// The same gate consumes both run tails, in either operand order.
static void absorbTwoQubitIntoRun(FusableTwoQubitRun& run,
                                  UnitaryOpInterface op,
                                  const Matrix4x4& opMatrix) {
  const size_t first = op.getInputQubit(0) == run.tailA ? 0 : 1;
  run.tailA = op.getOutputQubit(first);
  run.tailB = op.getOutputQubit(1 - first);
  run.composed.premultiplyBy(opMatrix.reorderForQubits(first, 1 - first));
  run.ops.push_back(op);
  ++run.numTwoQ;
}

/// Appends a single-qubit gate on run wire `wireIndex` (0 = A, 1 = B).
static void absorbOneQubitIntoRun(FusableTwoQubitRun& run,
                                  UnitaryOpInterface op,
                                  const Matrix2x2& opMatrix,
                                  unsigned wireIndex) {
  run.composed.premultiplyByEmbedded1Q(opMatrix, wireIndex);
  run.ops.push_back(op);
  (wireIndex == 0 ? run.tailA : run.tailB) = op.getOutputQubit(0);
}

/// Walks forward from `head`, composing the run's matrix and metadata.
///
/// Absorbs a following two-qubit gate when it keeps both run wires together,
/// otherwise single-qubit gates on either wire; stops at the first boundary
/// that would split the run's two wires.
static FusableTwoQubitRun scanFusableTwoQubitRun(UnitaryOpInterface head,
                                                 const Matrix4x4& headMatrix) {
  FusableTwoQubitRun run;
  run.composed = headMatrix;
  run.tailA = head.getOutputQubit(0);
  run.tailB = head.getOutputQubit(1);
  run.ops.push_back(head);
  run.numTwoQ = 1;

  while (true) {
    auto* a = *run.tailA.user_begin();
    auto* b = *run.tailB.user_begin();
    if (a == b) {
      auto gate = dyn_cast<UnitaryOpInterface>(a);
      auto matrix = twoQubitRunMemberMatrix(gate);
      if (!matrix) {
        break;
      }
      absorbTwoQubitIntoRun(run, gate, *matrix);
      continue;
    }
    auto nextA = localGate(a);
    auto nextB = localGate(b);
    if (auto matrixA = oneQubitRunMemberMatrix(nextA)) {
      // Gates on distinct wires in the same block commute.
      if (nextB && nextA->getBlock() != nextB->getBlock() &&
          oneQubitRunMemberMatrix(nextB)) {
        break;
      }
      absorbOneQubitIntoRun(run, nextA, *matrixA, 0);
    } else if (auto matrixB = oneQubitRunMemberMatrix(nextB)) {
      absorbOneQubitIntoRun(run, nextB, *matrixB, 1);
    } else {
      break;
    }
  }
  return run;
}

/// Erases all run members, successors first so each is dead when erased.
static void eraseFusableRun(RewriterBase& rewriter,
                            const FusableTwoQubitRun& run) {
  for (auto member : llvm::reverse(run.ops)) {
    rewriter.eraseOp(member);
  }
}

namespace {

using SiteId = CompilerTarget::SiteId;
/// A runtime-selected wire has no statically known site.
inline constexpr SiteId DYNAMIC_SITE = -1;
using SiteMap = DenseMap<Value, SiteId>;

} // namespace

/// Resolve input sites, leaving runtime selections marked as dynamic.
static SmallVector<SiteId, 2> getOperationSites(OperandRange wires,
                                                const SiteMap* sites) {
  SmallVector<SiteId, 2> result;
  if (sites != nullptr && !sites->empty()) {
    for (Value wire : wires) {
      auto found = sites->find(wire);
      if (found == sites->end()) {
        return {};
      }
      result.push_back(found->second);
    }
  }
  return result;
}

static std::optional<ArrayRef<SiteId>> knownSites(ArrayRef<SiteId> sites) {
  return sites.empty() || llvm::is_contained(sites, DYNAMIC_SITE)
             ? std::nullopt
             : std::optional{sites};
}

/// Propagate exact sites, rejecting unknown inputs or inconsistent joins.
static LogicalResult propagateSites(ValueRange inputs, ValueRange outputs,
                                    SiteMap& sites) {
  if (inputs.size() != outputs.size()) {
    return failure();
  }
  for (auto [input, output] : llvm::zip_equal(inputs, outputs)) {
    auto found = sites.find(input);
    if (found == sites.end()) {
      return failure();
    }
    const auto site = found->second;
    const auto [position, inserted] = sites.try_emplace(output, site);
    if (!inserted && position->second != site) {
      return failure();
    }
  }
  return success();
}

static void reorderTwoQubitOperation(IRRewriter& rewriter,
                                     UnitaryOpInterface unitary) {
  auto* operation = unitary.getOperation();
  auto inputs = unitary.getInputQubits();
  auto& firstUse = *unitary.getOutputQubit(0).use_begin();
  auto& secondUse = *unitary.getOutputQubit(1).use_begin();
  rewriter.modifyOpInPlace(operation, [&] {
    auto first = inputs[0];
    operation->setOperand(inputs.getBeginOperandIndex(), inputs[1]);
    operation->setOperand(inputs.getBeginOperandIndex() + 1, first);
  });
  rewriter.modifyOpInPlace(firstUse.getOwner(),
                           [&] { firstUse.set(unitary.getOutputQubit(1)); });
  rewriter.modifyOpInPlace(secondUse.getOwner(),
                           [&] { secondUse.set(unitary.getOutputQubit(0)); });
}

static LogicalResult verifyTopology(Operation* operation,
                                    ArrayRef<SiteId> sites,
                                    const CompilerTarget& target) {
  if (sites.size() != 2 || isa<BarrierOp>(operation)) {
    return success();
  }
  const auto first = target.vertexForSite(sites[0]);
  const auto second = target.vertexForSite(sites[1]);
  if (first && second && target.areAdjacent(*first, *second)) {
    return success();
  }
  return operation->emitError(
      "two-qubit operation does not fit target topology");
}

/// The check may reorder the operation and its corresponding sites.
using PlacementCheck =
    function_ref<LogicalResult(Operation*, MutableArrayRef<SiteId>)>;

/// Propagate sites through wires and check agreement at regional joins.
static FailureOr<SiteMap> collectStaticSites(Operation* root, bool indexed,
                                             PlacementCheck check,
                                             bool retain = true) {
  SiteMap sites;
  auto result = root->walk([&](Operation* operation, const WalkStage& stage) {
    const auto badSites = [&] {
      operation->emitError("target compilation requires known, consistent "
                           "static sites across branches and loop backedges");
      return WalkResult::interrupt();
    };
    if (auto wire = dyn_cast<WireOpInterface>(operation);
        wire && !isa<IfOp, IndexSwitchOp>(operation)) {
      auto inputs = wire.getInputQubits();
      SmallVector<SiteId, 2> placement;
      for (Value input : inputs) {
        auto found = sites.find(input);
        if (found == sites.end()) {
          return badSites();
        }
        placement.push_back(found->second);
        // Each wire has one use. Keep block arguments for loop backedges.
        if (!retain && !isa<BlockArgument>(input)) {
          sites.erase(found);
        }
      }
      if (failed(check(operation, placement))) {
        return WalkResult::interrupt();
      }
      for (auto [output, site] :
           llvm::zip_equal(wire.getOutputQubits(), placement)) {
        sites.try_emplace(output, site);
      }
      return WalkResult::skip();
    }
    if (auto function = dyn_cast<FunctionOpInterface>(operation);
        function &&
        llvm::any_of(function.getArgumentTypes(), isQubitOrTensor)) {
      function.emitError()
          << "target compilation requires quantum function inputs to be "
             "assigned to qco.static target sites";
      return WalkResult::interrupt();
    }
    if (isa<AllocOp, qtensor::AllocOp>(operation)) {
      operation->emitError()
          << "target compilation requires qubits to be assigned to "
             "qco.static target sites";
      return WalkResult::interrupt();
    }
    if (auto staticOp = dyn_cast<StaticOp>(operation)) {
      sites.try_emplace(staticOp.getQubit(), staticOp.getIndex());
      return failed(check(operation, {})) ? WalkResult::interrupt()
                                          : WalkResult::advance();
    }
    if (indexed &&
        isa<qtensor::FromElementsOp, qtensor::SplitOp, qtensor::JoinOp,
            qtensor::ExtractOp, qtensor::InsertOp>(operation)) {
      for (auto input : getQubitValues(operation->getOperands(), true)) {
        if (!sites.contains(input)) {
          operation->emitError("indexed tensor operands must originate from "
                               "placed qubits");
          return WalkResult::interrupt();
        }
      }
      for (auto output : operation->getResults()) {
        sites.try_emplace(output, DYNAMIC_SITE);
      }
    } else if (isa<IfOp, IndexSwitchOp, scf::ForOp, scf::WhileOp>(operation)) {
      const auto propagateQubits = [&](ValueRange inputs, ValueRange outputs) {
        return succeeded(propagateSites(getQubitValues(inputs, indexed),
                                        getQubitValues(outputs, indexed),
                                        sites))
                   ? WalkResult::advance()
                   : badSites();
      };
      if (!stage.isBeforeAllRegions()) {
        auto& region = operation->getRegion(stage.getNextRegion() - 1);
        auto yielded = region.front().getTerminator()->getOperands();
        if (isa<scf::ForOp>(operation) &&
            propagateQubits(yielded, region.getArguments()).wasInterrupted()) {
          return WalkResult::interrupt();
        }
        auto outputs = isa<scf::WhileOp>(operation) && stage.isAfterRegion(1)
                           ? ValueRange(operation->getRegion(0).getArguments())
                           : ValueRange(operation->getResults());
        if (propagateQubits(yielded, outputs).wasInterrupted()) {
          return WalkResult::interrupt();
        }
      }
      if (!stage.isAfterAllRegions()) {
        auto& region = operation->getRegion(stage.getNextRegion());
        if (!region.hasOneBlock()) {
          operation->emitError("target compilation requires single-block "
                               "structured control flow");
          return WalkResult::interrupt();
        }
        auto inputs =
            isa<scf::WhileOp>(operation) && stage.isBeforeRegion(1)
                ? operation->getRegion(0).front().getTerminator()->getOperands()
                : operation->getOperands();
        return propagateQubits(inputs, region.getArguments());
      }
    }
    return WalkResult::advance();
  });
  return result.wasInterrupted() ? FailureOr<SiteMap>{failure()}
                                 : std::move(sites);
}

static bool isOperandSwapInvariant(UnitaryOpInterface unitary) {
  Operation* operation = unitary.getOperation();
  if (isa<SWAPOp, iSWAPOp, RXXOp, RYYOp, RZZOp, XXMinusYYOp>(operation)) {
    return true;
  }
  if (isa<XXPlusYYOp>(operation)) {
    return mqt::valueToConstantDouble(unitary.getParameter(1)) == 0.;
  }
  // A controlled phase shift only changes the |11> amplitude.
  return isa_and_present<POp, ZOp, SOp, SdgOp, TOp, TdgOp>(
      singleControlledGate(operation));
}

/// Only operand-swap-invariant operations may use reversed native support.
static std::optional<bool> nativeOrientation(UnitaryOpInterface operation,
                                             const CompilerTarget& target,
                                             NativeCostAnalysis::Sites sites) {
  if (sites ? target.supports(operation.getOperation(), *sites)
            : target.supports(operation.getOperation())) {
    return false;
  }
  if (sites && operation.isTwoQubit() && isOperandSwapInvariant(operation) &&
      target.supports(operation.getOperation(),
                      std::array{(*sites)[1], (*sites)[0]})) {
    return true;
  }
  return std::nullopt;
}

/// Hashes only accelerate lookup.
///
/// Bitwise equality below keeps collisions, signed zeros, and non-finite
/// numerical failures from producing false hits.
static uint64_t matrixHash(const Matrix4x4& matrix) {
  return llvm::xxh3_64bits(reinterpret_cast<const uint8_t*>(matrix.data.data()),
                           sizeof(matrix.data));
}

static bool sameMatrix(const Matrix4x4& a, const Matrix4x4& b) {
  const auto aBytes = std::as_bytes(std::span(a.data));
  const auto bBytes = std::as_bytes(std::span(b.data));
  return std::memcmp(aBytes.data(), bBytes.data(), aBytes.size()) == 0;
}

static std::optional<NativeCostAnalysis::Selection>
selectWeyl(const CompilerTarget& target, NativeCostAnalysis::Sites sites,
           Coordinates coordinates);

std::unique_ptr<const NativeCostTable>
NativeCostTable::precompute(Operation* root, uint64_t seed,
                            const CompilerTarget* target) {
  auto result = std::make_unique<NativeCostTable>();
  result->seed_ = seed;
  result->target_ = target;
  if (target != nullptr) {
    NativeCostAnalysis analysis(seed);
    const bool uniform = target->hasUniformRoutingCosts();
    // A native CZ may be listed in just one direction per edge. Check a
    // legal pair so that synthesis can also consider the reverse direction.
    std::optional<std::array<CompilerTarget::SiteId, 2>> sites;
    if (uniform && !target->interactionCouplings().empty()) {
      const auto [a, b] = target->interactionCouplings().front();
      sites = std::array{a, b};
      for (const auto& [i, vertex] : llvm::enumerate(WEYL_VERTICES)) {
        if (const auto choice = selectWeyl(*target, sites, vertex)) {
          result->vertexCosts_[i] = choice->count;
        }
      }
    }

    DenseMap<uint64_t, const Matrix4x4*> index;
    root->walk([&](UnitaryOpInterface unitary) {
      const auto matrix = twoQubitRunMemberMatrix(unitary);
      if (!matrix) {
        // Runtime rotations split a numeric run but still have a fixed
        // entangler count when all routing edges support the same gates.
        if (uniform && unitary.isTwoQubit()) {
          result->gates_.try_emplace(
              unitary.getOperation(),
              Gate{.cost = analysis.operationCost(unitary, *target, sites)});
        }
        return;
      }
      auto& cached = index[matrixHash(*matrix)];
      if (cached == nullptr) {
        cached = &result->matrices_.emplace_back(*matrix);
      } else if (!sameMatrix(*matrix, *cached)) {
        return;
      }
      Gate gate{
          .matrix = cached,
          .weylVertex = getWeylVertex(unitary.getOperation()),
      };
      if (uniform) {
        gate.cost = analysis.operationCost(unitary, *target, sites, &*matrix);
        gate.isolated = unitary.getInputQubit(0).getDefiningOp() !=
                            unitary.getInputQubit(1).getDefiningOp() &&
                        *unitary.getOutputQubit(0).user_begin() !=
                            *unitary.getOutputQubit(1).user_begin();
      }
      result->gates_.try_emplace(unitary.getOperation(), gate);
    });
  }
  // Budget for either wire order and adjoining SWAPs. Cap slot storage
  // on large circuits and allocate each matrix only on demand.
  constexpr size_t limit = 1U << 17U;
  const auto slots =
      std::bit_ceil(std::min<size_t>(limit, 8 * result->gates_.size() + 64));
  result->slots_ = std::vector<Slot>(slots);
  return result;
}

NativeCostTable::RecordedPair
NativeCostTable::recordedPair(Operation* op) const {
  auto it = gates_.find(op);
  if (it == gates_.end() || !it->second.isolated || !it->second.cost) {
    return nullptr;
  }
  return &it->second;
}

const std::optional<decomposition::TwoQubitNativeDecomposition>&
NativeCostAnalysis::decompose(const Matrix4x4& matrix,
                              CompilerTarget::Entangler entangler,
                              function_ref<bool(size_t)> improves) {
  std::optional<decomposition::TwoQubitWeylDecomposition> weyl;
  return cachedDecompose(matrix, entangler, weyl, improves);
}

const std::optional<decomposition::TwoQubitNativeDecomposition>&
NativeCostAnalysis::cachedDecompose(
    const Matrix4x4& matrix, CompilerTarget::Entangler entangler,
    std::optional<decomposition::TwoQubitWeylDecomposition>& weyl,
    function_ref<bool(size_t)> improves) {
  static const std::optional<decomposition::TwoQubitNativeDecomposition>
      UNAVAILABLE;
  const auto accepted = [&](const auto& native) -> const auto& {
    return native && improves && !improves(native->steps.size()) ? UNAVAILABLE
                                                                 : native;
  };
  if (decompositions_.empty()) {
    decompositions_.resize(CACHE_SIZE);
  }
  const auto hash = matrixHash(matrix) ^
                    (static_cast<uint64_t>(entangler.gate) << 1U) ^
                    static_cast<uint64_t>(entangler.angles);
  auto& entry = decompositions_[hash % CACHE_SIZE];
  if (entry && entry->entangler == entangler &&
      sameMatrix(entry->matrix, matrix)) {
    return accepted(entry->native);
  }
  if (improves) {
    const auto canonical = coordinates(matrix, &weyl);
    if (!canonical || !improves(countUnitary2QWeyl(*canonical, entangler))) {
      return UNAVAILABLE;
    }
  }
  if (!weyl) {
    weyl = decomposition::TwoQubitWeylDecomposition::create(
        matrix, decomposition::WEYL_DEFAULT_FIDELITY, seed_);
  }
  entry.emplace(matrix, entangler,
                weyl ? decomposeUnitary2QWeyl(*weyl, entangler, seed_)
                     : std::nullopt);
  return entry->native;
}

std::optional<std::array<double, 3>> NativeCostAnalysis::coordinates(
    const Matrix4x4& matrix,
    std::optional<decomposition::TwoQubitWeylDecomposition>* computed) {
  const auto hash = matrixHash(matrix);
  const auto compute = [&]() -> std::optional<Coordinates> {
    // Counting needs only the coordinates, not the local factors.
    if (computed == nullptr) {
      return decomposition::TwoQubitWeylDecomposition::weylCoordinates(
          matrix, decomposition::WEYL_DEFAULT_FIDELITY, seed_);
    }
    *computed = decomposition::TwoQubitWeylDecomposition::create(
        matrix, decomposition::WEYL_DEFAULT_FIDELITY, seed_);
    return *computed ? std::optional{(*computed)->coordinates()} : std::nullopt;
  };
  if (shared_ != nullptr && shared_->seed_ == seed_ &&
      !shared_->slots_.empty()) {
    // The first matrix in a slot publishes an immutable result. A hash
    // collision falls back to the trial-local cache below.
    auto& slot = shared_->slots_[hash & (shared_->slots_.size() - 1)];
    std::call_once(slot.once, [&] {
      slot.entry = std::make_unique<NativeCostTable::Entry>(matrix, compute());
    });
    if (sameMatrix(slot.entry->matrix, matrix)) {
      return slot.entry->coordinates;
    }
  }
  if (coordinates_.empty()) {
    // Pair scoring tries up to nine axis combinations per pair. Routing
    // already has a shared table and only needs a small collision buffer.
    coordinates_.resize(shared_ != nullptr ? CACHE_SIZE : 512);
  }
  auto& entry = coordinates_[hash % coordinates_.size()];
  if (!entry || !sameMatrix(entry->matrix, matrix)) {
    entry.emplace(matrix, compute());
  }
  return entry->coordinates;
}

using Selection = NativeCostAnalysis::Selection;
using Stage = NativeCostAnalysis::Stage;

// A bounded rotation may need conjugating pulses for a negative angle.
static auto recipeCost(const Selection& recipe) {
  using Angles = CompilerTarget::AngleSupport;
  return std::pair{recipe.count,
                   recipe.entangler.angles == Angles::ZeroToHalfPi};
}

/// Choose an operand order that native synthesis can legalize.
static std::optional<bool> recipeOrder(const CompilerTarget& target,
                                       CompilerTarget::Entangler entangler,
                                       NativeCostAnalysis::Sites sites) {
  if (!sites && target.hasUniformOperationSupport()) {
    return false;
  }
  using enum CompilerTarget::GateKind;
  const bool symmetric = llvm::is_contained(
      {RXX, RYY, RZZ, ISWAP, CZ, SQRTISWAP, CP}, entangler.gate);
  // Static placement can orient a symmetric gate later. Runtime indices cannot.
  if (!sites && symmetric &&
      target.connectivityKind() ==
          CompilerTarget::Connectivity::Kind::Explicit &&
      llvm::is_contained(target.synthesisEntanglers(), entangler)) {
    return false;
  }
  if (sites ? target.supports(entangler, *sites) : target.supports(entangler)) {
    return false;
  }
  if (sites &&
      target.supports(entangler, std::array{(*sites)[1], (*sites)[0]})) {
    // Symmetric recipes retain program order; legalization orders native gates.
    return !symmetric;
  }
  return std::nullopt;
}

static std::optional<Selection> selectEntangler(const CompilerTarget& target,
                                                NativeCostAnalysis::Sites sites,
                                                auto cost) {
  std::optional<Selection> best;
  for (const auto entangler : target.entanglerCandidates()) {
    if (const auto reverse = recipeOrder(target, entangler, sites)) {
      const Selection candidate{entangler, *reverse, cost(entangler)};
      if (!best || recipeCost(candidate) < recipeCost(*best)) {
        best = candidate;
      }
    }
  }
  return best;
}

static std::optional<Selection> selectWeyl(const CompilerTarget& target,
                                           NativeCostAnalysis::Sites sites,
                                           Coordinates coordinates) {
  return selectEntangler(target, sites, [&](auto entangler) {
    return countUnitary2QWeyl(coordinates, entangler);
  });
}

std::optional<Selection>
NativeCostAnalysis::select(const Matrix4x4& matrix,
                           const CompilerTarget& target, Sites sites) {
  // Exchanging both inputs and outputs preserves the Weyl coordinates.
  const auto canonical = coordinates(matrix);
  return canonical ? selectWeyl(target, sites, *canonical) : std::nullopt;
}

std::optional<Selection>
NativeCostAnalysis::select(size_t rotations, const CompilerTarget& target,
                           Sites sites) {
  return selectEntangler(target, sites, [&](auto entangler) {
    if (rotations < 2) {
      return entangler.parameterized() ? rotations : 2 * rotations;
    }
    // A shared Clifford sandwich handles two axes. Three use Cartan,
    // or two sandwiches when the native gate is a square root of iSWAP.
    return entangler.gate == CompilerTarget::GateKind::SQRTISWAP
               ? 2 * (rotations - 1)
               : rotations;
  });
}

std::optional<NativeCostAnalysis::SelectedDecomposition>
NativeCostAnalysis::decompose(const Matrix4x4& matrix,
                              const CompilerTarget& target, Sites sites,
                              function_ref<bool(size_t)> improves,
                              Stage stage) {
  std::array<std::optional<decomposition::TwoQubitWeylDecomposition>, 2> weyl;
  // For emission the local factors depend on operand order. Keep the
  // decomposition for each order and retry the next basis on failure.
  SmallVector<Selection, 10> choices;
  std::array<std::optional<Coordinates>, 2> canonical;
  for (const auto entangler : target.entanglerCandidates()) {
    if (const auto reverse = recipeOrder(target, entangler, sites)) {
      const auto order = static_cast<size_t>(*reverse);
      auto& coords = canonical[order];
      if (!coords) {
        coords = *reverse
                     ? coordinates(matrix.reorderForQubits(1, 0), &weyl[order])
                     : coordinates(matrix, &weyl[order]);
      }
      if (coords) {
        choices.emplace_back(entangler, *reverse,
                             countUnitary2QWeyl(*coords, entangler));
      }
    }
  }
  while (!choices.empty()) {
    auto* const best =
        stage == Stage::BeforeRouting
            ? std::ranges::min_element(choices, {}, &Selection::count)
            : std::ranges::min_element(choices, {}, recipeCost);
    if (improves && !improves(best->count)) {
      return std::nullopt;
    }
    const auto& native = cachedDecompose(
        best->reverse ? matrix.reorderForQubits(1, 0) : matrix, best->entangler,
        weyl[static_cast<size_t>(best->reverse)]);
    if (native) {
      return SelectedDecomposition{.selection = *best, .native = &*native};
    }
    choices.erase(best);
  }
  return std::nullopt;
}

namespace {
struct LocalRotation {
  Matrix2x2 first = Matrix2x2::identity();
  Matrix2x2 second = Matrix2x2::identity();
  double phase = 0.;
};
} // namespace

/// The two factors of P in a rotation exp(-i*theta*P/2).
static LocalRotation pauliProduct(Operation* op, double phase = 0.) {
  const auto first = isa<RXXOp>(op)   ? XOp::getUnitaryMatrix()
                     : isa<RYYOp>(op) ? YOp::getUnitaryMatrix()
                                      : ZOp::getUnitaryMatrix();
  return {
      .first = first,
      .second = isa<RZXOp>(op) ? XOp::getUnitaryMatrix() : first,
      .phase = phase,
  };
}

/// At k*pi, exp(-i*theta*P/2) is a product of local Paulis times a phase.
///
/// For a controlled rotation at 2*k*pi, the phase acts on the control.
static std::optional<LocalRotation> localRotation(Operation* op,
                                                  Operation* inner) {
  using enum mqt::PhaseGate;
  if (isa<RXXOp, RYYOp, RZXOp, RZZOp>(op)) {
    const auto angle = mqt::valueToConstantDouble(
        cast<UnitaryOpInterface>(op).getParameter(0));
    if (!angle) {
      return std::nullopt;
    }
    const auto gate = mqt::classifyPhaseGate(*angle);
    if (gate == Identity) {
      return LocalRotation{.phase = -*angle / 2.};
    }
    if (gate == Z) {
      return pauliProduct(op, -*angle / 2.);
    }
    return std::nullopt;
  }
  if (!isa_and_present<RXOp, RYOp, RZOp, POp>(inner)) {
    return std::nullopt;
  }
  const auto angle = mqt::valueToConstantDouble(
      cast<UnitaryOpInterface>(inner).getParameter(0));
  if (angle && mqt::classifyPhaseGate(*angle) == Identity) {
    if (!isa<POp>(inner) && mqt::classifyPhaseGate(*angle / 2.) == Z) {
      return LocalRotation{.first = ZOp::getUnitaryMatrix()};
    }
    return LocalRotation{};
  }
  return std::nullopt;
}

/// Canonicalization can shorten native controlled U(pi/2, phi, lambda) to U2.
static U2Op nativeControlledU2(Operation* inner, const CompilerTarget& target,
                               NativeCostAnalysis::Sites sites) {
  auto u2 = dyn_cast_if_present<U2Op>(inner);
  if (!u2) {
    return {};
  }
  const auto match = target.findOperation(
      "u", 2, 3,
      [&](size_t index) {
        return index == 0
                   ? std::numbers::pi / 2.
                   : mqt::valueToConstantDouble(u2.getParameter(index - 1));
      },
      sites, 1);
  return match.capability != nullptr ? u2 : U2Op{};
}

std::optional<size_t>
NativeCostAnalysis::matrixCost(const Matrix4x4& matrix,
                               const CompilerTarget& target, Sites sites) {
  const auto choice = select(matrix, target, sites);
  return choice ? std::optional{choice->count} : std::nullopt;
}

size_t NativeCostAnalysis::runCost(const Matrix4x4& matrix, size_t separateCost,
                                   const CompilerTarget& target, Sites sites) {
  const auto fused = matrixCost(matrix, target, sites);
  return fused && *fused < separateCost ? *fused : separateCost;
}

std::optional<size_t>
NativeCostAnalysis::swapCost(const CompilerTarget& target,
                             ArrayRef<CompilerTarget::SiteId> sites) {
  if (target.supportsOperation("swap", 2, 0, sites) ||
      target.supportsOperation("swap", 2, 0, std::array{sites[1], sites[0]})) {
    return 1;
  }
  const auto choice = selectWeyl(target, sites, WEYL_VERTICES.back());
  return choice ? std::optional{choice->count} : std::nullopt;
}

NativeCostTracker::NativeCostTracker(const CompilerTarget& target,
                                     uint64_t seed,
                                     const NativeCostTable* shared,
                                     std::optional<size_t> uniformSwapCost)
    : target_(target), analysis_(seed, shared),
      prepared_(shared != nullptr && shared->target_ == &target &&
                        shared->seed_ == seed
                    ? shared
                    : nullptr),
      uniformSwapCost_(uniformSwapCost), runs_(target.numSites()),
      partners_(target.numSites(), target.numSites()),
      depths_(target.numSites()), trailingGates_(target.numSites()) {}

void NativeCostTracker::reset(WireDirection direction, bool trackTotals) {
  trackTotals_ = trackTotals;
  direction_ = direction;
  std::ranges::fill(partners_, partners_.size());
  std::ranges::fill(depths_, 0);
  std::ranges::fill(trailingGates_, std::nullopt);
  cancellations_.clear();
  count_ = depth_ = 0;
  available_ = true;
}

void NativeCostTracker::charge(size_t cost, size_t a, size_t b) {
  count_ += cost;
  if (cost != 0) {
    depths_[a] = depths_[b] = std::max(depths_[a], depths_[b]) + cost;
    depth_ = std::max(depth_, depths_[a]);
  }
}

size_t NativeCostTracker::vertexCost(size_t a, size_t b, size_t vertex,
                                     size_t separate) const {
  if (prepared_ != nullptr) {
    if (const auto cost = prepared_->vertexCosts_[vertex]) {
      return std::min(*cost, separate);
    }
  }
  const std::array sites{target_.siteForVertex(a), target_.siteForVertex(b)};
  const auto choice = selectWeyl(target_, sites, WEYL_VERTICES[vertex]);
  return choice ? std::min(choice->count, separate) : separate;
}

size_t NativeCostTracker::pendingCost(size_t a, size_t b) {
  const auto& run = runs_[a];
  if (!run.composed) {
    return run.separateCost;
  }
  if (run.weylVertex) {
    return vertexCost(a, b, *run.weylVertex, run.separateCost);
  }
  return analysis_.runCost(
      run.matrix, run.separateCost, target_,
      std::array{target_.siteForVertex(a), target_.siteForVertex(b)});
}

void NativeCostTracker::flush(size_t vertex) {
  trailingGates_[vertex].reset();
  if (partners_[vertex] == partners_.size()) {
    return;
  }
  const size_t partner = partners_[vertex];
  const auto [a, b] = std::minmax(vertex, partner);
  if (trackTotals_) {
    charge(pendingCost(a, b), a, b);
  }
  partners_[a] = partners_[b] = partners_.size();
}

void NativeCostTracker::flush() {
  for (size_t vertex = 0; vertex < partners_.size(); ++vertex) {
    flush(vertex);
  }
}

void NativeCostTracker::appendPair(const Matrix4x4& matrix, size_t cost,
                                   size_t a, size_t b,
                                   std::optional<uint8_t> weylVertex) {
  const auto [first, second] = std::minmax(a, b);
  auto& run = runs_[first];
  if (partners_[a] != b) {
    // A numeric suffix lets synthesis apply the Weyl tolerance even to a
    // single entangling gate. Its local factors leave the coordinates intact.
    const bool composed = direction_ == WireDirection::Backward &&
                          !weylVertex &&
                          (trailingGates_[a] || trailingGates_[b]);
    flush(a);
    flush(b);
    // A standalone SWAP needs no matrix until another gate joins it.
    if (weylVertex != 3) {
      run.matrix = a < b ? matrix : matrix.reorderForQubits(1, 0);
    }
    run.separateCost = cost;
    run.weylVertex = weylVertex;
    run.composed = composed;
    partners_[a] = b;
    partners_[b] = a;
    return;
  }
  if (!run.composed && run.weylVertex == 3) {
    run.matrix = SWAPOp::getUnitaryMatrix();
  }
  auto ordered = a < b ? matrix : matrix.reorderForQubits(1, 0);
  const bool forward = direction_ == WireDirection::Forward;
  // Local rotations only affect the cost between two entangling operations.
  // Multiply them into the earlier matrix, in forward circuit order.
  bool plainSwap = weylVertex == 3;
  for (auto vertex : {first, second}) {
    if (auto& local = trailingGates_[vertex]) {
      auto& earlier = forward ? run.matrix : ordered;
      earlier.premultiplyByEmbedded1Q(*local, vertex == first ? 0 : 1);
      // In reverse traversal the local gate modifies the incoming matrix.
      plainSwap &= forward;
      local.reset();
    }
  }
  if (plainSwap) {
    applySwap(run.matrix, direction_);
  } else {
    run.matrix = forward ? ordered * run.matrix : run.matrix * ordered;
  }
  run.separateCost += cost;
  // Local gates on either side of SWAP do not change the reflected vertex.
  if (run.weylVertex && weylVertex &&
      (run.weylVertex == 3 || weylVertex == 3)) {
    run.weylVertex = 3 - std::min(*run.weylVertex, *weylVertex);
  } else {
    run.weylVertex.reset();
  }
  run.composed = true;
}

void NativeCostTracker::appendSingle(const Matrix2x2& matrix, size_t vertex) {
  if (!available_) {
    return;
  }
  if (direction_ == WireDirection::Forward) {
    const auto partner = partners_[vertex];
    if (partner == partners_.size()) {
      return;
    }
    auto& run = runs_[std::min(vertex, partner)];
    run.composed |= !run.weylVertex;
  }
  auto& gate = trailingGates_[vertex];
  if (!gate) {
    gate = matrix;
  } else {
    *gate =
        direction_ == WireDirection::Forward ? matrix * *gate : *gate * matrix;
  }
}

void NativeCostTracker::appendRecordedPair(NativeCostTable::RecordedPair pair,
                                           size_t a, size_t b) {
  assert(pair && pair->matrix && pair->cost && pair->isolated);
  if (available_) {
    appendPair(*pair->matrix, *pair->cost, a, b, pair->weylVertex);
  }
}

void NativeCostTracker::append(Operation* operation,
                               ArrayRef<size_t> vertices) {
  if (!available_ || cancellations_.erase(operation)) {
    return;
  }
  const auto sites = [&] {
    SmallVector<CompilerTarget::SiteId, 2> result;
    for (size_t vertex : vertices) {
      result.push_back(target_.siteForVertex(vertex));
    }
    return result;
  };
  auto unitary = dyn_cast<UnitaryOpInterface>(operation);
  if (!unitary || isa<BarrierOp>(operation)) {
    size_t depth = 0;
    for (size_t vertex : vertices) {
      flush(vertex);
      depth = std::max(depth, depths_[vertex]);
    }
    for (size_t vertex : vertices) {
      depths_[vertex] = depth;
    }
    if (isa<MeasureOp, ResetOp, DelayOp>(operation) &&
        !target_.supports(operation, sites())) {
      available_ = false;
    }
    return;
  }
  if (unitary.isSingleQubit()) {
    const size_t vertex = vertices.front();
    const auto matrix = oneQubitRunMemberMatrix(unitary);
    // A numeric one-qubit run member has zero native entangler cost
    // whenever a synthesis basis exists. Reuse its matrix for fusion.
    if ((!matrix || !target_.synthesisBasis()) &&
        !analysis_.operationCost(unitary, target_, sites())) {
      available_ = false;
      return;
    }
    if (!matrix) {
      flush(vertex);
    } else {
      appendSingle(*matrix, vertex);
    }
    return;
  }
  const auto gate = prepared_ != nullptr ? prepared_->gates_.lookup(operation)
                                         : NativeCostTable::Gate{};
  const auto computed = gate.matrix != nullptr || gate.cost
                            ? std::nullopt
                            : twoQubitRunMemberMatrix(unitary);
  const auto* twoQubitMatrix = computed ? &*computed : gate.matrix;
  // Inverse pairs must not split a pending run on another pair. Inspect
  // the live neighbors because SWAP insertion can change them.
  if (twoQubitMatrix != nullptr) {
    const auto neighbour = [&](unsigned index) {
      return direction_ == WireDirection::Forward
                 ? *unitary.getOutputQubit(index).user_begin()
                 : unitary.getInputQubit(index).getDefiningOp();
    };
    auto* candidate = neighbour(0);
    if (candidate != nullptr && candidate == neighbour(1)) {
      auto next = dyn_cast<UnitaryOpInterface>(candidate);
      if (auto inverse = twoQubitRunMemberMatrix(next)) {
        const bool reversed =
            direction_ == WireDirection::Forward
                ? next.getInputQubit(0) != unitary.getOutputQubit(0)
                : next.getOutputQubit(0) != unitary.getInputQubit(0);
        if (reversed) {
          inverse = inverse->reorderForQubits(1, 0);
        }
        const auto product = direction_ == WireDirection::Forward
                                 ? *inverse * *twoQubitMatrix
                                 : *twoQubitMatrix * *inverse;
        if (product.isApprox(Matrix4x4::identity())) {
          cancellations_.insert(next.getOperation());
          return;
        }
      }
    }
  }
  const auto cost =
      gate.cost
          ? gate.cost
          : analysis_.operationCost(unitary, target_, sites(), twoQubitMatrix);
  if (!cost) {
    available_ = false;
    return;
  }
  const size_t a = vertices[0];
  const size_t b = vertices[1];
  if (twoQubitMatrix != nullptr) {
    appendPair(*twoQubitMatrix, *cost, a, b,
               gate.matrix != nullptr ? gate.weylVertex
                                      : getWeylVertex(operation));
  } else {
    flush(a);
    flush(b);
    if (trackTotals_) {
      charge(*cost, a, b);
    }
  }
}

void NativeCostTracker::appendSwap(size_t first, size_t second) {
  if (!available_) {
    return;
  }

  auto cost = uniformSwapCost_;
  if (!cost) {
    cost = analysis_.swapCost(target_, std::array{
                                           target_.siteForVertex(first),
                                           target_.siteForVertex(second),
                                       });
  }
  if (!cost) {
    available_ = false;
    return;
  }

  static const auto SWAP = SWAPOp::getUnitaryMatrix();
  appendPair(SWAP, *cost, first, second, /*weylVertex=*/3);
}

void NativeCostTracker::merge(NativeCostTracker& child) {
  child.flush();
  count_ += child.count_;
  depth_ = std::max(depth_, child.depth_);
  available_ = available_ && child.available_;
  trackTotals_ = trackTotals_ && child.trackTotals_;
}

std::optional<std::pair<size_t, size_t>> NativeCostTracker::score() {
  flush();
  return available_ && trackTotals_ ? std::optional(std::pair{count_, depth_})
                                    : std::nullopt;
}

int64_t NativeCostTracker::swapCostAdjustment(size_t first, size_t second,
                                              size_t standaloneCost) {
  if (!available_ || partners_[first] != second) {
    return 0;
  }

  const auto& run = runs_[first];
  const size_t before = pendingCost(first, second) + standaloneCost;
  const auto separate = run.separateCost + standaloneCost;
  size_t after = 0;
  if (run.weylVertex) {
    after = vertexCost(first, second, 3U - *run.weylVertex, separate);
  } else {
    auto matrix = run.matrix;
    applySwap(matrix, direction_);
    after = analysis_.runCost(matrix, separate, target_,
                              std::array{
                                  target_.siteForVertex(first),
                                  target_.siteForVertex(second),
                              });
  }
  return static_cast<int64_t>(after) - static_cast<int64_t>(before);
}

/// Choose local factors for a controlled reflection or SWAP.
static decomposition::TwoQubitNativeDecomposition
controlledFactors(IRRewriter& rewriter, UnitaryOpInterface op, Operation* inner,
                  const CompilerTarget::SynthesisBasis& basis) {
  using Gate = CompilerTarget::GateKind;
  using Basis = CompilerTarget::SingleQubitBasis;
  const auto id = Matrix2x2::identity();
  const bool useY = llvm::is_contained(
      std::array{Basis::ZYZ, Basis::XYX, Basis::GPI}, basis.singleQubit);
  constexpr double halfPi = std::numbers::pi / 2.;
  if (inner != nullptr) {
    // Conjugate the native X or Z into the requested reflection.
    using enum mqt::PauliAxis;
    const auto from = basis.entangler->gate == Gate::CX ? X : Z;
    Matrix2x2 v;
    if (isa<HOp>(inner)) {
      v = RYOp::unitaryMatrix(from == X ? -QUARTER_PI : QUARTER_PI);
    } else if (from == Z && isa<XOp>(inner) && !useY) {
      v = HOp::getUnitaryMatrix();
    } else {
      v = decomposition::pauliFrame(getCommutingAxis(inner), from);
    }
    return {.initial = {id, v.adjoint()}, .steps = {{.after = {id, v}}}};
  }

  // (CZ (V ⊗ V))³ is SWAP for H and -SWAP for an X or Y quarter turn.
  const auto& quarter = basis.quarterTurnGates;
  const auto angle =
      quarter ? quarter->quarterTurnAngle : (basis.useSXdg ? -halfPi : halfPi);
  const bool rotateY = useY || (quarter && quarter->gate == Gate::RY);
  const auto v = basis.xRotationViaHadamard ? HOp::getUnitaryMatrix()
                 : rotateY                  ? RYOp::unitaryMatrix(angle)
                                            : RXOp::unitaryMatrix(angle);
  decomposition::TwoQubitNativeDecomposition result{
      .initial = {v, v},
      .steps = {{.after = {v, v}}, {.after = {v, v}}, {}},
      .globalPhase = basis.xRotationViaHadamard ? 0. : std::numbers::pi,
  };

  // Lowering visits consumers first. Move each constant output run
  // through the SWAP to the opposite input and combine it with V.
  for (unsigned i = 0; i != 2; ++i) {
    auto wire = op.getOutputQubit(i);
    auto next = uniqueUnitaryUser(wire);
    auto local = id;
    while (auto matrix = oneQubitRunMemberMatrix(next)) {
      if (next->getBlock() != op->getBlock()) {
        break;
      }
      local.premultiplyBy(*matrix);
      rewriter.replaceOp(next, wire);
      next = uniqueUnitaryUser(wire);
    }
    (i == 0 ? result.initial.q1 : result.initial.q0) = v * local;
  }
  return result;
}

/// Emit in native operand order and return the wires in program order.
static std::array<Value, 2>
emitFactors(IRRewriter& rewriter, UnitaryOpInterface op,
            const decomposition::TwoQubitNativeDecomposition& native,
            const CompilerTarget::SynthesisBasis& basis, bool reverse,
            decomposition::SynthesisPhases* phases = nullptr,
            function_ref<Value(double)> constant = nullptr) {
  rewriter.setInsertionPoint(op);
  auto a = op.getInputQubit(0);
  auto b = op.getInputQubit(1);
  if (reverse) {
    std::swap(a, b);
  }
  auto [first, second, phase] =
      emitUnitary2QWeyl(rewriter, op.getLoc(), a, b, native, basis, constant);
  decomposition::emitGPhaseIfNeeded(rewriter, op.getLoc(), phase, phases);
  if (reverse) {
    std::swap(first, second);
  }
  return {first, second};
}

namespace {
struct NativeEmission {
  IRRewriter& rewriter;
  decomposition::SynthesisPhases& phases;
  bool canEmitRuntimeBranches;
  bool hasSwaps;
  bool needsOrientation = false;
  Block* block = nullptr;
  DenseMap<uint64_t, Value> angles{0};

  auto constant(Location loc) {
    return [this, loc](double value) { return angle(loc, value); };
  }

  Value angle(Location loc, double value) {
    // The walk visits consumers first. A literal at block entry also
    // dominates earlier gates, even across intervening control flow.
    if (block != rewriter.getInsertionBlock()) {
      angles.clear();
      block = rewriter.getInsertionBlock();
    }
    auto& result = angles[std::bit_cast<uint64_t>(value)];
    if (!result) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(block);
      result = mqt::constantFromScalar(rewriter, loc, value);
    }
    return result;
  }
};
} // namespace

// A known zero control makes the first CX of a SWAP redundant.
static Value emitSwapCX(IRRewriter& rewriter, SWAPOp swap, Value zero = {}) {
  const unsigned a = swap->getOperand(1) == zero ? 1 : 0;
  const unsigned b = 1 - a;
  std::array<Value, 2> wires{swap->getOperand(0), swap->getOperand(1)};
  const auto cx = [&](unsigned control, unsigned target) {
    auto gate = CtrlOp::create(
        rewriter, swap.getLoc(), wires[control], wires[target],
        [&](Value wire) {
          return XOp::create(rewriter, swap.getLoc(), wire).getQubitOut();
        });
    wires[control] = gate.getOutputControl(0);
    wires[target] = gate.getOutputTarget(0);
  };
  if (!zero) {
    cx(a, b);
  }
  cx(b, a);
  cx(a, b);
  rewriter.replaceOp(swap, wires);
  return wires[b];
}

/// Choose the same lowering during routing and emission. Count-only queries
/// skip IR construction and the local factors of numerical decompositions.
static std::optional<size_t>
lowerNative(UnitaryOpInterface op, const CompilerTarget& target,
            std::optional<CompilerTarget::SynthesisBasis> basis,
            NativeCostAnalysis::Sites sites, NativeCostAnalysis& analysis,
            NativeEmission* emit, const Matrix4x4* knownMatrix = nullptr) {
  Operation* const operation = op.getOperation();
  const auto apply = [&](size_t count, auto rewrite) {
    if (emit != nullptr) {
      emit->rewriter.setInsertionPoint(operation);
      rewrite(emit->rewriter);
    }
    return count;
  };
  auto* inner = singleControlledGate(operation);
  if (basis && op.isTwoQubit()) {
    if (const auto local = localRotation(operation, inner)) {
      return apply(0, [&](IRRewriter& rewriter) {
        double phase = local->phase;
        const auto emitLocal = [&](Value qubit, const Matrix2x2& matrix) {
          return decomposition::synthesizeUnitary1QEuler(
              rewriter, op.getLoc(), qubit, matrix, *basis, &phase,
              emit->constant(op.getLoc()));
        };
        auto first = emitLocal(op.getInputQubit(0), local->first);
        auto second = emitLocal(op.getInputQubit(1), local->second);
        decomposition::emitGPhaseIfNeeded(rewriter, op.getLoc(), phase,
                                          &emit->phases);
        rewriter.replaceOp(operation, ValueRange{first, second});
      });
    }
  }
  if (const auto reverse = nativeOrientation(op, target, sites)) {
    if (emit != nullptr && *reverse) {
      reorderTwoQubitOperation(emit->rewriter, op);
    }
    return op.isTwoQubit() ? 1 : 0;
  }
  if (auto u2 = nativeControlledU2(inner, target, sites)) {
    return apply(1, [&](IRRewriter& rewriter) {
      rewriter.setInsertionPoint(u2);
      rewriter.replaceOpWithNewOp<UOp>(u2, u2.getQubitIn(),
                                       std::numbers::pi / 2., u2.getPhi(),
                                       u2.getLambda());
    });
  }
  const auto unsupported = [&](StringRef reason) -> std::optional<size_t> {
    if (emit != nullptr) {
      auto error = operation->emitError();
      error << "target-native synthesis cannot lower operation '"
            << operation->getName() << "'";
      if (sites) {
        error << " on sites [" << *sites << "]";
      }
      error << ": " << reason;
    }
    return std::nullopt;
  };
  if (!basis) {
    return unsupported("the target has no usable synthesis basis");
  }
  if (op.isSingleQubit()) {
    Matrix2x2 matrix;
    if (!op.getUnitaryMatrix2x2(matrix)) {
      if (!decomposition::canSynthesizeParameterizedUnitary1Q(operation)) {
        return unsupported(
            "its unitary matrix is not available at compile time");
      }
      return apply(0, [&](IRRewriter& rewriter) {
        decomposition::synthesizeParameterizedUnitary1Q(rewriter, operation,
                                                        *basis);
      });
    }
    return apply(0, [&](IRRewriter& rewriter) {
      double phase = 0.;
      auto output = decomposition::synthesizeUnitary1QEuler(
          rewriter, op.getLoc(), op.getInputQubit(0), matrix, *basis, &phase,
          emit->constant(op.getLoc()));
      decomposition::emitGPhaseIfNeeded(rewriter, op.getLoc(), phase,
                                        &emit->phases);
      rewriter.replaceOp(operation, output);
    });
  }

  if (target.entanglerCandidates().empty() || (!sites && !basis->entangler)) {
    return unsupported("the target has no usable two-qubit entangler");
  }
  if (emit != nullptr) {
    emit->needsOrientation = true;
  }
  const auto replace =
      [&](const decomposition::TwoQubitNativeDecomposition& native,
          bool reverse) {
        auto& rewriter = emit->rewriter;
        rewriter.replaceOp(operation, emitFactors(rewriter, op, native, *basis,
                                                  reverse, &emit->phases,
                                                  emit->constant(op.getLoc())));
        return native.steps.size();
      };
  if (const auto fixed = getWeylVertex(operation, inner)) {
    const auto choice = selectWeyl(target, sites, WEYL_VERTICES[*fixed]);
    if (!choice) {
      return unsupported("no entangler is available");
    }
    if (emit == nullptr) {
      return choice->count;
    }
    using Gate = CompilerTarget::GateKind;
    basis->entangler = choice->entangler;
    const auto gate = choice->entangler.gate;
    const bool cz = gate == Gate::CZ || gate == Gate::CP;
    const bool cx = gate == Gate::CX && !choice->reverse;
    // A U gate absorbs an arbitrary frame in one instruction. Keep the
    // existing local factors when a routed CZ SWAP can borrow a pulse.
    const bool compact =
        basis->singleQubit == CompilerTarget::SingleQubitBasis::U &&
        (cx || (cz && !emit->hasSwaps));
    if ((inner != nullptr && compact) ||
        (cz && (isa_and_present<XOp>(inner) || isa<SWAPOp>(operation)))) {
      return replace(controlledFactors(emit->rewriter, op, inner, *basis),
                     false);
    }
    if (isa<SWAPOp>(operation) && cx &&
        (!sites || target.supports(choice->entangler,
                                   std::array{(*sites)[1], (*sites)[0]}))) {
      return apply(3, [&](IRRewriter& rewriter) {
        emitSwapCX(rewriter, cast<SWAPOp>(operation));
      });
    }
  } else if (const auto sequence =
                 decomposition::getPauliRotations(operation)) {
    const auto count = decomposition::countPauliRotations(*sequence);
    if (const auto choice =
            count ? analysis.select(*count, target, sites) : std::nullopt) {
      return apply(choice->count, [&](IRRewriter& rewriter) {
        basis->entangler = choice->entangler;
        rewriter.replaceOp(operation,
                           decomposition::emitPauliRotations(
                               rewriter, operation, *sequence, *basis,
                               choice->reverse,
                               emit->canEmitRuntimeBranches && count == 1));
      });
    }
  }
  if (knownMatrix != nullptr) {
    return analysis.matrixCost(*knownMatrix, target, sites);
  }
  const auto matrix = op.getUnitaryMatrix<Matrix4x4>();
  if (!matrix) {
    return unsupported("its unitary matrix is not available at compile time");
  }
  if (emit == nullptr) {
    return analysis.matrixCost(*matrix, target, sites);
  }
  const auto selected = analysis.decompose(*matrix, target, sites);
  if (!selected) {
    return unsupported("its unitary matrix could not be numerically decomposed "
                       "in a supported placement");
  }
  basis->entangler = selected->selection.entangler;
  return replace(*selected->native, selected->selection.reverse);
}

std::optional<size_t>
NativeCostAnalysis::operationCost(UnitaryOpInterface operation,
                                  const CompilerTarget& target, Sites sites,
                                  const Matrix4x4* knownMatrix) {
  if (!operation.isSingleQubit() && !operation.isTwoQubit()) {
    return std::nullopt;
  }
  return lowerNative(operation, target, target.synthesisBasis(), sites, *this,
                     nullptr, knownMatrix);
}

/// Compare with individual native lowering, stopping once fusion wins.
static bool reducesNativeCost(const FusableTwoQubitRun& run, size_t fusedCost,
                              const CompilerTarget& target,
                              const SiteMap* sites,
                              NativeCostAnalysis& analysis) {
  size_t cost = 0;
  for (auto unitary : run.ops) {
    if (!unitary.isTwoQubit()) {
      continue;
    }
    auto siteValues = getOperationSites(unitary.getInputQubits(), sites);
    const auto operationSites = knownSites(siteValues);
    const auto individual =
        analysis.operationCost(unitary, target, operationSites);
    if (!individual) {
      return false;
    }
    cost += *individual;
    if (cost > fusedCost) {
      return true;
    }
  }
  return false;
}

/// Fuses a constant run only when resynthesis reduces its two-qubit cost.
///
/// Without a target, the original operation count is a conservative bound.
static bool fuseTwoQubitGateRun(IRRewriter& rewriter, UnitaryOpInterface head,
                                const Matrix4x4& headMatrix,
                                CompilerTarget::SynthesisBasis basis,
                                const CompilerTarget* target,
                                const SiteMap* sites,
                                NativeCostAnalysis& analysis, Stage stage) {
  auto run = scanFusableTwoQubitRun(head, headMatrix);
  if (run.ops.size() < 2 ||
      (run.numTwoQ == 1 && getWeylVertex(head.getOperation()))) {
    return false;
  }
  std::optional<size_t> acceptedCost;
  const auto improves = [&](size_t count) {
    if (acceptedCost == count) {
      return true;
    }
    if ((stage == Stage::BeforeRouting && count >= run.numTwoQ) ||
        (target != nullptr
             ? !reducesNativeCost(run, count, *target, sites, analysis)
             : count >= run.numTwoQ)) {
      return false;
    }
    acceptedCost = count;
    return true;
  };
  bool reverseEntangler = false;
  const decomposition::TwoQubitNativeDecomposition* native = nullptr;
  if (target != nullptr) {
    const auto placement = getOperationSites(head.getInputQubits(), sites);
    const auto selected = analysis.decompose(
        run.composed, *target, knownSites(placement), improves, stage);
    if (!selected) {
      return false;
    }
    basis.entangler = selected->selection.entangler;
    reverseEntangler = selected->selection.reverse;
    native = selected->native;
  } else {
    const auto& cached =
        analysis.decompose(run.composed, *basis.entangler, improves);
    native = cached ? &*cached : nullptr;
  }
  if (native == nullptr || !improves(native->steps.size())) {
    return false;
  }

  auto [a, b] = emitFactors(rewriter, head, *native, basis, reverseEntangler);
  rewriter.replaceAllUsesWith(run.tailA, a);
  rewriter.replaceAllUsesWith(run.tailB, b);
  eraseFusableRun(rewriter, run);
  return true;
}

// An operation implementing a gate owns its decomposition.
static void visitNativeGates(Operation* root, auto visit) {
  root->walk<WalkOrder::PreOrder>([&](UnitaryOpInterface gate) {
    visit(gate);
    return WalkResult::skip();
  });
}

// A numeric run can only fuse at its head. Collect the inputs before
// rewriting so other circuits can use the greedy driver unchanged.
static void composeNumericRuns(ModuleOp moduleOp,
                               const CompilerTarget::SynthesisBasis& basis,
                               NativeEmission& emission) {
  SmallVector<Value> inputs;
  visitNativeGates(moduleOp, [&](UnitaryOpInterface gate) {
    if (!gate.isSingleQubit() || isa<BarrierOp>(gate.getOperation())) {
      return;
    }
    auto input = gate.getInputQubit(0);
    if (!localGate(input.getDefiningOp()) &&
        localGate(*gate.getOutputQubit(0).user_begin())) {
      inputs.push_back(input);
    }
  });
  for (auto input : inputs) {
    // A shorter run can absorb a Z rotation across the preceding entangler.
    while (auto head = localGate(*input.user_begin())) {
      if (failed(decomposition::fuseNativeRun(
              emission.rewriter, head, basis, &emission.phases,
              emission.constant(head.getLoc())))) {
        break;
      }
    }
  }
}

/// Compose native runs from their candidate operations.
static LogicalResult
composeNativeSingleQubitRuns(ModuleOp moduleOp,
                             const FrozenRewritePatternSet& patterns,
                             GreedyRewriteConfig config) {
  SmallVector<Operation*> worklist;
  const auto collect = [&](Operation* op) {
    auto gate = dyn_cast<UnitaryOpInterface>(op);
    if (gate && gate.isSingleQubit()) {
      auto next =
          dyn_cast<UnitaryOpInterface>(*gate.getOutputQubit(0).user_begin());
      if (next && next.isSingleQubit()) {
        worklist.push_back(op);
      }
    } else if (isOpTriviallyDead(op)) {
      // Seed dead operations with no gate rewrite to put them on the worklist.
      worklist.push_back(op);
    }
  };
  auto& region = moduleOp.getBodyRegion();
  // Visit each block in reverse so the LIFO worklist starts at run heads.
  region.walk<WalkOrder::PostOrder, ReverseIterator>(collect);
  return applyOpPatternsGreedily(worklist, patterns, config.setScope(&region));
}

/// Conjugating a Pauli rotation by a controlled Pauli adds the other
/// factor exactly when its axis anticommutes. Fold after routing so the
/// two controlled gates can still absorb any intervening SWAPs.
static bool foldPauliConjugation(IRRewriter& rewriter, CtrlOp first) {
  auto* body = getSingleTargetGate(first);
  if (!isa_and_present<XOp, YOp, ZOp>(body)) {
    return false;
  }
  const unsigned wire =
      isa<CtrlOp>(*first.getOutputControl(0).user_begin()) ? 1 : 0;
  auto other = first.getOutputQubit(1 - wire);
  auto current = first.getOutputQubit(wire);
  auto* rotation = *current.user_begin();
  if (!isa<RXOp, RYOp, RZOp, POp>(rotation)) {
    return false;
  }
  auto last = dyn_cast<CtrlOp>(*other.user_begin());
  if (auto* end = getSingleTargetGate(last);
      end == nullptr || end->getName() != body->getName() ||
      last.getNumControls() != 1 || first->getBlock() != last->getBlock() ||
      last.getInputQubit(1 - wire) != other) {
    return false;
  }

  SmallVector<decomposition::RotationAngleTerm, 2> terms;
  SmallVector<Operation*, 2> run;
  while (current != last.getInputQubit(wire)) {
    auto* op = *current.user_begin();
    if (op->getBlock() != last->getBlock() ||
        op->getName() != rotation->getName()) {
      return false;
    }
    run.push_back(op);
    terms.push_back({op->getOperand(1)});
    current = op->getResult(0);
  }
  // Numeric runs can still fuse with their neighbors on the matrix path.
  if (llvm::all_of(terms, [](const auto& t) {
        return mqt::valueToDouble(t.value).has_value();
      })) {
    return false;
  }
  using enum mqt::PauliAxis;
  std::array axes{Z, getCommutingAxis(body)};
  const auto axis = getCommutingAxis(rotation);
  if (axis == axes[wire]) {
    rewriter.replaceOp(last, last.getInputQubits());
    rewriter.replaceOp(first, first.getInputQubits());
    return true;
  }
  axes[wire] = axis;
  // RZX is the only asymmetric Pauli product in QCO.
  const unsigned lhs = axes == std::array{X, Z} ? 1 : 0;
  using Gate = CompilerTarget::GateKind;
  constexpr std::array gates{Gate::RXX, Gate::RYY, Gate::RZZ, Gate::RZX};
  // NOLINTNEXTLINE(readability-qualified-auto): portable iterator type.
  const auto gate = std::ranges::find(
      gates, std::array{axes[lhs], axes[1 - lhs]}, decomposition::pauliAxes);
  if (gate == gates.end()) {
    return false;
  }
  decomposition::simplifyRotationAngles(terms);
  rewriter.setInsertionPoint(last);
  auto inputs = first.getInputQubits();
  if (terms.empty()) {
    rewriter.replaceOp(last, inputs);
  } else {
    auto loc = last.getLoc();
    auto angle = decomposition::emitRotationAngleSum(rewriter, loc, terms);
    if (isa<POp>(rotation)) {
      auto half = mqt::constantFromScalar(rewriter, loc, 0.5);
      decomposition::emitGPhaseIfNeeded(
          rewriter, loc,
          rewriter.createOrFold<arith::MulFOp>(loc, angle, half));
    }
    auto* result = decomposition::emitPauliRotation2Q(
        rewriter, loc, inputs[lhs], inputs[1 - lhs], *gate, angle);
    rewriter.replaceOp(last,
                       {result->getResult(lhs), result->getResult(1 - lhs)});
  }
  for (auto* op : llvm::reverse(run)) {
    rewriter.eraseOp(op);
  }
  rewriter.eraseOp(first);
  return true;
}

/// Move a runtime Pauli rotation past a constant run of gates.
///
/// If U P = ±Q U for a single-qubit Pauli Q, then U R_P(t) = R_Q(±t) U.
static bool localizeRotation(IRRewriter& rewriter, UnitaryOpInterface rotation,
                             const CompilerTarget::SynthesisBasis& basis) {
  const auto run = scanFusableTwoQubitRun(rotation, Matrix4x4::identity());
  if (run.numTwoQ == 1) {
    return false;
  }
  const auto product = pauliProduct(rotation);
  const auto generator =
      run.composed * Matrix4x4::kron(product.first, product.second);
  using enum mqt::PauliAxis;
  for (const auto& [axis, matrix] : {
           std::pair{X, XOp::getUnitaryMatrix()},
           std::pair{Y, YOp::getUnitaryMatrix()},
           std::pair{Z, ZOp::getUnitaryMatrix()},
       }) {
    for (unsigned wire : {0U, 1U}) {
      auto local = run.composed;
      local.premultiplyByEmbedded1Q(matrix, wire);
      const bool negative = !generator.isApprox(local);
      if (negative && !generator.isApprox(local * -1.)) {
        continue;
      }

      auto input = wire == 0 ? run.tailA : run.tailB;
      auto& use = *input.use_begin();
      rewriter.setInsertionPointAfterValue(input);
      auto angle = rotation.getParameter(0);
      auto loc = rotation.getLoc();
      if (negative) {
        angle = rewriter.createOrFold<arith::NegFOp>(loc, angle);
      }
      auto result = decomposition::synthesizePauliRotation1Q(
          rewriter, loc, input, axis, angle, basis);
      rewriter.modifyOpInPlace(use.getOwner(), [&] { use.set(result); });
      rewriter.replaceOp(rotation, rotation.getInputQubits());
      return true;
    }
  }
  return false;
}

/// Returns whether two-qubit fusion changed the IR.
static FailureOr<bool>
fuseGateRuns(IRRewriter& rewriter, ModuleOp moduleOp,
             const CompilerTarget::SynthesisBasis& basis,
             NativeCostAnalysis& analysis, const CompilerTarget* target,
             const SiteMap* sites, Stage stage,
             decomposition::SingleQubitRunFusion* oneQubitFusion = nullptr) {
  const bool canSynthesizePair =
      basis.entangler ||
      (target != nullptr && !target->entanglerCandidates().empty());
  bool twoQubitChanged = false;
  // A run's successors have already been visited when its head erases them.
  const auto result = moduleOp->walk<WalkOrder::PostOrder, ReverseIterator>(
      [&](Operation* operation) {
        auto unitary = dyn_cast<UnitaryOpInterface>(operation);
        if (oneQubitFusion != nullptr && unitary && unitary.isSingleQubit()) {
          return failed(oneQubitFusion->apply(operation))
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        }
        if (!canSynthesizePair || !unitary || !unitary.isTwoQubit() ||
            !isWalkableUnitaryShell(operation) ||
            (getWeylVertex(operation) && !canRejoin(unitary))) {
          return WalkResult::advance();
        }
        const auto matrix = unitary.getUnitaryMatrix<Matrix4x4>();
        if (!matrix) {
          if (stage == Stage::NativeSynthesis &&
              isSingleAngleRotation(operation) && canRejoin(unitary)) {
            twoQubitChanged |= localizeRotation(rewriter, unitary, basis);
          }
          return WalkResult::advance();
        }
        if (auto ctrl = dyn_cast<CtrlOp>(operation);
            ctrl && stage == Stage::NativeSynthesis && basis.entangler &&
            basis.entangler->parameterized() &&
            foldPauliConjugation(rewriter, ctrl)) {
          twoQubitChanged = true;
        } else if (!feedsFromSameTwoQubitRun(unitary)) {
          twoQubitChanged |=
              fuseTwoQubitGateRun(rewriter, unitary, *matrix, basis, target,
                                  sites, analysis, stage);
        }
        return WalkResult::advance();
      });
  if (result.wasInterrupted()) {
    return failure();
  }
  return twoQubitChanged;
}

/// Share constants and fold structural operations on straight-line circuits.
///
/// Fold constant angles before synthesis. Expressions that survive synthesis
/// still need common subexpression elimination.
static bool cleanupWires(ModuleOp moduleOp, bool* needsComposition = nullptr) {
  auto* context = moduleOp.getContext();
  OperationFolder folder(context);
  SmallVector<Operation*> worklist;
  bool wiresOnly = true;
  moduleOp.getBody()->walk([&](Operation* op) {
    if (auto literal = dyn_cast<arith::ConstantOp>(op);
        literal && literal->getDiscardableAttrs().empty()) {
      if (literal->use_empty()) {
        literal.erase();
      } else {
        folder.insertKnownConstant(literal, literal.getProperties().value);
      }
    } else if (auto function = dyn_cast<func::FuncOp>(op)) {
      wiresOnly &= function.getBody().hasOneBlock();
    } else if (!isa<UnitaryOpInterface, StaticOp, AllocOp, SinkOp, MeasureOp,
                    ResetOp, DelayOp, YieldOp, cbit::AllocOp, cbit::StoreOp,
                    cbit::WriteOp, func::ReturnOp>(op)) {
      wiresOnly = needsComposition && mqt::isScalarArithmetic(op);
      if (wiresOnly) {
        (void)folder.tryToFold(op);
      }
    } else if (needsComposition) {
      if (!*needsComposition) {
        if (auto unitary = dyn_cast<UnitaryOpInterface>(op)) {
          *needsComposition =
              isa<ROp, PowOp>(op) ||
              llvm::any_of(unitary.getParameters(), [](Value v) {
                return !v.getDefiningOp<arith::ConstantOp>();
              });
        }
      }
      // A modifier can shrink if its body is empty or forwards a target.
      if (auto yield = dyn_cast<YieldOp>(op)) {
        wiresOnly = yield->getNumOperands() != 0 &&
                    llvm::none_of(yield->getOperands(), [](Value value) {
                      return isa<BlockArgument>(value);
                    });
      } else if (auto sink = dyn_cast<SinkOp>(op);
                 isa<ResetOp, BarrierOp, cbit::AllocOp>(op) ||
                 (sink && sink.getQubit().getDefiningOp<StaticOp>())) {
        worklist.push_back(op);
      }
    }
    // After synthesis, finish sharing literals across branch boundaries.
    return needsComposition && !wiresOnly ? WalkResult::interrupt()
                                          : WalkResult::advance();
  });
  if (!wiresOnly || worklist.empty()) {
    return wiresOnly;
  }
  RewritePatternSet patterns(context);
  SinkOp::getCanonicalizationPatterns(patterns, context);
  BarrierOp::getCanonicalizationPatterns(patterns, context);
  cbit::AllocOp::getCanonicalizationPatterns(patterns, context);
  return succeeded(applyOpPatternsGreedily(worklist, std::move(patterns)));
}

// --- Pairing separated native runs --------------------------------------- //

// A controlled reflection is I - (I-P) tensor (I-Q) / 2.
static Matrix4x4 reflection(Matrix2x2 p, Matrix2x2 q) {
  for (size_t i : {0U, 1U}) {
    p(i, i) -= 1.;
    q(i, i) -= 1.;
  }
  auto result = Matrix4x4::kron(p * -0.5, q);
  for (size_t i = 0; i < 4; ++i) {
    result(i, i) += 1.;
  }
  return result;
}

// If U carries P to a local axis Q on the same wire, every block
// between spectator states satisfies A P = Q A. For any two such
// blocks, P must therefore commute with A† B.
static auto axisFilter(const Matrix4x4& u, size_t wire) {
  const size_t step = 2 - wire;
  const auto block = [&](size_t i) {
    return Matrix2x2::fromElements(u(i, i), u(i, i + step), u(i + step, i),
                                   u(i + step, i + step));
  };
  // The traceless part of A† B must be parallel to P in the Pauli basis.
  const auto h = block(0).adjoint() * block(1 + wire);
  const auto weight = std::norm(h(0, 0) - h(1, 1)) +
                      2. * (std::norm(h(0, 1)) + std::norm(h(1, 0)));
  return [h, weight](const Matrix2x2& p) {
    return weight - std::norm((h * p).trace()) <= decomposition::WEYL_TOLERANCE;
  };
}

// Keep an axis only if conjugation leaves it on the same wire. The
// spectator-zero submatrix gives the candidate. Check all four columns.
static bool carry(Matrix2x2& axis, const Matrix4x4& u, size_t wire) {
  auto image = u.adjoint();
  image.premultiplyByEmbedded1Q(axis, wire);
  image.premultiplyBy(u);
  const size_t i = 2 - wire;
  axis = Matrix2x2::fromElements(image(0, 0), image(0, i), image(i, 0),
                                 image(i, i));
  return llvm::equal(image.data, axis.embedInTwoQubit(wire).data,
                     [](const auto& a, const auto& b) {
                       constexpr auto eps = decomposition::WEYL_TOLERANCE;
                       return std::norm(a - b) <= eps * eps;
                     });
}

// Deleting G after prefix P changes the run by P† G P on the right.
// Move the difference into each gate's frame to keep the local factors.
static UnitaryOpInterface removableGate(const FusableTwoQubitRun& run,
                                        Matrix4x4 delta) {
  auto head = run.ops.front();
  auto a = head.getInputQubit(0);
  for (auto gate : run.ops) {
    const unsigned i = gate.getInputQubit(0) == a ? 0 : 1;
    const bool pair = gate.isTwoQubit();
    const auto u =
        pair ? gate.getUnitaryMatrix<Matrix4x4>()->reorderForQubits(i, 1 - i)
             : gate.getUnitaryMatrix<Matrix2x2>()->embedInTwoQubit(i);
    if (pair && u.isApprox(delta, decomposition::WEYL_TOLERANCE)) {
      return gate;
    }
    if (pair || i == 0) {
      a = gate.getOutputQubit(i);
    }
    delta = u * delta * u.adjoint();
  }
  return {};
}

// Bounds the CNOT count from below without a Weyl decomposition.
//
// For gamma = U (Y⊗Y) Uᵀ (Y⊗Y), the trace t = tr(gamma) / sqrt(det U) is a
// local invariant. In Weyl coordinates, Re t = ±4 cos 2a cos 2b cos 2c and
// Im t = ±4 sin 2a sin 2b sin 2c. Two CNOTs suffice only if t is real, a
// real t has |t| = 4 only for local gates, and t = 0 in the CNOT class.
// The margins leave borderline matrices to the exact count.
static size_t cnotLowerBound(const Matrix4x4& u) {
  constexpr std::array sign{-1., 1., 1., -1.};
  Complex trace = 0.;
  for (size_t i = 0; i < 4; ++i) {
    for (size_t k = 0; k < 4; ++k) {
      trace += sign[i] * sign[k] * u(i, k) * u(3 - i, 3 - k);
    }
  }
  const auto t = trace / std::sqrt(u.determinant());
  if (std::abs(t.imag()) > 1e-9) {
    return 3;
  }
  const auto magnitude = std::abs(t);
  return magnitude > 4. - 1e-8 ? 0 : (magnitude > 1e-8 ? 2 : 1);
}

// Overlapping pairs share a run. Save its original matrix and count once.
using OriginalRuns = llvm::MapVector<size_t, std::pair<Matrix4x4, size_t>>;

static void pairRuns(MutableArrayRef<FusableTwoQubitRun> runs,
                     const DenseMap<Value, size_t>& tails,
                     OriginalRuns& originals, auto cost, auto floor) {
  auto& last = runs.back();
  auto head = last.ops.front();
  std::array wires{head.getInputQubit(0), head.getInputQubit(1)};
  std::array prev{tails.lookup(wires[0]), tails.lookup(wires[1])};
  // Follow the later predecessor until both wires reach the same run.
  constexpr size_t maxGap = 16;
  std::array<SmallVector<std::pair<size_t, unsigned>, maxGap>, 2> gaps;
  while (prev[0] != prev[1]) {
    const size_t j = prev[0] > prev[1] ? 0 : 1;
    if (prev[1 - j] == 0 || gaps[j].size() == maxGap) {
      return;
    }
    const auto& run = runs[prev[j]];
    // Only a controlled run keeps an axis local, which takes at most two
    // entanglers.
    if (run.numTwoQ > 2) {
      return;
    }
    const unsigned slot = run.tailA == wires[j] ? 0 : 1;
    gaps[j].emplace_back(prev[j], slot);
    auto prior = run.ops.front();
    wires[j] = prior.getInputQubit(slot);
    prev[j] = tails.lookup(wires[j]);
  }
  if (prev[0] == 0) {
    return;
  }
  auto& first = runs[prev[0]];
  // Insert the same controlled reflection twice. Transport the second
  // copy through the gap only while both of its axes stay local.
  std::array<SmallVector<std::pair<Matrix2x2, Matrix2x2>, 3>, 2> axes;
  static const std::array PAULIS{
      XOp::getUnitaryMatrix(),
      YOp::getUnitaryMatrix(),
      ZOp::getUnitaryMatrix(),
  };
  for (size_t j : {0U, 1U}) {
    const auto [k, slot] =
        gaps[j].empty() ? std::pair<size_t, unsigned>{} : gaps[j].back();
    const auto accepts = axisFilter(runs[k].composed, slot);
    for (const auto& p : PAULIS) {
      auto q = p;
      if (accepts(p) && llvm::all_of(llvm::reverse(gaps[j]), [&](auto link) {
            return carry(q, runs[link.first].composed, link.second);
          })) {
        axes[j].emplace_back(p, q);
      }
    }
    if (axes[j].empty()) {
      return;
    }
  }
  const auto* saved = originals.find(prev[0]);
  const auto [original, count] = saved == originals.end()
                                     ? std::pair{first.composed, first.numTwoQ}
                                     : saved->second;
  const bool bare = first.ops.size() == count;
  auto best = std::pair{first.numTwoQ + last.numTwoQ, false};
  const auto a = first.composed;
  const auto b = last.composed;
  // If either endpoint becomes local, its reflection axes must pass
  // through that endpoint too. Check them before building either product.
  const unsigned i = wires[0] == first.tailA ? 0 : 1;
  const auto inverse = a.adjoint();
  const auto leftA = axisFilter(inverse, i);
  const auto leftB = axisFilter(inverse, 1 - i);
  const auto rightA = axisFilter(b, 0);
  const auto rightB = axisFilter(b, 1);
  // A reflection changes the count of the right end by at most one.
  const size_t rightFloor = std::max<size_t>(floor(b), 1) - 1;
  for (const auto& [p, x] : axes[0]) {
    for (const auto& [q, y] : axes[1]) {
      // A tie can still win by avoiding resynthesis.
      const auto limit = best.first + static_cast<size_t>(best.second);
      const size_t rightMin =
          std::max<size_t>(!rightA(x) || !rightB(y), rightFloor);
      const size_t leftMin = !leftA(p) || !leftB(q);
      if (leftMin + rightMin >= limit) {
        continue;
      }
      const auto left = (i == 0 ? reflection(p, q) : reflection(q, p)) * a;
      const auto l = cost(left, first, limit - rightMin);
      if (l + rightMin >= limit) {
        continue;
      }
      const auto right = b * reflection(x, y);
      const auto r = cost(right, last, limit - l);
      // On ties keep a bare entangler sequence free of local rotations.
      const bool resynthesize =
          bare && l + r < limit &&
          !removableGate(first, left.adjoint() * original);
      const auto score = std::pair{l + r, resynthesize};
      if (score < best) {
        best = score;
        originals.try_emplace(prev[0], a, first.numTwoQ);
        originals.try_emplace(runs.size() - 1, b, last.numTwoQ);
        first.composed = left;
        last.composed = right;
        first.numTwoQ = l;
        last.numTwoQ = r;
      }
    }
  }
}

/// Rewrites separated runs on the same wires if that saves entanglers.
static void pairBlocks(ModuleOp moduleOp, const CompilerTarget& target,
                       NativeCostAnalysis& analysis, const SiteMap& sites,
                       NativeEmission& emission,
                       CompilerTarget::SynthesisBasis basis) {
  const auto placement = [&](const FusableTwoQubitRun& run) {
    auto head = run.ops.front();
    return getOperationSites(head.getInputQubits(), &sites);
  };
  // With CNOT-class entanglers, a reflection costs one entangler and local
  // invariants bound the count without a Weyl decomposition.
  const bool cnotClass =
      llvm::all_of(target.entanglerCandidates(), [](auto entangler) {
        using enum CompilerTarget::GateKind;
        return !entangler.parameterized() &&
               llvm::is_contained({CZ, CX, CP, ECR}, entangler.gate);
      });
  const auto floor = [&](const Matrix4x4& matrix) {
    return cnotClass ? cnotLowerBound(matrix) : 0;
  };
  // Counts at or above the bound cannot win, so report them as the bound.
  const auto cost = [&](const Matrix4x4& matrix, const FusableTwoQubitRun& run,
                        size_t bound) {
    return floor(matrix) >= bound
               ? bound
               : analysis.matrixCost(matrix, target, knownSites(placement(run)))
                     .value_or(bound);
  };
  DenseMap<Value, size_t> tails;
  // Index zero ends a wire and supplies the identity for an empty gap.
  SmallVector<FusableTwoQubitRun, 0> runs(1);
  OriginalRuns originals;
  llvm::SmallPtrSet<Operation*, 8> covered;
  visitNativeGates(moduleOp, [&](UnitaryOpInterface gate) {
    if (covered.erase(gate.getOperation())) {
      return;
    }
    if (auto matrix = twoQubitRunMemberMatrix(gate)) {
      const auto& run =
          runs.emplace_back(scanFusableTwoQubitRun(gate, *matrix));
      covered.insert_range(llvm::drop_begin(run.ops));
      pairRuns(runs, tails, originals, cost, floor);
      tails[run.tailA] = tails[run.tailB] = runs.size() - 1;
    }
  });
  // Revisit only the runs changed in the first sweep. Pairing can append
  // to originals, so fix the extent but reread each index.
  for (const auto j : llvm::seq(originals.size())) {
    const auto i = originals.getArrayRef()[j].first;
    pairRuns(MutableArrayRef(runs).take_front(i + 1), tails, originals, cost,
             floor);
  }

  // Check the whole proposal before touching any wire.
  SmallVector<UnitaryOpInterface> deletions;
  SmallVector<
      std::tuple<size_t, Selection, decomposition::TwoQubitNativeDecomposition>>
      replacements;
  int64_t savings = 0;
  for (const auto& [index, saved] : originals) {
    const auto& [original, count] = saved;
    const auto& run = runs[index];
    if (auto gate = removableGate(run, run.composed.adjoint() * original)) {
      deletions.push_back(gate);
      ++savings;
      continue;
    }
    auto choice =
        analysis.decompose(run.composed, target, knownSites(placement(run)));
    if (!choice) {
      return;
    }
    savings += static_cast<int64_t>(count) -
               static_cast<int64_t>(choice->native->steps.size());
    replacements.emplace_back(index, choice->selection, *choice->native);
  }
  if (savings <= 0) {
    return;
  }
  for (auto gate : deletions) {
    emission.rewriter.replaceOp(gate, gate.getInputQubits());
  }
  for (const auto& [index, selection, native] : replacements) {
    const auto& run = runs[index];
    emission.needsOrientation = true;
    basis.entangler = selection.entangler;
    auto [a, b] = emitFactors(emission.rewriter, run.ops.front(), native, basis,
                              selection.reverse, nullptr,
                              emission.constant(run.tailA.getLoc()));
    emission.rewriter.replaceAllUsesWith(run.tailA, a);
    emission.rewriter.replaceAllUsesWith(run.tailB, b);
    eraseFusableRun(emission.rewriter, run);
  }
}

/// Follow clean ancillas through the SWAPs left by pair fusion.
///
/// An idle program input can hold an arbitrary state, even on a spare site
/// that placement assigned after removing unused gates.
static LogicalResult transferIntoCleanAncillas(ModuleOp moduleOp,
                                               const CompilerTarget& target,
                                               IRRewriter& rewriter) {
  auto attr = moduleOp->getAttr(mqt::kLayoutAttr);
  if (!attr) {
    return success();
  }
  auto layout =
      mqt::QubitLayout::fromAttr(attr, [&] { return moduleOp.emitError(); });
  if (failed(layout)) {
    return failure();
  }
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!layout->sites || !entry || !entry.getBody().hasOneBlock()) {
    return success();
  }
  llvm::SmallDenseSet<int64_t, 8> ancillaSites;
  for (auto position :
       ArrayRef(layout->initial)
           .drop_front(static_cast<size_t>(layout->inputCount))) {
    ancillaSites.insert((*layout->sites)[static_cast<size_t>(position)]);
  }
  if (ancillaSites.empty()) {
    return success();
  }

  for (auto root : entry.front().getOps<StaticOp>()) {
    if (!ancillaSites.erase(static_cast<int64_t>(root.getIndex()))) {
      continue;
    }
    Value zero = root.getQubit();
    while (zero.hasOneUse()) {
      auto gate = dyn_cast<UnitaryOpInterface>(*zero.user_begin());
      if (!gate || gate->getBlock() != &entry.front()) {
        break;
      }
      if (auto ctrl = dyn_cast<CtrlOp>(gate.getOperation());
          isPlainControlledX(ctrl, 1) && ctrl.getInputControl(0) == zero) {
        rewriter.replaceOp(ctrl, ctrl.getInputQubits());
        continue;
      }
      if (isDiagonalGate(gate.getOperation())) {
        zero = gate.getOutputForInput(zero);
        continue;
      }
      auto swap = dyn_cast<SWAPOp>(gate.getOperation());
      if (!swap || !swap->getDiscardableAttrs().empty() ||
          target.supports(swap.getOperation())) {
        break;
      }
      rewriter.setInsertionPoint(swap);
      zero = emitSwapCX(rewriter, swap, zero);
    }
    if (ancillaSites.empty()) {
      break;
    }
  }
  return success();
}

/// Wrap native angles after synthesis, before checking the reported bounds.
static void wrapAngles(OpBuilder& builder, UnitaryOpInterface gate,
                       const CompilerTarget::OperationCapability& capability,
                       decomposition::SynthesisPhases& phases, bool keepPhase) {
  using mqt::FloatExpression;
  constexpr double pi = std::numbers::pi;
  auto loc = gate.getLoc();
  builder.setInsertionPoint(gate);
  const auto scalar = [&](double value) {
    return FloatExpression::constant(builder, loc, value);
  };
  // R(-t,p) = R(t,p+pi) and U(-t,p,l) = U(t,p+pi,l+pi).
  std::optional<FloatExpression> shift;
  auto parameters = gate.getParameters();
  for (auto [i, value] : llvm::enumerate(parameters)) {
    if (!shift && parameters.size() > 1 && capability.acceptsRange(i, value)) {
      continue;
    }
    auto& operand = gate->getOpOperand(parameters.getBeginOperandIndex() + i);
    FloatExpression input(builder, loc, value);
    // Reduce before adding offsets that would disappear for large inputs.
    if (shift) {
      input = decomposition::normalizeRotationParameter(input) + *shift;
    }
    const auto bounds = capability.parameterBounds()[i];
    if (!bounds) {
      operand.set(input.getValue());
      continue;
    }
    const auto [lo, hi] = *bounds;
    const bool fold = hi - lo < 2. * pi;
    const double sign = hi < pi ? -1. : 1.;
    const bool phase = keepPhase && i == 0 && !isa<POp>(gate);
    const double center = fold ? 0. : std::min(std::max(0., lo + pi), hi - pi);
    // Keep the phase local even for distant intervals.
    const double offset = mqt::reduceAngle(center, 4. * pi);
    if (const auto constant = mqt::valueToDouble(input.getValue())) {
      const double relative = mqt::reduceAngle(*constant, 4. * pi) - offset;
      double principal = mqt::normalizeAngle(relative);
      if (phase) {
        decomposition::emitGPhaseIfNeeded(builder, loc,
                                          (relative - principal) * .5, &phases);
      }
      if (fold && sign * principal < 0.) {
        principal = -principal;
        shift = scalar(pi);
      }
      operand.set(scalar(std::clamp(center + principal, lo, hi)).getValue());
      continue;
    }
    if (!shift && lo <= -2. * pi && hi >= 2. * pi) {
      operand.set(decomposition::normalizeRotationParameter(input).getValue());
      continue;
    }
    if (!shift && (phase || center != 0.)) {
      input = decomposition::normalizeRotationParameter(input);
    }
    auto relative = offset == 0. ? input : input - scalar(offset);
    auto wrapped = (relative * scalar(.5)).tan().atan() * scalar(2.);
    if (phase) {
      GPhaseOp::create(builder, loc,
                       ((relative - wrapped) * scalar(.5)).getValue());
    }
    if (center != 0.) {
      // Anchor at an endpoint when center +/- pi rounds out of range.
      wrapped = center - pi >= lo && center + pi <= hi
                    ? wrapped + scalar(center)
                    : wrapped + scalar(std::copysign(pi, center)) +
                          scalar(center > 0. ? lo : hi);
    } else if (fold) {
      // atan(tan(x)) jumps by pi. At zero the axis does not matter.
      const auto half = wrapped * scalar(sign * .5);
      const auto quarter = scalar(pi / 2.);
      shift = (half + quarter).tan().atan() - half + quarter;
      wrapped = sign < 0. ? -wrapped.abs() : wrapped.abs();
    }
    operand.set(wrapped.getValue());
  }
}

// IQM drives trigger on one. Factor the two arms into U0 followed by
// the conditional correction U1 U0†, then fuse the correction per wire.
static LogicalResult lowerIQMFeedback(IfOp branch, IRRewriter& rewriter,
                                      const CompilerTarget& target) {
  if (!branch.getCondition().getDefiningOp<MeasureOp>()) {
    return branch.emitError("feedback requires one measurement bit");
  }
  if (!branch.getClassicalResults().empty()) {
    return branch.emitError("feedback cannot yield classical results");
  }
  if (branch.elseBlock()->without_terminator().empty()) {
    return success();
  }
  SmallVector<Value> inputs(branch.getQubits());
  OpBuilder before(branch);
  for (auto& op :
       llvm::make_early_inc_range(branch.elseBlock()->without_terminator())) {
    if (isa<GPhaseOp>(op)) {
      continue;
    }
    if (op.hasTrait<OpTrait::ConstantLike>()) {
      op.moveBefore(branch);
      continue;
    }
    auto rotation = dyn_cast<ROp>(op);
    if (!rotation) {
      return op.emitError("feedback on zero requires native R gates");
    }
    const auto theta = mqt::valueToDouble(rotation.getTheta());
    const auto phi = mqt::valueToDouble(rotation.getPhi());
    auto arg = dyn_cast<BlockArgument>(rotation.getQubitIn());
    if (!theta || !phi || !arg || arg.getOwner() != branch.elseBlock()) {
      return op.emitError("feedback on zero requires a static rotation");
    }
    const auto i = arg.getArgNumber();
    rotation.getQubitOut().replaceAllUsesWith(arg);
    rotation.getQubitInMutable().set(inputs[i]);
    op.moveBefore(branch);
    inputs[i] = rotation.getQubitOut();

    // Prepending each inverse reverses the order on this wire.
    auto wire = branch.thenBlock()->getArgument(i);
    auto body = OpBuilder::atBlockBegin(branch.thenBlock());
    auto angle = mqt::constantFromScalar(before, op.getLoc(), -*theta);
    auto inverse =
        ROp::create(body, op.getLoc(), wire, angle, rotation.getPhi());
    wire.replaceAllUsesExcept(inverse.getQubitOut(), inverse.getOperation());
  }
  branch.getQubitsMutable().assign(inputs);
  if (const auto& basis = target.synthesisBasis()) {
    for (auto wire : branch.thenBlock()->getArguments()) {
      if (auto head = localGate(*wire.user_begin())) {
        static_cast<void>(decomposition::fuseNativeRun(
            rewriter, head, *basis, nullptr, [&](double value) {
              return mqt::constantFromScalar(before, branch.getLoc(), value);
            }));
      }
    }
  }
  return success();
}

// Remember the physical source even when the measured qubit moves later.
static LogicalResult verifyIQMFeedback(Operation* op, ArrayRef<SiteId> sites,
                                       const CompilerTarget& target,
                                       SiteMap& measured) {
  if (auto measurement = dyn_cast<MeasureOp>(op)) {
    measured.try_emplace(measurement.getResult(), sites.front());
  }
  auto branch = dyn_cast<IfOp>(op->getParentOp());
  if (!branch) {
    return success();
  }
  auto source = measured.find(branch.getCondition());
  if (!isa<ROp>(op) || source == measured.end()) {
    return op->emitError(
        "feedback requires a measured bit and a native R gate");
  }
  if (target.feedbackRoutes() &&
      !target.hasFeedbackRoute(source->second, sites.front())) {
    return op->emitError("unavailable feedback route from ")
           << source->second << " to " << sites.front();
  }
  return success();
}

namespace {

struct FuseTwoQubitGatesPass final
    : impl::FuseTwoQubitGatesBase<FuseTwoQubitGatesPass> {
  using Base::Base;

protected:
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    const auto* target =
        useTarget ? getAnalysis<TargetEnvironmentAnalysis>().requireTarget()
                  : nullptr;
    if (useTarget && target == nullptr) {
      return signalPassFailure();
    }
    const std::optional defaultBasis{CompilerTarget::SynthesisBasis{
        .singleQubit = CompilerTarget::SingleQubitBasis::U,
        .entangler =
            CompilerTarget::Entangler{.gate = CompilerTarget::GateKind::CZ},
    }};
    const auto& basis =
        target != nullptr ? target->synthesisBasis() : defaultBasis;
    if (!basis || !basis->entangler) {
      return;
    }
    IRRewriter rewriter(&getContext());
    decomposition::mergeDiagonalRotations(rewriter, moduleOp);
    NativeCostAnalysis analysis(compilationSeed(moduleOp, 2023));
    const auto changed = fuseGateRuns(rewriter, moduleOp, *basis, analysis,
                                      target, nullptr, Stage::BeforeRouting);
    if (failed(changed)) {
      signalPassFailure();
    } else if (*changed) {
      mqt::normalizeGlobalPhases(moduleOp, rewriter);
    }
  }
};

/// Track generated wire sites and whether synthesis emitted any literals.
class SynthesisListener final : public RewriterBase::Listener {
public:
  explicit SynthesisListener(SiteMap& sites) : sites_(sites) {}

  bool emittedLiteral = false;

  void notifyOperationInserted(Operation* operation,
                               OpBuilder::InsertPoint previous) override {
    if (previous.isSet()) {
      return;
    }
    if (!sites_.empty()) {
      if (auto gate = dyn_cast<UnitaryOpInterface>(operation)) {
        for (auto [input, output] :
             llvm::zip_equal(gate.getInputQubits(), gate.getOutputQubits())) {
          if (auto found = sites_.find(input); found != sites_.end()) {
            const auto site = found->second;
            sites_.insert_or_assign(output, site);
          }
        }
      }
    }
    emittedLiteral |= isa<arith::ConstantOp>(operation);
  }

private:
  SiteMap& sites_;
};

struct ComposePauliRotations final
    : OpInterfaceRewritePattern<UnitaryOpInterface> {
  ComposePauliRotations(MLIRContext* context,
                        const CompilerTarget::SynthesisBasis& basis,
                        const CompilerTarget& target,
                        NativeCostAnalysis& analysis, const SiteMap* sites)
      : OpInterfaceRewritePattern(context), basis(basis), target(target),
        analysis(analysis), sites(sites) {}

  CompilerTarget::SynthesisBasis basis;
  const CompilerTarget& target;
  NativeCostAnalysis& analysis;
  const SiteMap* sites;

  LogicalResult matchAndRewrite(UnitaryOpInterface op,
                                PatternRewriter& rewriter) const override {
    if (!op.isTwoQubit() || !isWalkableUnitaryShell(op.getOperation())) {
      return failure();
    }
    auto placement = getOperationSites(op.getInputQubits(), sites);
    const auto operationSites = knownSites(placement);
    return decomposition::fusePauliRotationRun(rewriter, op, basis, target,
                                               operationSites, analysis);
  }
};

struct TargetNativeSynthesisPass final
    : impl::TargetNativeSynthesisBase<TargetNativeSynthesisPass> {
  using TargetNativeSynthesisBase::TargetNativeSynthesisBase;

  explicit TargetNativeSynthesisPass(bool preserveUnitary)
      : cleanup_(true), preserveUnitary_(preserveUnitary) {}

protected:
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    bool needsComposition = false;
    const bool wiresOnly =
        cleanup_ && cleanupWires(moduleOp, &needsComposition);
    if (cleanup_ && !wiresOnly) {
      OpPassManager pm(ModuleOp::getOperationName());
      pm.addPass(mqt::createStructuredCanonicalizer());
      // Share classical reads before synthesis splits their uses.
      pm.addPass(createCSEPass());
      if (failed(runPipeline(pm, moduleOp))) {
        return signalPassFailure();
      }
    }
    const auto& environment = getAnalysis<TargetEnvironmentAnalysis>();
    if (!environment) {
      moduleOp.emitError()
          << "target-native synthesis requires a valid mqt.target_env: "
          << environment.error();
      signalPassFailure();
      return;
    }
    const CompilerTarget& target = environment.environment().target();
    const bool dropGlobalPhases = environment.environment().dropsGlobalPhases();
    const auto& targetBasis = target.synthesisBasis();
    auto emissionBasis = targetBasis;
    const bool equatorial = targetBasis && targetBasis->isEquatorial();
    if (equatorial) {
      // Keep local factors compact until their Z frames can be propagated.
      emissionBasis->singleQubit = CompilerTarget::SingleQubitBasis::ZYZ;
    }
    // Preserve native operations outside the explicit composition patterns.
    // Gate composition does not change control flow; avoid repeated CFG
    // cleanup.
    const auto compositionConfig = mqt::localRewriteConfig()
                                       .setUseTopDownTraversal()
                                       .enableFolding(false)
                                       .enableConstantCSE(false);
    mqt::normalizeGlobalPhases(moduleOp, dropGlobalPhases);
    const bool indexed = environment.environment().supportsIndexedQubits();
    const auto& payload = environment.environment().payloadSpecification();
    const auto& format = payload.format();
    const bool supportsFloatBranches =
        (format.id == mqt::QIR_FORMAT_ID &&
         format.profile == mqt::QIR_ADAPTIVE_PROFILE) ||
        (format.id == mqt::OPENQASM_FORMAT_ID && payload.versionRange() &&
         payload.versionRange()->withinMajor(3));
    const bool canEmitRuntimeBranches =
        supportsFloatBranches &&
        llvm::any_of(payload.capabilities(), [](const auto& capability) {
          return capability.id == ProgramCapability::FORWARD_BRANCHING &&
                 capability.value == 0 && capability.constraints.empty();
        });
    const bool checkTopology =
        !indexed && target.connectivityKind() ==
                        CompilerTarget::Connectivity::Kind::Explicit;
    const bool uniform = target.hasUniformOperationSupport();
    bool needsSites = !uniform;
    bool hasSwaps = false;
    const auto topology = [&](Operation* op, ArrayRef<SiteId> placement) {
      // Uniform capabilities cover legal placements only. Keep the exact
      // queries for malformed input to standalone synthesis.
      if (placement.empty()) {
        if (auto wire = dyn_cast<StaticOp>(op)) {
          const auto site = static_cast<SiteId>(wire.getIndex());
          needsSites = needsSites || !target.vertexForSite(site);
        }
      } else if (placement.size() == 2 && placement[0] == placement[1]) {
        needsSites = true;
      }
      hasSwaps |= isa<SWAPOp>(op);
      return checkTopology ? verifyTopology(op, placement, target) : success();
    };
    auto sites = target.hasDeviceConstraints()
                     ? collectStaticSites(moduleOp, indexed, topology,
                                          /*retain=*/!uniform)
                     : FailureOr<SiteMap>(SiteMap{});
    if (uniform && needsSites && succeeded(sites)) {
      sites = collectStaticSites(moduleOp, indexed, topology);
    }
    if (failed(sites)) {
      signalPassFailure();
      return;
    }

    // Fusion and lowering act on the same wires. After checking topology
    // and regional joins, uniform targets need no further site tracking.
    if (!needsSites) {
      *sites = SiteMap{};
    }
    SynthesisListener listener(*sites);
    auto* fusionListener = cleanup_ && sites->empty() ? nullptr : &listener;
    IRRewriter rewriter(&getContext(), fusionListener);
    NativeCostAnalysis analysis(compilationSeed(moduleOp, seed));
    // Uniform targets only need this pass for powers, equatorial
    // rotations and runtime parameters. Numeric fusion follows below.
    const bool numeric = wiresOnly && uniform && !needsComposition;
    if (targetBasis && !numeric) {
      RewritePatternSet patterns(&getContext());
      // Splitting a fused modifier can expose a power of a global phase.
      // It has no wires for the one- and two-qubit synthesis below.
      PowOp::getLoweringPatterns(patterns, &getContext());
      decomposition::populateRotationCompositionPatterns(patterns);
      if (!uniform) {
        mqt::populateTwoQubitRotationPatterns(patterns, &target, &*sites);
      }
      if (!target.entanglerCandidates().empty()) {
        patterns.add<ComposePauliRotations>(&getContext(), *emissionBasis,
                                            target, analysis, &*sites);
      }
      auto config = compositionConfig;
      if (failed(applyPatternsGreedily(moduleOp, std::move(patterns),
                                       config.setListener(fusionListener)))) {
        signalPassFailure();
        return;
      }
    }
    if (targetBasis) {
      decomposition::SingleQubitRunFusion fusion(
          *targetBasis, &target,
          GreedyRewriteConfig{}.setListener(fusionListener));
      if (failed(fuseGateRuns(rewriter, moduleOp, *emissionBasis, analysis,
                              &target, &*sites, Stage::NativeSynthesis,
                              equatorial ? nullptr : &fusion))) {
        signalPassFailure();
        return;
      }
    }
    if (hasSwaps && numeric && !preserveUnitary_ && !needsSites &&
        targetBasis && targetBasis->entangler &&
        (targetBasis->entangler->gate == CompilerTarget::GateKind::CX ||
         targetBasis->entangler->gate == CompilerTarget::GateKind::CZ) &&
        !mqt::usesVirtualCZ(moduleOp) &&
        failed(transferIntoCleanAncillas(moduleOp, target, rewriter))) {
      return signalPassFailure();
    }
    if (targetBasis) {
      mqt::normalizeGlobalPhases(moduleOp, rewriter, dropGlobalPhases);
    }
    auto entryToDrop =
        dropGlobalPhases ? mqt::getEntryPoint(moduleOp) : nullptr;
    decomposition::SynthesisPhases phases(entryToDrop);
    auto* emissionListener = cleanup_ ? nullptr : &listener;
    rewriter.setListener(emissionListener);
    // Rewrite users before producers so each unvisited operation retains its
    // original operands and their collected sites. Native gates are already
    // ordered here. Only two-qubit lowering can introduce gates to orient.
    NativeEmission emission(rewriter, phases, canEmitRuntimeBranches, hasSwaps);
    const auto result = moduleOp->walk<WalkOrder::PreOrder, ReverseIterator>(
        [&, inputSites =
                std::exchange(*sites, SiteMap{})](UnitaryOpInterface unitary) {
          if (isa<BarrierOp, GPhaseOp>(unitary.getOperation()) ||
              (!unitary.isSingleQubit() && !unitary.isTwoQubit()) ||
              (equatorial && unitary.isSingleQubit())) {
            return WalkResult::skip();
          }
          auto operationSites =
              getOperationSites(unitary.getInputQubits(), &inputSites);
          const auto synthesized =
              lowerNative(unitary, target, emissionBasis,
                          knownSites(operationSites), analysis, &emission);
          return !synthesized ? WalkResult::interrupt() : WalkResult::skip();
        });
    if (result.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    if (cleanup_) {
      cancelCommutingPairs(moduleOp, emissionBasis ? &*emissionBasis : nullptr);
      // Pair the remaining runs before local fusion absorbs the corrections.
      if (!target.entanglerCandidates().empty() &&
          !mqt::usesVirtualCZ(moduleOp)) {
        if (!uniform) {
          sites = collectStaticSites(moduleOp, indexed, topology);
          if (failed(sites)) {
            return signalPassFailure();
          }
        }
        pairBlocks(moduleOp, target, analysis, *sites, emission,
                   *emissionBasis);
      }
    }
    // Uniform capabilities cover both directions of every legal coupling.
    if (emission.needsOrientation && !uniform &&
        llvm::any_of(target.operations(), [](const auto& operation) {
          return llvm::any_of(operation.siteTuples(), [](const auto& tuple) {
            return tuple.sites().size() == 2;
          });
        })) {
      const auto orient =
          [&](Operation* operation,
              MutableArrayRef<SiteId> placement) -> LogicalResult {
        if (placement.size() != 2 || isa<BarrierOp>(operation)) {
          return success();
        }
        auto gate = cast<UnitaryOpInterface>(operation);
        const auto reverse =
            nativeOrientation(gate, target, knownSites(placement));
        if (!reverse) {
          return gate.emitError(
              "generated operation has no supported native locus");
        }
        if (*reverse) {
          reorderTwoQubitOperation(rewriter, gate);
          std::swap(placement[0], placement[1]);
        }
        return success();
      };
      // Synthesis can introduce branches with new placed block arguments.
      if (failed(collectStaticSites(moduleOp, indexed, orient,
                                    /*retain=*/false))) {
        signalPassFailure();
        return;
      }
    }
    // Local composition and frame propagation use the selected basis directly.
    if (targetBasis && !equatorial) {
      if (numeric) {
        composeNumericRuns(moduleOp, *targetBasis, emission);
      } else {
        RewritePatternSet patterns(&getContext());
        decomposition::populateRotationCompositionPatterns(patterns, &target);
        decomposition::populateFuseSingleQubitUnitaryRunsPatterns(
            patterns, *targetBasis, &target, &phases);
        auto config = compositionConfig;
        if (failed(composeNativeSingleQubitRuns(
                moduleOp, std::move(patterns),
                config.setListener(emissionListener)))) {
          signalPassFailure();
          return;
        }
      }
    }

    phases.flush(rewriter);
    // Propagate frames after local fusion: resynthesizing the shifted runs
    // can trade virtual Z gates for additional physical rotations.
    if (targetBasis) {
      if (failed(decomposition::propagateZFrames(rewriter, moduleOp, target,
                                                 preserveUnitary_))) {
        signalPassFailure();
        return;
      }
    }
    if (format.id == mqt::IQM_JSON_FORMAT_ID) {
      if (auto entry = mqt::getEntryPoint(moduleOp)) {
        for (auto branch : entry.getOps<IfOp>()) {
          if (failed(lowerIQMFeedback(branch, rewriter, target))) {
            return signalPassFailure();
          }
        }
      }
    }
    // Earlier steps treat bounds that cover every angle as absent.
    if (target.wrapsAngles()) {
      const auto wrap = [&](Operation* op, ArrayRef<SiteId> sites) {
        const CompilerTarget::OperationCapability* capability = nullptr;
        if (!target.conforms(op, knownSites(sites), &capability) &&
            capability) {
          wrapAngles(rewriter, cast<UnitaryOpInterface>(op), *capability,
                     phases, op->getParentOp() != entryToDrop);
        }
        return success();
      };
      if (!needsSites) {
        moduleOp.walk<WalkOrder::PreOrder>([&](UnitaryOpInterface gate) {
          static_cast<void>(wrap(gate, {}));
          return WalkResult::skip();
        });
      } else if (failed(collectStaticSites(moduleOp, indexed, wrap,
                                           /*retain=*/false))) {
        return signalPassFailure();
      }
      phases.flush(rewriter);
    }
    if (targetBasis || target.wrapsAngles()) {
      mqt::normalizeGlobalPhases(moduleOp, rewriter, dropGlobalPhases);
    }
    // Leave an already-native standalone input untouched.
    if (!cleanup_ && !listener.emittedLiteral) {
      return;
    }
    if (!cleanupWires(moduleOp) && cleanup_) {
      DominanceInfo dominance;
      eliminateCommonSubExpressions(rewriter, dominance, moduleOp);
    }
  }

private:
  bool cleanup_ = false;
  bool preserveUnitary_ = true;
};

struct VerifyTargetConformancePass final
    : impl::VerifyTargetConformanceBase<VerifyTargetConformancePass> {

protected:
  void runOnOperation() override {
    markAllAnalysesPreserved();
    ModuleOp moduleOp = getOperation();
    const auto& environment = getAnalysis<TargetEnvironmentAnalysis>();
    if (!environment) {
      moduleOp.emitError()
          << "target conformance requires a valid mqt.target_env: "
          << environment.error();
      signalPassFailure();
      return;
    }
    const CompilerTarget& target = environment.environment().target();
    const bool indexed = environment.environment().supportsIndexedQubits();
    const bool checkTopology =
        !indexed && target.connectivityKind() ==
                        CompilerTarget::Connectivity::Kind::Explicit;
    const bool iqm =
        environment.environment().payloadSpecification().format().id ==
        mqt::IQM_JSON_FORMAT_ID;
    SiteMap measured;
    const auto verify = [&](Operation* operation,
                            ArrayRef<SiteId> placement) -> LogicalResult {
      if (iqm && !placement.empty() &&
          failed(verifyIQMFeedback(operation, placement, target, measured))) {
        return failure();
      }
      if (auto staticOp = dyn_cast<StaticOp>(operation)) {
        const auto site = static_cast<SiteId>(staticOp.getIndex());
        return target.vertexForSite(site)
                   ? success()
                   : staticOp.emitError()
                         << "target does not contain static site " << site;
      }
      if (target.conforms(operation, knownSites(placement))) {
        return success();
      }
      auto gate = dyn_cast<UnitaryOpInterface>(operation);
      if (!gate && !isa<DelayOp, MeasureOp, ResetOp>(operation)) {
        return success();
      }
      if (checkTopology &&
          failed(verifyTopology(operation, placement, target))) {
        return failure();
      }
      const auto arity = gate ? gate.getNumQubits() : 1;
      const auto parameterCount =
          gate ? gate.getNumParams() : size_t{isa<DelayOp>(operation)};
      return operation->emitError()
             << "target does not support operation '" << operation->getName()
             << "' with arity " << arity << " and " << parameterCount
             << " parameter(s)";
    };
    if (target.hasDeviceConstraints()
            ? failed(collectStaticSites(moduleOp, indexed, verify,
                                        /*retain=*/false))
            : moduleOp
                  .walk<WalkOrder::PreOrder>([&](Operation* operation) {
                    if (failed(verify(operation, {}))) {
                      return WalkResult::interrupt();
                    }
                    return isa<UnitaryOpInterface>(operation)
                               ? WalkResult::skip()
                               : WalkResult::advance();
                  })
                  .wasInterrupted()) {
      signalPassFailure();
    }
  }
};

} // namespace

using PlacementCosts = DenseMap<size_t, double>;

/// A missing tuple is illegal. A completely uncalibrated operation only
/// constrains support. Normalize to the best tuple for a tighter lower bound.
static PlacementCosts
placementCosts(const CompilerTarget::OperationCapability& cap,
               const CompilerTarget& target) {
  const auto fidelity = [&](const auto& tuple) {
    return tuple.fidelity().value_or(cap.fidelity().value_or(0.));
  };
  double best = 0.;
  for (const auto& tuple : cap.siteTuples()) {
    best = std::max(best, fidelity(tuple));
  }
  const double offset = best == 0 ? 0 : std::log(best);
  PlacementCosts costs;
  costs.reserve(cap.siteTuples().size());
  for (const auto& tuple : cap.siteTuples()) {
    const double value = fidelity(tuple);
    if (best == 0 || value > 0) {
      auto sites = tuple.sites();
      const auto a = *target.vertexForSite(sites.front());
      const auto b = *target.vertexForSite(sites.back());
      costs.try_emplace(a * target.numSites() + b,
                        best == 0 ? 0 : offset - std::log(value));
    }
  }
  return costs;
}

namespace {
struct PlacementTerm {
  size_t a;
  size_t b;
  const PlacementCosts* costs;
  size_t count;

  [[nodiscard]] double score(ArrayRef<size_t> mapping,
                             const CompilerTarget& target) const {
    const auto x = mapping[a];
    const auto y = mapping[b];
    constexpr double unavailable = std::numeric_limits<double>::infinity();
    if (costs->empty()) {
      return x == y || target.areAdjacent(x, y) ? 0. : unavailable;
    }
    const auto it = costs->find(x * target.numSites() + y);
    return it == costs->end() ? unavailable
                              : it->second * static_cast<double>(count);
  }
};

} // namespace

/// Search for a cheaper embedding without changing the routed gates.
static SmallVector<size_t> bestPlacement(ArrayRef<PlacementTerm> terms,
                                         const CompilerTarget& target) {
  const size_t width = target.numSites();
  struct Step {
    size_t parent;
    bool ordered = false;
    SmallVector<const PlacementTerm*, 4> incident;
    int next = -1;
    double partial = 0.;
  };
  SmallVector<Step, 8> steps(width, Step{.parent = width, .incident = {}});
  for (const auto& term : terms) {
    steps[term.a].incident.push_back(&term);
    if (term.a != term.b) {
      steps[term.b].incident.push_back(&term);
    }
  }

  // Traverse each component once. Only the later endpoint scores a pair.
  auto current = Layout<size_t>::identity(width);
  auto mapping = current.getProgramToHardware();
  double minimum = 0.;
  SmallVector<size_t> order;
  for (size_t root = 0; root < width; ++root) {
    if (steps[root].ordered || steps[root].incident.empty()) {
      continue;
    }
    auto i = order.size();
    order.push_back(root);
    for (; i < order.size(); ++i) {
      const auto wire = order[i];
      auto& step = steps[wire];
      step.ordered = true;
      llvm::erase_if(step.incident, [&](const PlacementTerm* term) {
        const auto other = term->a == wire ? term->b : term->a;
        auto& next = steps[other];
        if (next.ordered) {
          minimum += term->score(mapping, target);
          return false;
        }
        if (next.parent == width) {
          next.parent = wire;
          order.push_back(other);
        }
        return true;
      });
    }
  }
  if (!std::isfinite(minimum) || minimum == 0.) {
    return {};
  }
  // Keep the incumbent when reordering the sum only changes roundoff.
  const double tolerance = minimum * std::numeric_limits<double>::epsilon() *
                           static_cast<double>(terms.size());
  // Cap candidate sites, including failed extensions on disconnected graphs.
  size_t budget = 4096;
  // Each partial assignment is a full permutation of the sites. Swapping
  // two free sites never disturbs an earlier assignment.
  SmallVector<size_t> best;
  llvm::SmallBitVector available(width, true);
  size_t depth = 0;
  while (budget > 0) {
    const auto wire = order[depth];
    auto& step = steps[wire];
    size_t site = width;
    if (step.parent == width) {
      step.next = step.next < 0 ? available.find_first()
                                : available.find_next(step.next);
      if (step.next >= 0) {
        site = static_cast<size_t>(step.next);
      }
    } else {
      auto neighbors = target.explicitNeighbours(mapping[step.parent]);
      if (std::cmp_less(++step.next, neighbors.size())) {
        site = neighbors[step.next];
      }
    }
    if (site == width) {
      if (depth == 0) {
        break;
      }
      step.next = -1;
      available.set(mapping[order[--depth]]);
      continue;
    }
    --budget;
    if (!available.test(site)) {
      continue;
    }
    current.swap(mapping[wire], site);
    double score = step.partial;
    for (const auto* term : step.incident) {
      score += term->score(mapping, target);
      if (score + tolerance >= minimum) {
        break;
      }
    }
    if (score + tolerance >= minimum) {
      continue;
    }
    if (depth + 1 == order.size()) {
      minimum = score;
      best.assign(mapping.begin(), mapping.end());
    } else {
      available.reset(site);
      steps[order[++depth]].partial = score;
    }
  }
  return best;
}

void improveFidelity(ModuleOp moduleOp, const CompilerTarget& target) {
  auto attr = moduleOp->getAttr(mqt::kLayoutAttr);
  if (!attr || target.connectivityKind() !=
                   CompilerTarget::Connectivity::Kind::Explicit) {
    return;
  }
  // If two capabilities accept the same gate, moving it may change its native
  // spelling and calibration. Different fixed parameters rule this out.
  using Capability = CompilerTarget::OperationCapability;
  const auto overlap = [](const Capability& a, const Capability& b) {
    return a.canonicalName() == b.canonicalName() &&
           (a.numParameters() != b.numParameters() ||
            llvm::all_of(llvm::enumerate(a.fixedParameters()),
                         [&](const auto& parameter) {
                           const auto [i, value] = parameter;
                           return !value || b.acceptsParameter(i, value);
                         }));
  };
  bool calibrated = false;
  for (const auto [i, op] : llvm::enumerate(target.operations())) {
    if (llvm::any_of(target.operations().take_front(i),
                     [&](const auto& other) { return overlap(op, other); })) {
      return;
    }
    auto fidelities = llvm::map_range(
        op.siteTuples(), [](const auto& t) { return t.fidelity(); });
    calibrated = calibrated || !llvm::all_equal(fidelities);
  }
  if (!calibrated) {
    return;
  }
  auto layout =
      mqt::QubitLayout::fromAttr(attr, [&] { return moduleOp.emitError(); });
  if (failed(layout) || !layout->sites ||
      ArrayRef(*layout->sites) != target.siteIds()) {
    return;
  }
  using Counts = llvm::MapVector<std::pair<size_t, size_t>, size_t>;
  llvm::MapVector<const Capability*, Counts> counts;
  const auto record = [&](Operation* op, ArrayRef<SiteId> sites) {
    if (sites.empty() || isa<BarrierOp>(op)) {
      return success();
    }
    if (sites.size() > 2 || !knownSites(sites)) {
      return failure();
    }
    auto ctrl = dyn_cast<CtrlOp>(op);
    auto gate = dyn_cast_or_null<UnitaryOpInterface>(
        ctrl ? getSingleTargetGate(ctrl) : op);
    const auto match = target.findOperation(
        gate ? gate.getBaseSymbol() : op->getName().stripDialect(),
        sites.size(), gate ? gate.getNumParams() : 0,
        [&](size_t i) { return gate.getParameter(i); }, sites,
        ctrl ? ctrl.getNumControls() : 0);
    if (!match.capability || match.genericControls) {
      return failure();
    }
    ++counts[match.capability][{*target.vertexForSite(sites.front()),
                                *target.vertexForSite(sites.back())}];
    return success();
  };
  if (failed(collectStaticSites(moduleOp, /*indexed=*/false, record,
                                /*retain=*/false)) ||
      counts.empty()) {
    return;
  }
  SmallVector<PlacementCosts, 4> costs;
  costs.reserve(counts.size());
  SmallVector<PlacementTerm> terms;
  for (const auto& [cap, gates] : counts) {
    // A readout or gate repeated equally on every site has constant cost.
    if (gates.size() == target.numSites() &&
        cap->arity() == Capability::Arity::fixed(1) &&
        llvm::all_equal(llvm::make_second_range(gates))) {
      continue;
    }
    const auto& table = costs.emplace_back(placementCosts(*cap, target));
    for (const auto& [pair, count] : gates) {
      terms.push_back(
          {.a = pair.first, .b = pair.second, .costs = &table, .count = count});
    }
  }
  auto mapping = bestPlacement(terms, target);
  if (mapping.empty() ||
      failed(layout->place({mapping.begin(), mapping.end()}))) {
    return;
  }
  layout->sites.emplace(target.siteIds().begin(), target.siteIds().end());
  moduleOp->setAttr(mqt::kLayoutAttr, layout->toAttr(moduleOp.getContext()));
  for (auto root : mqt::getEntryPoint(moduleOp).front().getOps<StaticOp>()) {
    const auto old =
        *target.vertexForSite(static_cast<SiteId>(root.getIndex()));
    root.setIndex(static_cast<uint64_t>(target.siteForVertex(mapping[old])));
  }
}

void populateTargetNativeSynthesisPipeline(OpPassManager& pm,
                                           bool preserveUnitary) {
  pm.addPass(std::make_unique<TargetNativeSynthesisPass>(preserveUnitary));
  pm.addPass(createVerifyTargetConformance());
}

} // namespace mlir::qco
