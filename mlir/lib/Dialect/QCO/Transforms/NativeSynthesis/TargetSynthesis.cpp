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
#include "mqt/Dialect/MQT/Transforms/GlobalPhaseNormalization.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Utils/Angles.h"
#include "mqt/Dialect/MQT/Utils/ConstantFolding.h"
#include "mqt/Dialect/MQT/Utils/Modifiers.h"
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
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Rewrite/PatternApplicator.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/FoldUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/xxhash.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <utility>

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
  SmallVector<Operation*> ops; ///< Members in dependency order.
  Matrix4x4 composed = Matrix4x4::identity();
  size_t numTwoQ = 0; ///< Number of two-qubit members.
  Value tailA;        ///< Current output wires of the run's tail.
  Value tailB;
};

} // namespace

// --- Run membership ------------------------------------------------------- //

/// Whether `op` is nested under a modifier body.
///
/// Such unitaries are handled through their shell op, so the top-level walk
/// skips them.
static bool isExcludedFromTopLevelUnitaryWalk(Operation* op) {
  return op->getParentOfType<CtrlOp, InvOp, PowOp>() != nullptr;
}

/// Whether `op` is a unitary shell the pass may rewrite at top level.
static bool isWalkableUnitaryShell(Operation* op) {
  return !isa<BarrierOp, GPhaseOp>(op) &&
         !isExcludedFromTopLevelUnitaryWalk(op);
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
    auto gate = uniqueUnitaryUser(wire);
    while (gate && gate.isSingleQubit() &&
           !isa<BarrierOp>(gate.getOperation())) {
      gate = uniqueUnitaryUser(gate.getOutputQubit(0));
    }
    return gate;
  };
  auto next = nextPair(head.getOutputQubit(0));
  return next && next.isTwoQubit() && next == nextPair(head.getOutputQubit(1));
}

bool feedsFromSameTwoQubitRun(UnitaryOpInterface op) {
  auto gate = previousRunBoundary(op.getInputQubit(0));
  return gate && gate.isTwoQubit() &&
         gate == previousRunBoundary(op.getInputQubit(1)) &&
         twoQubitRunMemberMatrix(gate).has_value();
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
  run.ops.push_back(op.getOperation());
  ++run.numTwoQ;
}

/// Appends a single-qubit gate on run wire `wireIndex` (0 = A, 1 = B).
static void absorbOneQubitIntoRun(FusableTwoQubitRun& run,
                                  UnitaryOpInterface op,
                                  const Matrix2x2& opMatrix,
                                  unsigned wireIndex) {
  run.composed.premultiplyByEmbedded1Q(opMatrix, wireIndex);
  run.ops.push_back(op.getOperation());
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
  run.ops.push_back(head.getOperation());
  run.numTwoQ = 1;

  while (true) {
    auto nextA = uniqueUnitaryUser(run.tailA);
    auto nextB = uniqueUnitaryUser(run.tailB);
    if (nextA && nextA == nextB) {
      auto matrix = twoQubitRunMemberMatrix(nextA);
      if (!matrix) {
        break;
      }
      absorbTwoQubitIntoRun(run, nextA, *matrix);
    } else if (auto matrixA = oneQubitRunMemberMatrix(nextA)) {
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
  for (Operation* member : llvm::reverse(run.ops)) {
    rewriter.eraseOp(member);
  }
}

namespace {

using SiteId = CompilerTarget::SiteId;
/// A runtime-selected wire has no statically known site.
inline constexpr SiteId DYNAMIC_SITE = -1;
using SiteMap = DenseMap<Value, SiteId>;

} // namespace

static SmallVector<Value> getQubitValues(ValueRange values,
                                         bool includeTensors = false) {
  return llvm::filter_to_vector(values, [includeTensors](Value value) {
    auto type = value.getType();
    auto tensor = dyn_cast<RankedTensorType>(type);
    return isa<QubitType>(type) || (includeTensors && tensor &&
                                    isa<QubitType>(tensor.getElementType()));
  });
}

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
        llvm::any_of(function.getArgumentTypes(), [](const auto type) {
          if (isa<QubitType>(type)) {
            return true;
          }
          const auto tensor = dyn_cast<RankedTensorType>(type);
          return tensor && isa<QubitType>(tensor.getElementType());
        })) {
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
        isa<qtensor::FromElementsOp, qtensor::ExtractOp, qtensor::InsertOp>(
            operation)) {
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

/// Normalize relative phase effects and discard only the unobservable global
/// phase of an entry point when the target cannot represent it.
static LogicalResult prepareGlobalPhases(ModuleOp moduleOp,
                                         const bool dropEntryPhase,
                                         RewriterBase* rewriter = nullptr) {
  IRRewriter defaultRewriter(moduleOp.getContext());
  auto& activeRewriter = rewriter != nullptr ? *rewriter : defaultRewriter;
  return dropEntryPhase
             ? mqt::normalizeAndDropEntryPhase(moduleOp, activeRewriter)
             : mqt::normalizeGlobalPhases(moduleOp, activeRewriter);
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

std::optional<bool> NativeCostAnalysis::nativeOrientation(
    UnitaryOpInterface operation, const CompilerTarget& target, Sites sites) {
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

std::optional<bool>
NativeCostAnalysis::entanglerOrientation(const CompilerTarget& target,
                                         CompilerTarget::Entangler entangler,
                                         Sites sites) {
  if (sites ? target.supports(entangler, *sites) : target.supports(entangler)) {
    return false;
  }
  if (sites &&
      target.supports(entangler, std::array{(*sites)[1], (*sites)[0]})) {
    // Symmetric recipes retain program order; legalization orders native gates.
    return entangler.gate == CompilerTarget::GateKind::CX ||
           entangler.gate == CompilerTarget::GateKind::ECR ||
           entangler.gate == CompilerTarget::GateKind::RZX;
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

std::optional<size_t> NativeCostTable::lookup(const Matrix4x4& matrix,
                                              uint64_t hash) const {
  const auto it = index_.find(hash);
  if (it == index_.end() || !sameMatrix(entries_[it->second].matrix, matrix)) {
    return std::nullopt;
  }
  return it->second;
}

static std::optional<Coordinates> weylCoordinates(const Matrix4x4& matrix,
                                                  uint64_t seed) {
  const auto weyl = decomposition::TwoQubitWeylDecomposition::create(
      matrix, decomposition::WEYL_DEFAULT_FIDELITY, seed);
  return weyl ? std::optional{weyl->coordinates()} : std::nullopt;
}

std::unique_ptr<const NativeCostTable>
NativeCostTable::precompute(Operation* root, uint64_t seed,
                            const CompilerTarget* target) {
  constexpr size_t capacity = 1024;
  auto result = std::make_unique<NativeCostTable>();
  result->seed_ = seed;
  const auto add = [&](const Matrix4x4& matrix,
                       std::optional<Coordinates> coords) {
    if (result->entries_.size() < capacity &&
        result->index_.try_emplace(matrixHash(matrix), result->entries_.size())
            .second) {
      result->entries_.emplace_back(matrix, coords);
    }
  };
  const auto swap = SWAPOp::getUnitaryMatrix();
  const auto addOrientations = [&](const Matrix4x4& matrix,
                                   std::optional<uint8_t> fixed) {
    if (result->index_.contains(matrixHash(matrix))) {
      return;
    }
    // SWAP conjugation preserves coordinates.
    const auto normal =
        fixed ? WEYL_VERTICES[*fixed] : weylCoordinates(matrix, seed);
    add(matrix, normal);
    add(matrix.reorderForQubits(1, 0), normal);
    const auto swapped = swap * matrix;
    const auto mirror =
        fixed ? WEYL_VERTICES[3 - *fixed] : weylCoordinates(swapped, seed);
    add(swapped, mirror);
    add(matrix * swap, mirror);
  };
  addOrientations(Matrix4x4::identity(), 0);
  result->target_ = target;
  NativeCostAnalysis analysis(seed, result.get());
  root->walk([&](Operation* op) {
    if (!target && result->entries_.size() == capacity) {
      return WalkResult::interrupt();
    }
    auto unitary = dyn_cast<UnitaryOpInterface>(op);
    const auto matrix = twoQubitRunMemberMatrix(unitary);
    if (!matrix) {
      return WalkResult::advance();
    }
    const auto fixed = getWeylVertex(op);
    if (result->entries_.size() < capacity) {
      addOrientations(*matrix, fixed);
      if (!feedsFromSameTwoQubitRun(unitary)) {
        const auto run = scanFusableTwoQubitRun(unitary, *matrix);
        if (run.ops.size() > 1 && (!fixed || run.numTwoQ > 1)) {
          addOrientations(run.composed, std::nullopt);
        }
      }
    }
    if (target) {
      if (const auto index = result->lookup(*matrix, matrixHash(*matrix))) {
        // Equal matrices can have different native support. Only the
        // individual operation's cost is reusable on every coupling.
        Gate gate{index, std::nullopt, fixed};
        if (target->hasUniformOperationSupport()) {
          gate.cost =
              analysis.operationCost(unitary, *target, std::nullopt, &*matrix);
          // Neither traversal can cancel this gate if its two inputs
          // come from different operations and its outputs diverge.
          gate.isolated = unitary.getInputQubit(0).getDefiningOp() !=
                              unitary.getInputQubit(1).getDefiningOp() &&
                          *unitary.getOutputQubit(0).user_begin() !=
                              *unitary.getOutputQubit(1).user_begin();
        }
        result->gates_.try_emplace(op, gate);
      }
    }
    return WalkResult::advance();
  });
  return result;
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
    return native && improves && !improves(native->numBasisUses) ? UNAVAILABLE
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
  if (shared_ != nullptr && shared_->seed_ == seed_) {
    if (const auto index = shared_->lookup(matrix, hash)) {
      return shared_->entries_[*index].coordinates;
    }
  }
  if (coordinates_.empty()) {
    coordinates_.resize(CACHE_SIZE);
  }
  auto& entry = coordinates_[hash % CACHE_SIZE];
  if (!entry || !sameMatrix(entry->matrix, matrix)) {
    const auto weyl = decomposition::TwoQubitWeylDecomposition::create(
        matrix, decomposition::WEYL_DEFAULT_FIDELITY, seed_);
    entry.emplace(matrix,
                  weyl ? std::optional{weyl->coordinates()} : std::nullopt);
    if (computed != nullptr) {
      *computed = weyl;
    }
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

/// The target already verified uniform support for every listed entangler.
/// Explicit placements still require checking site IDs and connectivity.
static std::optional<bool> recipeOrder(const CompilerTarget& target,
                                       CompilerTarget::Entangler entangler,
                                       NativeCostAnalysis::Sites sites) {
  return !sites && target.hasUniformOperationSupport()
             ? false
             : NativeCostAnalysis::entanglerOrientation(target, entangler,
                                                        sites);
}

static std::optional<Selection> selectEntangler(const CompilerTarget& target,
                                                NativeCostAnalysis::Sites sites,
                                                auto cost) {
  std::optional<Selection> best;
  for (const auto entangler : target.synthesisEntanglers()) {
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
  for (const auto entangler : target.synthesisEntanglers()) {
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
      const auto first = isa<RXXOp>(op)   ? XOp::getUnitaryMatrix()
                         : isa<RYYOp>(op) ? YOp::getUnitaryMatrix()
                                          : ZOp::getUnitaryMatrix();
      return LocalRotation{
          .first = first,
          .second = isa<RZXOp>(op) ? XOp::getUnitaryMatrix() : first,
          .phase = -*angle / 2.,
      };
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
      depths_(target.numSites()) {}

void NativeCostTracker::reset(WireDirection direction, bool trackTotals) {
  trackTotals_ = trackTotals;
  direction_ = direction;
  std::ranges::fill(partners_, partners_.size());
  std::ranges::fill(depths_, 0);
  trailingGates_.clear();
  if (direction == WireDirection::Backward) {
    trailingGates_.resize(partners_.size());
  }
  cancellations_.clear();
  count_ = depth_ = 0;
  available_ = true;
}

Matrix4x4 NativeCostTracker::withTrailingGates(Matrix4x4 matrix, size_t a,
                                               size_t b) const {
  for (size_t vertex : {a, b}) {
    if (const auto& gate = trailingGates_[vertex]) {
      matrix.premultiplyByEmbedded1Q(*gate, vertex == a ? 0 : 1);
    }
  }
  return matrix;
}

void NativeCostTracker::charge(size_t cost, size_t a, size_t b) {
  count_ += cost;
  if (cost != 0) {
    depths_[a] = depths_[b] = std::max(depths_[a], depths_[b]) + cost;
    depth_ = std::max(depth_, depths_[a]);
  }
}

size_t NativeCostTracker::pendingCost(size_t a, size_t b) {
  const auto& run = runs_[a];
  if (!run.composed) {
    return run.separateCost;
  }
  return analysis_.runCost(
      run.matrix, run.separateCost, target_,
      std::array{target_.siteForVertex(a), target_.siteForVertex(b)});
}

void NativeCostTracker::flush(size_t vertex) {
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
  std::ranges::fill(trailingGates_, std::nullopt);
}

void NativeCostTracker::appendPair(const Matrix4x4& matrix, size_t cost,
                                   size_t a, size_t b,
                                   std::optional<uint8_t> weylVertex) {
  const auto [first, second] = std::minmax(a, b);
  auto ordered = a < b ? matrix : matrix.reorderForQubits(1, 0);
  bool composed = false;
  if (direction_ == WireDirection::Backward) {
    composed = !weylVertex && (trailingGates_[a] || trailingGates_[b]);
    ordered = withTrailingGates(ordered, first, second);
    trailingGates_[a].reset();
    trailingGates_[b].reset();
  }
  if (partners_[a] != b) {
    flush(a);
    flush(b);
    runs_[first] = {
        .matrix = ordered,
        .separateCost = cost,
        .weylVertex = weylVertex,
        .composed = composed,
    };
    partners_[a] = b;
    partners_[b] = a;
    return;
  }
  auto& run = runs_[first];
  run.matrix = direction_ == WireDirection::Forward ? ordered * run.matrix
                                                    : run.matrix * ordered;
  run.separateCost += cost;
  run.weylVertex.reset();
  run.composed = true;
}

void NativeCostTracker::appendSingle(const Matrix2x2& matrix, size_t vertex) {
  if (!available_) {
    return;
  }
  if (direction_ == WireDirection::Backward) {
    auto& trailing = trailingGates_[vertex];
    trailing = trailing ? *trailing * matrix : matrix;
  } else if (const size_t partner = partners_[vertex];
             partner != partners_.size()) {
    auto& run = runs_[std::min(vertex, partner)];
    run.matrix.premultiplyByEmbedded1Q(matrix, vertex < partner ? 0 : 1);
    run.composed = !run.weylVertex;
  }
}

void NativeCostTracker::appendRecordedPair(Operation* operation, size_t a,
                                           size_t b) {
  if (!available_) {
    return;
  }
  if (prepared_ != nullptr) {
    auto it = prepared_->gates_.find(operation);
    if (it != prepared_->gates_.end() && it->second.isolated &&
        it->second.cost) {
      const auto& gate = it->second;
      appendPair(prepared_->entries_[*gate.index].matrix, *gate.cost, a, b,
                 gate.weylVertex);
      return;
    }
  }
  append(operation, std::array{a, b});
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
      if (direction_ == WireDirection::Backward) {
        trailingGates_[vertex].reset();
      }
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
      if (direction_ == WireDirection::Backward) {
        trailingGates_[vertex].reset();
      }
    } else {
      appendSingle(*matrix, vertex);
    }
    return;
  }
  const auto gate = prepared_ != nullptr ? prepared_->gates_.lookup(operation)
                                         : NativeCostTable::Gate{};
  const auto computed =
      gate.index ? std::nullopt : twoQubitRunMemberMatrix(unitary);
  const auto* twoQubitMatrix = gate.index
                                   ? &prepared_->entries_[*gate.index].matrix
                                   : (computed ? &*computed : nullptr);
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
               gate.index ? gate.weylVertex : getWeylVertex(operation));
  } else {
    flush(a);
    flush(b);
    if (direction_ == WireDirection::Backward) {
      trailingGates_[a].reset();
      trailingGates_[b].reset();
    }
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

  appendPair(SWAPOp::getUnitaryMatrix(), *cost, first, second,
             /*weylVertex=*/3);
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

  const std::array sites{
      target_.siteForVertex(first),
      target_.siteForVertex(second),
  };
  const auto& run = runs_[first];
  if (run.weylVertex) {
    const auto choice =
        selectWeyl(target_, sites, WEYL_VERTICES[3 - *run.weylVertex]);
    const auto separate = run.separateCost + standaloneCost;
    return choice && choice->count < separate
               ? -static_cast<int64_t>(separate - choice->count)
               : 0;
  }
  const size_t before = pendingCost(first, second);
  const auto swap = SWAPOp::getUnitaryMatrix();
  const auto matrix = direction_ == WireDirection::Forward
                          ? swap * run.matrix
                          : run.matrix * withTrailingGates(swap, first, second);
  const size_t after = analysis_.runCost(
      matrix, run.separateCost + standaloneCost, target_, sites);
  return static_cast<int64_t>(after) - static_cast<int64_t>(before) -
         static_cast<int64_t>(standaloneCost);
}

/// Return the axis preserved on every operand of a known Pauli rotation.
static mqt::PauliAxis commutingAxis(Operation* op) {
  using enum mqt::PauliAxis;
  if (isa<RZOp, POp, ZOp, SOp, SdgOp, TOp, TdgOp, RZZOp>(op)) {
    return Z;
  }
  if (isa<XOp, SXOp, SXdgOp, RXOp, RXXOp>(op)) {
    return X;
  }
  return isa<YOp, RYOp, RYYOp>(op) ? Y : I;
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
      v = decomposition::pauliFrame(commutingAxis(inner), from);
    }
    return {.numBasisUses = 1, .singleQubitFactors = {v.adjoint(), id, v, id}};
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
      .numBasisUses = 3,
      .singleQubitFactors = {v, v, v, v, v, v, id, id},
      .globalPhase = basis.xRotationViaHadamard ? 0. : std::numbers::pi,
  };

  // Lowering visits consumers first. Move each constant output run
  // through the SWAP to the opposite input and combine it with V.
  // Local factors use the order q1, q0, so output i maps to factor i.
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
    result.singleQubitFactors[i] = v * local;
  }
  return result;
}

/// Emit in native operand order and return the wires in program order.
static std::array<Value, 2>
emitFactors(IRRewriter& rewriter, UnitaryOpInterface op,
            const decomposition::TwoQubitNativeDecomposition& native,
            const CompilerTarget::SynthesisBasis& basis, bool reverse,
            decomposition::SynthesisPhases* phases = nullptr) {
  rewriter.setInsertionPoint(op);
  auto a = op.getInputQubit(0);
  auto b = op.getInputQubit(1);
  if (reverse) {
    std::swap(a, b);
  }
  auto [first, second, phase] =
      emitUnitary2QWeyl(rewriter, op.getLoc(), a, b, native, basis);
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
};
} // namespace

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
          const auto result = decomposition::synthesizeUnitary1QEuler(
              rewriter, op.getLoc(), qubit, matrix, /*runSize=*/0,
              /*hasNonBasisGate=*/true, *basis);
          phase += result->globalPhase;
          return result->qubit;
        };
        auto first = emitLocal(op.getInputQubit(0), local->first);
        auto second = emitLocal(op.getInputQubit(1), local->second);
        decomposition::emitGPhaseIfNeeded(rewriter, op.getLoc(), phase,
                                          &emit->phases);
        rewriter.replaceOp(operation, ValueRange{first, second});
      });
    }
  }
  if (const auto reverse = analysis.nativeOrientation(op, target, sites)) {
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
      operation->emitError()
          << "target-native synthesis cannot lower operation '"
          << operation->getName() << "': " << reason;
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
      const auto synthesized = decomposition::synthesizeUnitary1QEuler(
          rewriter, operation->getLoc(), op.getInputQubit(0), matrix,
          /*runSize=*/1, /*hasNonBasisGate=*/true, *basis);
      if (!synthesized) {
        llvm::reportFatalInternalError(
            "target single-qubit basis failed to synthesize a unitary matrix");
      }
      decomposition::emitGPhaseIfNeeded(rewriter, operation->getLoc(),
                                        synthesized->globalPhase,
                                        &emit->phases);
      rewriter.replaceOp(operation, synthesized->qubit);
    });
  }

  if (!basis->entangler) {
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
                                                  reverse, &emit->phases));
        return native.numBasisUses;
      };
  if (const auto fixed = getWeylVertex(operation, inner)) {
    const auto choice = selectWeyl(target, sites, WEYL_VERTICES[*fixed]);
    if (!choice) {
      return unsupported("no entangler is available in this placement");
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
        // SWAP = CX(0,1) CX(1,0) CX(0,1), with no local gates or global phase.
        const auto emitCX = [&](Value control, Value targetQubit) {
          return CtrlOp::create(
              rewriter, op.getLoc(), control, targetQubit, [&](Value wire) {
                return XOp::create(rewriter, op.getLoc(), wire)
                    .getOutputQubit(0);
              });
        };
        auto first = emitCX(op.getInputQubit(0), op.getInputQubit(1));
        auto middle =
            emitCX(first.getOutputTarget(0), first.getOutputControl(0));
        auto last =
            emitCX(middle.getOutputTarget(0), middle.getOutputControl(0));
        rewriter.replaceOp(operation, last.getResults());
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
                               choice->reverse, emit->canEmitRuntimeBranches));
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
  for (Operation* operation : run.ops) {
    auto unitary = cast<UnitaryOpInterface>(operation);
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
  if (native == nullptr || !improves(native->numBasisUses)) {
    return false;
  }

  auto [a, b] = emitFactors(rewriter, head, *native, basis, reverseEntangler);
  rewriter.replaceAllUsesWith(run.tailA, a);
  rewriter.replaceAllUsesWith(run.tailB, b);
  eraseFusableRun(rewriter, run);
  return true;
}

// A numeric run can only fuse at its head. Collect the inputs before
// rewriting so other circuits can use the greedy driver unchanged.
static bool composeNumericRuns(ModuleOp moduleOp,
                               const FrozenRewritePatternSet& patterns) {
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !entry.getBody().hasOneBlock() ||
      !llvm::hasSingleElement(moduleOp.getBody()->getOperations())) {
    return false;
  }
  const auto member = [](UnitaryOpInterface gate) {
    return gate && gate.isSingleQubit() && !isa<BarrierOp>(gate.getOperation());
  };
  SmallVector<Value> inputs;
  for (auto& op : entry.front()) {
    if (op.getNumRegions() != 0) {
      auto* body = getSingleTargetGate(dyn_cast<CtrlOp>(op));
      if (body == nullptr || body->getNumRegions() != 0) {
        return false;
      }
    }
    auto gate = dyn_cast<UnitaryOpInterface>(op);
    if (!member(gate)) {
      continue;
    }
    // Equatorial half turns also have a pair rewrite inside a run.
    if (isa<ROp>(op) || !gate.hasCompileTimeKnownUnitaryMatrix()) {
      return false;
    }
    auto input = gate.getInputQubit(0);
    if (!member(input.getDefiningOp<UnitaryOpInterface>()) &&
        member(uniqueUnitaryUser(gate.getOutputQubit(0)))) {
      inputs.push_back(input);
    }
  }
  PatternApplicator applicator(patterns);
  applicator.applyDefaultCostModel();
  PatternRewriter rewriter(moduleOp.getContext());
  for (auto input : inputs) {
    // The input survives replacement. A shorter run can now absorb
    // a Z rotation across the preceding entangler.
    while (member(uniqueUnitaryUser(input))) {
      auto* head = *input.user_begin();
      rewriter.setInsertionPoint(head);
      if (failed(applicator.matchAndRewrite(head, rewriter))) {
        break;
      }
    }
  }
  return true;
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
  std::array axes{Z, commutingAxis(body)};
  const auto axis = commutingAxis(rotation);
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

/// Returns whether two-qubit fusion changed the IR.
static FailureOr<bool>
fuseGateRuns(IRRewriter& rewriter, ModuleOp moduleOp,
             const CompilerTarget::SynthesisBasis& basis,
             NativeCostAnalysis& analysis, const CompilerTarget* target,
             const SiteMap* sites, Stage stage,
             decomposition::SingleQubitRunFusion* oneQubitFusion = nullptr) {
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
        if (!basis.entangler) {
          return WalkResult::advance();
        }
        if (unitary && unitary.isTwoQubit() && getWeylVertex(operation) &&
            !canRejoin(unitary)) {
          return WalkResult::advance();
        }
        const auto matrix = twoQubitRunMemberMatrix(unitary);
        if (!matrix) {
          return WalkResult::advance();
        }
        if (auto ctrl = dyn_cast<CtrlOp>(operation);
            ctrl && stage == Stage::NativeSynthesis &&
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
/// Linear wires and register writes cannot be common subexpressions. Leave
/// classical computations and control flow to the general cleanup passes.
static bool cleanupWires(ModuleOp moduleOp, bool beforeSynthesis,
                         bool* needsComposition = nullptr) {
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
        folder.insertKnownConstant(literal, literal.getValue());
      }
    } else if (auto function = dyn_cast<func::FuncOp>(op)) {
      wiresOnly &= function.getBody().hasOneBlock();
    } else if (!isa<UnitaryOpInterface, StaticOp, AllocOp, SinkOp, MeasureOp,
                    ResetOp, DelayOp, YieldOp, cbit::AllocOp, cbit::StoreOp,
                    cbit::WriteOp, func::ReturnOp>(op)) {
      wiresOnly = false;
    } else if (beforeSynthesis) {
      if (needsComposition != nullptr && !*needsComposition) {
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
    return beforeSynthesis && !wiresOnly ? WalkResult::interrupt()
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

static bool simplifyPairs(ModuleOp moduleOp,
                          const CompilerTarget::SynthesisBasis* basis);

namespace {

struct FuseTwoQubitGatesPass final
    : impl::FuseTwoQubitGatesBase<FuseTwoQubitGatesPass> {
  using Base::Base;

  FuseTwoQubitGatesPass() = default;
  explicit FuseTwoQubitGatesPass(const CompilerTarget& target)
      : target_(target) {}

protected:
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    const auto* target = target_ ? &*target_ : nullptr;
    if (useTarget) {
      const auto& environment = getAnalysis<TargetEnvironmentAnalysis>();
      if (!environment) {
        moduleOp.emitError()
            << "expected a valid mqt.target_env: " << environment.error();
        signalPassFailure();
        return;
      }
      target = &environment.environment().target();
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
    if (failed(changed) ||
        (*changed && failed(mlir::mqt::normalizeGlobalPhases(moduleOp)))) {
      signalPassFailure();
    }
  }

private:
  std::optional<CompilerTarget> target_;
};

/// Track generated wire sites during fusion. Standalone synthesis interns its
/// newly emitted constants while preserving untouched input operations.
class SynthesisListener final : public RewriterBase::Listener {
public:
  SynthesisListener(SiteMap& sites, bool standalone)
      : sites_(sites), standalone_(standalone) {}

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
    if (standalone_ && isa<arith::ConstantOp>(operation)) {
      generated_.insert(operation);
    }
  }

  void notifyOperationErased(Operation* operation) override {
    if (standalone_) {
      generated_.erase(operation);
    }
  }

  void foldLiterals(ModuleOp moduleOp) const {
    if (generated_.empty()) {
      return;
    }
    OperationFolder folder(moduleOp.getContext());
    moduleOp.walk([&](arith::ConstantOp literal) {
      if (generated_.contains(literal)) {
        folder.insertKnownConstant(literal, literal.getValue());
      }
    });
  }

private:
  SiteMap& sites_;
  bool standalone_;
  DenseSet<Operation*> generated_;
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

  explicit TargetNativeSynthesisPass(bool cleanup) : cleanup_(cleanup) {}

protected:
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    bool needsComposition = false;
    const bool wiresOnly =
        cleanup_ &&
        cleanupWires(moduleOp, /*beforeSynthesis=*/true, &needsComposition);
    if (cleanup_ && !wiresOnly) {
      OpPassManager pm(ModuleOp::getOperationName());
      pm.addPass(createCanonicalizerPass(CanonicalizerPassOptions{
          .regionSimplifyLevel = GreedySimplifyRegionLevel::Disabled,
      }));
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
    const auto compositionConfig =
        GreedyRewriteConfig{}
            .setUseTopDownTraversal()
            .setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled)
            .enableFolding(false)
            .enableConstantCSE(false);
    if (failed(prepareGlobalPhases(moduleOp, dropGlobalPhases))) {
      signalPassFailure();
      return;
    }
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
    SynthesisListener listener(*sites, !cleanup_);
    auto* fusionListener = cleanup_ && sites->empty() ? nullptr : &listener;
    IRRewriter rewriter(&getContext(), fusionListener);
    NativeCostAnalysis analysis(compilationSeed(moduleOp, seed));
    // Uniform targets only need this pass for powers, equatorial
    // rotations and runtime parameters. Numeric fusion follows below.
    if (targetBasis && (!wiresOnly || !uniform || needsComposition)) {
      RewritePatternSet patterns(&getContext());
      // Splitting a fused modifier can expose a power of a global phase.
      // It has no wires for the one- and two-qubit synthesis below.
      PowOp::getLoweringPatterns(patterns, &getContext());
      decomposition::populateRotationCompositionPatterns(patterns);
      if (!uniform) {
        mqt::populateTwoQubitRotationPatterns(patterns, &target, &*sites);
      }
      if (targetBasis->entangler) {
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
    if (targetBasis &&
        failed(prepareGlobalPhases(moduleOp, dropGlobalPhases, &rewriter))) {
      signalPassFailure();
      return;
    }
    decomposition::SynthesisPhases phases(
        dropGlobalPhases ? mqt::getEntryPoint(moduleOp) : nullptr);
    auto* emissionListener = cleanup_ ? nullptr : &listener;
    rewriter.setListener(emissionListener);
    // Rewrite users before producers so each unvisited operation retains its
    // original operands and their collected sites. Native gates are already
    // ordered here. Only two-qubit lowering can introduce gates to orient.
    NativeEmission emission{rewriter, phases, canEmitRuntimeBranches, hasSwaps};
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
        const auto reverse = NativeCostAnalysis::nativeOrientation(
            gate, target, knownSites(placement));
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
    // Let local fusion and frame propagation absorb the pair corrections.
    if (cleanup_) {
      simplifyPairs(moduleOp, emissionBasis ? &*emissionBasis : nullptr);
    }
    // Local composition and frame propagation use the selected basis directly.
    if (targetBasis && !equatorial) {
      RewritePatternSet patterns(&getContext());
      decomposition::populateRotationCompositionPatterns(patterns, &target);
      decomposition::populateFuseSingleQubitUnitaryRunsPatterns(
          patterns, *targetBasis, &target, &phases);
      auto config = compositionConfig;
      FrozenRewritePatternSet frozen(std::move(patterns));
      const bool composed =
          wiresOnly && uniform && composeNumericRuns(moduleOp, frozen);
      if (!composed &&
          failed(composeNativeSingleQubitRuns(
              moduleOp, frozen, config.setListener(emissionListener)))) {
        signalPassFailure();
        return;
      }
    }
    phases.flush(rewriter);
    // Propagate frames after local fusion: resynthesizing the shifted runs
    // can trade virtual Z gates for additional physical rotations.
    if (targetBasis) {
      if (failed(decomposition::propagateZFrames(rewriter, moduleOp, target))) {
        signalPassFailure();
        return;
      }
      if (failed(prepareGlobalPhases(moduleOp, dropGlobalPhases, &rewriter))) {
        signalPassFailure();
        return;
      }
    }
    if (!cleanup_) {
      listener.foldLiterals(moduleOp);
    } else if (!cleanupWires(moduleOp, /*beforeSynthesis=*/false)) {
      DominanceInfo dominance;
      eliminateCommonSubExpressions(rewriter, dominance, moduleOp);
    }
  }

private:
  bool cleanup_ = false;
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
    const auto verify = [&](Operation* operation,
                            ArrayRef<SiteId> placement) -> LogicalResult {
      if (auto staticOp = dyn_cast<StaticOp>(operation)) {
        const auto site = static_cast<SiteId>(staticOp.getIndex());
        return target.vertexForSite(site)
                   ? success()
                   : staticOp.emitError()
                         << "target does not contain static site " << site;
      }
      auto gate = dyn_cast<UnitaryOpInterface>(operation);
      if (!gate && !isa<DelayOp, MeasureOp, ResetOp>(operation)) {
        return success();
      }
      if (const auto sites = knownSites(placement);
          sites ? target.supports(operation, *sites)
                : target.supports(operation)) {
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

namespace {
struct PauliSegment {
  size_t id = 0;
  mqt::PauliAxis axis = mqt::PauliAxis::I;
  UnitaryOpInterface turn{};
  Matrix2x2 matrix = Matrix2x2::identity();
};
} // namespace

/// Reduce a controlled Pauli pair around a local unitary U.
///
/// In the Pauli eigenbases the two blocks are U and Z U Z. A flip
/// changes only the sign of the second block. For equal entry magnitudes,
/// applying S before U and U S† U† after the remaining CZ gives U and
/// -i Z U Z. An S on the other wire restores the relative phase.
static bool foldPair(IRRewriter& rewriter, CtrlOp first, CtrlOp last,
                     unsigned wire, PauliSegment& segment,
                     const CompilerTarget::SynthesisBasis& basis) {
  const auto& u = segment.matrix;
  const bool flip = std::abs(u(0, 0)) <= MATRIX_TOLERANCE;
  const bool balanced = std::abs(std::norm(u(0, 0)) - 0.5) <= MATRIX_TOLERANCE;
  if (!flip && !balanced) {
    return false;
  }
  const auto frame =
      decomposition::pauliFrame(commutingAxis(getSingleTargetGate(last)));
  double phase = 0;
  const auto emit = [&](unsigned i, Value qubit, const Matrix2x2& matrix) {
    auto& use = *qubit.use_begin();
    const auto result = decomposition::synthesizeUnitary1QEuler(
        rewriter, last.getLoc(), qubit,
        i == 0 ? matrix : frame * matrix * frame.adjoint(), 0, true, basis);
    phase += result->globalPhase;
    rewriter.modifyOpInPlace(use.getOwner(), [&] { use.set(result->qubit); });
  };
  const auto s = SOp::getUnitaryMatrix();
  rewriter.setInsertionPointAfter(last);
  emit(1 - wire, last.getOutputQubit(1 - wire),
       flip ? ZOp::getUnitaryMatrix() : s);
  if (flip) {
    rewriter.replaceOp(last, last.getInputQubits());
  } else {
    rewriter.setInsertionPoint(segment.turn);
    emit(wire, segment.turn.getInputQubit(0), s);
    rewriter.setInsertionPointAfter(last);
    emit(wire, last.getOutputQubit(wire), u * s.adjoint() * u.adjoint());
  }
  decomposition::emitGPhaseIfNeeded(rewriter, first.getLoc(), phase);
  rewriter.replaceOp(first, first.getInputQubits());
  return true;
}

/// Give each stretch of wire preserving the same Pauli a distinct ID.
/// Two controlled Paulis on the same segments cancel exactly.
static bool simplifyPairs(Block& block, IRRewriter& rewriter, bool multi,
                          const CompilerTarget* target,
                          const CompilerTarget::SynthesisBasis* basis) {
  using enum mqt::PauliAxis;
  using Key = SmallVector<size_t, 3>;
  struct Fold {
    Key before;
    Key after;
    CtrlOp last;
    unsigned wire;
    PauliSegment segment;
  };
  SmallVector<Fold> folds;
  // Operand addresses stay valid when we replace their incoming SSA values.
  DenseMap<OpOperand*, PauliSegment> active;
  DenseMap<Key, CtrlOp> pending;
  // Preserve fanout for placement. Removing a pair across another edge
  // on a control can break a cheaper joint decomposition.
  const bool routing =
      target != nullptr && target->connectivityKind() !=
                               CompilerTarget::Connectivity::Kind::AllToAll;
  size_t next = 0;
  bool changed = false;
  for (auto gate : llvm::make_early_inc_range(block.getOps<CtrlOp>())) {
    if (multi && active.empty() && gate.getNumControls() < 2) {
      continue;
    }
    auto* body = getSingleTargetGate(gate);
    const auto targetAxis = body != nullptr ? commutingAxis(body) : I;
    const bool candidate =
        (multi ? gate.getNumControls() >= 2 : gate.getNumControls() == 1) &&
        isa_and_present<XOp, YOp, ZOp>(body) &&
        (target == nullptr || !target->supports(gate));
    Key key;
    PauliSegment prior;
    unsigned wireIndex = 0;
    bool continues = true;
    bool keepsAxis = false;
    bool fresh = false;
    for (auto [i, input] : llvm::enumerate(gate->getOpOperands())) {
      const bool control = i < gate.getNumControls();
      const auto axis = control ? Z : targetAxis;
      auto it = active.find(&input);
      size_t id =
          it != active.end() && it->second.axis == axis ? it->second.id : 0;
      if (it != active.end()) {
        if (id != 0 && it->second.turn) {
          prior = it->second;
          wireIndex = static_cast<unsigned>(i);
          id = 0;
        }
        active.erase(it);
      }
      if (!candidate && (id == 0 || (routing && control))) {
        continue;
      }
      PauliSegment segment{.id = id != 0 ? id : ++next, .axis = axis};
      if (candidate) {
        fresh |= id == 0;
        key.push_back(segment.id);
      }
      // Follow commuting operations, then at most one numeric local run.
      auto wire = gate.getOutputQubit(i);
      auto* user = *wire.user_begin();
      while (user->getBlock() == &block && !isa<CtrlOp>(user)) {
        auto op = dyn_cast<UnitaryOpInterface>(user);
        if (segment.turn || commutingAxis(user) != axis) {
          const auto matrix = basis != nullptr && candidate
                                  ? oneQubitRunMemberMatrix(op)
                                  : std::nullopt;
          if (!matrix) {
            break;
          }
          if (!segment.turn) {
            segment.turn = op;
          }
          segment.matrix.premultiplyBy(*matrix);
        }
        wire = op.getOutputForInput(wire);
        user = *wire.user_begin();
      }
      if (user->getBlock() != &block || !isa<CtrlOp>(user)) {
        continues = false;
        continue;
      }
      if (segment.turn) {
        if (axis != Z) {
          const auto frame = decomposition::pauliFrame(axis);
          segment.matrix = frame.adjoint() * segment.matrix * frame;
        }
        // A whole run can preserve the axis even if its first gate does not.
        if (std::abs(segment.matrix(1, 0)) <= MATRIX_TOLERANCE) {
          segment.turn = {};
        }
      }
      keepsAxis |= !segment.turn;
      active.try_emplace(&*wire.use_begin(), segment);
    }
    if (!candidate) {
      continue;
    }
    // A later fold can restore at most one segment ID. If every
    // output turns, only a fold ending at this gate can still use it.
    continues &= keepsAxis;
    // A turn starts a new segment. A match across it requires the
    // other wire to keep its segment, even when the CZ inputs swap.
    Key before;
    if (prior.turn) {
      before = key;
      before[wireIndex] = prior.id;
      if (targetAxis == Z) {
        llvm::sort(before);
      }
    }
    llvm::sort(key.begin(), targetAxis == Z ? key.end() : key.end() - 1);
    if (prior.turn && pending.contains(before)) {
      folds.push_back({std::move(before), key, gate, wireIndex, prior});
      continues = true;
    }
    if (auto it = fresh ? pending.end() : pending.find(key);
        it != pending.end()) {
      auto first = it->second;
      pending.erase(it);
      rewriter.replaceOp(first, first.getInputQubits());
      rewriter.replaceOp(gate, gate.getInputQubits());
      changed = true;
    } else if (continues) {
      pending.try_emplace(key, gate);
    }
  }
  // Prefer exact cancellations and consume each gate at most once.
  for (auto& [before, after, last, wire, segment] : folds) {
    if (auto first = pending.lookup(before);
        first && pending.lookup(after) == last &&
        foldPair(rewriter, first, last, wire, segment, *basis)) {
      pending.erase(before);
      pending.erase(after);
      changed = true;
    }
  }
  return changed;
}

bool cancelCommutingPairs(Block& block, IRRewriter& rewriter, bool multi,
                          const CompilerTarget* target) {
  return simplifyPairs(block, rewriter, multi, target, nullptr);
}

static bool simplifyPairs(ModuleOp moduleOp,
                          const CompilerTarget::SynthesisBasis* basis) {
  // Removing a virtual CZ can force extra MOVEs after QCO lowering.
  auto env =
      moduleOp->getAttrOfType<mqt::TargetEnvAttr>(mqt::TargetEnvAttr::name);
  if (env && env.getRoutingTarget() &&
      llvm::any_of(env.getCompilationTarget().getOperations(), [](auto op) {
        auto name =
            op.getCanonicalName() ? op.getCanonicalName() : op.getName();
        return name.getValue().trim().equals_insensitive("move");
      })) {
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

bool cancelCommutingPairs(ModuleOp moduleOp) {
  return simplifyPairs(moduleOp, nullptr);
}

std::unique_ptr<Pass> createFuseTwoQubitGates(const CompilerTarget& target) {
  return std::make_unique<FuseTwoQubitGatesPass>(target);
}

void populateTargetNativeSynthesisPipeline(OpPassManager& pm) {
  pm.addPass(std::make_unique<TargetNativeSynthesisPass>(true));
  pm.addPass(createVerifyTargetConformance());
}

} // namespace mlir::qco
