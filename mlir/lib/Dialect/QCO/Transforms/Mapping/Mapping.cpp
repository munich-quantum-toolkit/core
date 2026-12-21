/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Dialect/QCO/Transforms/Mapping/Mapping.h"

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Mapping/Placement.h"
#include "mqt/Dialect/QCO/Transforms/NativeSynthesis/NativeCost.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/FunctionUtils.h"
#include "mqt/Dialect/QCO/Utils/Graph.h"
#include "mqt/Dialect/QCO/Utils/Layout.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QCO/Utils/Matrix.h"
#include "mqt/Dialect/QCO/Utils/Sorting.h"
#include "mqt/Dialect/QCO/Utils/WireIterator.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Support/RandomSeed.h"

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Threading.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/PagedVector.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/ADT/PriorityQueue.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/iterator_range.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <ranges>
#include <tuple>
#include <utility>
#include <vector>

#define DEBUG_TYPE "mapping-pass"

namespace mlir::qco {

using namespace mlir::qtensor;

#define GEN_PASS_DEF_MAPPINGPASS
#define GEN_PASS_DEF_PLACEMENTPASS
#include "mqt/Dialect/QCO/Transforms/Passes.h.inc"

namespace {

using Wires = SmallVector<Value>;

/// Widen this alias when targets need more than 65,535 sites.
using QubitIndex = uint16_t;
using QubitIndexPair = std::pair<QubitIndex, QubitIndex>;

struct TensorAllocation {
  qtensor::AllocOp allocation;
  SmallVector<Operation*> operations;
};

struct Computation {
  Wires wires;
  SmallVector<AllocOp> scalarAllocations;
  SmallVector<TensorAllocation> tensorAllocations;
};

/// Consume source labels while the existing placement loop replaces roots.
class LayoutRecorder {
public:
  LayoutRecorder(func::FuncOp func, const CompilerTarget& target)
      : module_(func->getParentOfType<ModuleOp>()) {
    auto count =
        module_->getAttrOfType<IntegerAttr>(mqt::kSourceQubitCountAttr);
    if (!count) {
      return;
    }
    layout_.emplace();
    layout_->initial.assign(target.numSites(), -1);
    layout_->inputCount = count.getInt();
    layout_->sites.emplace(target.siteIds().begin(), target.siteIds().end());
    valid_ = count.getInt() >= 0 &&
             std::cmp_less_equal(count.getInt(), target.numSites());
  }

  void record(Operation* root, std::optional<int64_t> slot, size_t vertex) {
    if (!layout_ || !valid_) {
      return;
    }
    auto indices =
        root->getAttrOfType<DenseI64ArrayAttr>(mqt::kSourceQubitIndicesAttr);
    if (!indices || !slot || *slot < 0 || *slot >= indices.size() ||
        vertex >= layout_->initial.size()) {
      valid_ = false;
      return;
    }
    const auto source = indices[*slot];
    if (source < 0 || source >= layout_->inputCount ||
        layout_->initial[source] != -1) {
      valid_ = false;
      return;
    }
    layout_->initial[source] = static_cast<int64_t>(vertex);
  }

  LogicalResult finish() {
    module_->removeAttr(mqt::kSourceQubitCountAttr);
    if (!valid_) {
      return module_.emitError(
          "input qubit identity was lost during placement");
    }
    if (!layout_) {
      return success();
    }
    // Compose the circuit-wire layout, including permutations of elided SWAPs.
    auto circuit = mqt::getCircuitLayout(module_, layout_->inputCount);
    if (failed(circuit)) {
      return failure();
    }
    if (failed(circuit->place(std::move(layout_->initial)))) {
      return module_.emitError("input qubits share a physical site");
    }
    circuit->sites = std::move(layout_->sites);
    module_->setAttr(mqt::kLayoutAttr, circuit->toAttr(module_.getContext()));
    return success();
  }

private:
  ModuleOp module_;
  std::optional<mqt::QubitLayout> layout_;
  bool valid_ = true;
};

} // namespace

/// Check the structural input contract before traversing qubit wires.
static LogicalResult validateRoutingOperations(func::FuncOp func) {
  if (!llvm::hasSingleElement(func.getBody())) {
    return func.emitError("mapping requires a single-block entry function");
  }

  const auto result =
      func.walk([](Operation* op) {
        if (isa<CallOpInterface>(op) &&
            (llvm::any_of(op->getOperandTypes(), isLinearQubitType) ||
             llvm::any_of(op->getResultTypes(), isLinearQubitType))) {
          op->emitError("inline calls that carry qubits before mapping");
          return WalkResult::interrupt();
        }

        if (op->getNumRegions() == 0 &&
            !isa<QCODialect, qtensor::QTensorDialect, cbit::CBitDialect>(
                op->getDialect()) &&
            !isMemoryEffectFree(op)) {
          const auto effects = getEffectsRecursively(op);
          if ((!isa<memref::MemRefDialect>(op->getDialect()) &&
               !isa<bufferization::MaterializeInDestinationOp>(op)) ||
              !effects || llvm::any_of(*effects, [](const auto& effect) {
                auto value = effect.getValue();
                return !value || !isa<BaseMemRefType>(value.getType());
              })) {
            op->emitError(
                "mapping supports classical side effects only through CBit "
                "operations, MemRef operations, or tensor initializers with "
                "value-associated MemRef effects; lower other side effects "
                "before mapping");
            return WalkResult::interrupt();
          }
        }

        if (auto unitary = dyn_cast<UnitaryOpInterface>(op);
            unitary && !isa<BarrierOp>(op) && unitary.getNumQubits() > 2) {
          unitary.emitError()
              << "cannot route an operation acting on "
              << unitary.getNumQubits()
              << " qubits; decompose it to one- and two-qubit operations first";
          return WalkResult::interrupt();
        }

        return WalkResult::advance();
      });

  return result.wasInterrupted() ? failure() : success();
}

/// Discover the dynamic qubit roots of the entry function.
///
/// Scalar `qco.alloc` operations define program qubits directly. For
/// `qtensor` allocations, placement assumes an extraction and insertion phase
/// where the i-th extract defines the i-th tensor-backed program qubit. Thus,
/// supported tensor programs have the following structure:
///
///   T ⨉ [qtensor::AllocOp]
/// → N ⨉ [qtensor::ExtractOp]
/// → (Computation)
/// → N ⨉ [qtensor::InsertOp]
/// → T ⨉ [qtensor::DeallocOp]
///
/// If any of the above assumptions are violated, the function returns
/// failure without changing the IR.
static FailureOr<Computation> discoverComputation(func::FuncOp func) {
  Computation computation;

  for (Operation& op : func.getOps()) {
    TypeSwitch<Operation*>(&op)
        .Case([&](AllocOp alloc) {
          computation.scalarAllocations.emplace_back(alloc);
        })
        .Case([&](qtensor::AllocOp alloc) {
          computation.tensorAllocations.emplace_back(
              TensorAllocation{.allocation = alloc});
        });
  }

  for (auto alloc : computation.scalarAllocations) {
    computation.wires.push_back(alloc.getResult());
  }

  for (auto& tensor : computation.tensorAllocations) {
    bool isInitPhase = true;
    Value current = tensor.allocation.getResult();
    while (true) {
      Operation* operation = *current.getUsers().begin();
      tensor.operations.emplace_back(operation);

      if (auto extract = dyn_cast<ExtractOp>(operation)) {
        if (!isInitPhase) {
          return func.emitError() << "must extract and insert all qubits at "
                                     "once";
        }

        auto qubit = extract.getResult();

        computation.wires.push_back(qubit);
        current = extract.getOutTensor();
        continue;
      }

      if (auto insert = dyn_cast<InsertOp>(operation)) {
        isInitPhase = false;
        current = insert.getResult();
        continue;
      }
      if (isa<DeallocOp>(operation)) {
        break;
      }
      return operation->emitError(
          "mapping requires a flat qtensor extract/insert chain ending in "
          "deallocation; lower tensor control flow before mapping");
    }
  }

  return computation;
}

/// Check that the target has one site for every discovered program qubit.
static LogicalResult checkCapacity(func::FuncOp func,
                                   const CompilerTarget& target,
                                   const Computation& computation) {
  if (target.numSites() > std::numeric_limits<QubitIndex>::max()) {
    return func.emitError()
           << "target site count exceeds mapping index capacity ("
           << +std::numeric_limits<QubitIndex>::max() << ")";
  }

  if (computation.wires.size() <= target.numSites()) {
    return success();
  }

  return func.emitError() << "requires " << computation.wires.size()
                          << " program qubits, but the target site count is "
                          << target.numSites();
}

/// Replace dynamic qubit roots with the target sites selected by `layout`.
///
/// Analogously to `discoverComputation`, the i-th extract operation defines
/// the i-th program qubit. The function assumes that discovery and capacity
/// checks succeeded.
static FailureOr<Wires> applyPlacement(Region& body,
                                       const CompilerTarget& target,
                                       const Layout<QubitIndex>& layout,
                                       const Computation& computation,
                                       IRRewriter& rewriter) {
  SmallVector<Value> staticQubits;
  const auto nhardware = layout.size();
  staticQubits.reserve(nhardware);

  rewriter.setInsertionPointToStart(&body.front());
  for (size_t hw = 0; hw < nhardware; ++hw) {
    auto op =
        StaticOp::create(rewriter, body.getLoc(), target.siteForVertex(hw));
    staticQubits.emplace_back(op.getQubit());
    rewriter.setInsertionPointAfter(op);
  }

  size_t prog = 0;

  LayoutRecorder recorder(cast<func::FuncOp>(body.getParentOp()), target);
  for (auto alloc : computation.scalarAllocations) {
    const auto vertex = layout.getHardwareIndex(prog++);
    recorder.record(alloc, 0, vertex);
    auto qubit = staticQubits[vertex];

    rewriter.replaceAllUsesWith(alloc.getResult(), qubit);
    rewriter.eraseOp(alloc);
  }

  for (const auto& tensor : computation.tensorAllocations) {
    for (Operation* operation : tensor.operations) {
      TypeSwitch<Operation*>(operation)
          .Case([&](ExtractOp op) {
            const auto vertex = layout.getHardwareIndex(prog++);
            recorder.record(tensor.allocation,
                            getConstantIntValue(op.getIndex()), vertex);
            auto qubit = staticQubits[vertex];

            rewriter.replaceAllUsesWith(op.getResult(), qubit);
            rewriter.replaceAllUsesWith(op.getOutTensor(), op.getTensor());
            rewriter.eraseOp(op);
          })
          .Case([&](InsertOp op) {
            rewriter.setInsertionPointAfter(op);
            SinkOp::create(rewriter, op.getLoc(), op.getScalar());
            rewriter.replaceAllUsesWith(op.getResult(), op.getDest());
            rewriter.eraseOp(op);
          })
          .Case([&](DeallocOp op) { rewriter.eraseOp(op); });
    }

    rewriter.eraseOp(tensor.allocation);
  }

  rewriter.setInsertionPoint(body.back().getTerminator());
  for (; prog < nhardware; ++prog) {
    const auto hw = layout.getHardwareIndex(prog);
    auto qubit = staticQubits[hw];

    SinkOp::create(rewriter, body.getLoc(), qubit);
  }

  if (failed(recorder.finish())) {
    return failure();
  }

  return staticQubits;
}

LogicalResult placeOnSites(func::FuncOp entry, const CompilerTarget& target,
                           DenseMap<Value, size_t> sites) {
  if (!sites.empty() && (failed(mqt::verifyEntryBlockQuantumAllocations(
                             entry->getParentOfType<ModuleOp>())) ||
                         failed(validateRoutingOperations(entry)))) {
    return failure();
  }
  const auto computation = discoverComputation(entry);
  if (failed(computation) ||
      failed(checkCapacity(entry, target, *computation))) {
    return failure();
  }
  const auto& wires = computation->wires;
  auto layout = Layout<QubitIndex>::identity(sites.empty() ? wires.size()
                                                           : target.numSites());
  for (size_t i = 0; i < wires.size() && !sites.empty(); ++i) {
    if (auto it = sites.find(wires[i]); it != sites.end()) {
      layout.swap(layout.getHardwareIndex(i), it->second);
      sites.erase(it);
    }
  }
  if (!sites.empty()) {
    return entry.emitError("cannot identify the roots of the placed qubits");
  }
  IRRewriter rewriter(entry.getContext());
  return success(succeeded(applyPlacement(entry.getFunctionBody(), target,
                                          layout, *computation, rewriter)));
}

/// Assign allocation slots to sites without traversing or expanding their uses.
static LogicalResult placeIndexedAllocations(func::FuncOp func,
                                             const CompilerTarget& target,
                                             IRRewriter& rewriter) {
  SmallVector<std::pair<Operation*, size_t>> allocations;
  size_t required = 0;
  for (Operation& op : func.getOps()) {
    size_t width = 0;
    if (isa<AllocOp>(op)) {
      width = 1;
    } else if (auto tensor = dyn_cast<qtensor::AllocOp>(op)) {
      auto size = getConstantIntValue(tensor.getSize());
      if (!size) {
        return tensor.emitError("placement requires a constant qubit count");
      }
      width = static_cast<size_t>(*size);
    } else {
      continue;
    }
    if (required > target.numSites() || width > target.numSites() - required) {
      return func.emitError()
             << "requires more program qubits than the target site count of "
             << target.numSites();
    }
    required += width;
    allocations.emplace_back(&op, width);
  }

  size_t vertex = 0;
  LayoutRecorder recorder(func, target);
  for (auto [alloc, width] : allocations) {
    rewriter.setInsertionPoint(alloc);
    int64_t slot = 0;
    const auto nextQubit = [&] {
      recorder.record(alloc, slot++, vertex);
      return StaticOp::create(rewriter, alloc->getLoc(),
                              target.siteForVertex(vertex++));
    };
    if (isa<AllocOp>(alloc)) {
      auto qubit = nextQubit();
      alloc->removeAttr(mqt::kSourceQubitIndicesAttr);
      qubit->setDiscardableAttrs(alloc->getDiscardableAttrDictionary());
      rewriter.replaceOp(alloc, qubit.getQubit());
      continue;
    }
    auto type = cast<RankedTensorType>(alloc->getResult(0).getType());
    SmallVector<Value> qubits;
    qubits.reserve(width);
    for (size_t index = 0; index < width; ++index) {
      qubits.push_back(nextQubit().getQubit());
    }
    auto tensor = qtensor::FromElementsOp::create(rewriter, alloc->getLoc(),
                                                  type, qubits);
    alloc->removeAttr(mqt::kSourceQubitIndicesAttr);
    tensor->setDiscardableAttrs(alloc->getDiscardableAttrDictionary());
    rewriter.replaceOp(alloc, tensor.getResult());
  }

  return recorder.finish();
}

/// Returns true, if a function has not been placed before.
static bool needsPlacement(func::FuncOp func) {
  if (!func.getOps<StaticOp>().empty()) {
    return false;
  }

  auto moduleOp = func->getParentOfType<ModuleOp>();
  return moduleOp->hasAttr(mqt::kSourceQubitCountAttr) ||
         !func.getOps<AllocOp>().empty() ||
         !func.getOps<qtensor::AllocOp>().empty();
}

namespace {

struct PlacementPass final : impl::PlacementPassBase<PlacementPass> {
protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    if (failed(verifyLinearity(moduleOp)) ||
        failed(mqt::verifyEntryBlockQuantumAllocations(moduleOp))) {
      signalPassFailure();
      return;
    }

    auto func = mqt::getEntryPoint(moduleOp);
    if (!func) {
      moduleOp.emitError() << "does not contain an entry point function";
      signalPassFailure();
      return;
    }

    if (!needsPlacement(func)) {
      return;
    }

    const auto& targetAnalysis = getAnalysis<TargetEnvironmentAnalysis>();
    if (!targetAnalysis) {
      moduleOp.emitError() << "expected a valid mqt.target_env: "
                           << targetAnalysis.error();
      signalPassFailure();
      return;
    }

    IRRewriter rewriter(&getContext());
    const auto& target = targetAnalysis.environment().target();
    if (targetAnalysis.environment().supportsIndexedQubits()) {
      if (failed(placeIndexedAllocations(func, target, rewriter))) {
        signalPassFailure();
      }
      return;
    }

    if (failed(placeOnSites(func, target, DenseMap<Value, size_t>()))) {
      signalPassFailure();
    }
  }
};

struct MappingPass : impl::MappingPassBase<MappingPass> {
private:
  using Window = SmallVector<QubitIndexPair>;
  using Score = std::pair<size_t, size_t>;

  enum class RoutingMode : uint8_t { Cold, Hot, Lookahead };

  /// Program wires keep their order across all trial layouts and SWAPs.
  struct Step {
    Operation* op = nullptr;
    // Singles name their own wire. A multi-wire barrier has no partner.
    static constexpr QubitIndex NO_PARTNER =
        std::numeric_limits<QubitIndex>::max();
    QubitIndex other = NO_PARTNER;
    QubitIndex operand = 0;
    bool terminal = false;
    PointerUnion<const Matrix2x2*, NativeCostTable::RecordedPair> cost =
        nullptr;
  };
  using Streams = SmallVector<std::vector<Step>>;

  struct BlockPlan;

  // A control-flow operation ends a straight-line section. Store only the
  // ranges of the program wires used in each section, including nested ones.
  struct Section {
    struct Range {
      QubitIndex wire;
      size_t begin;
      size_t end;
    };
    SmallVector<Range> ranges;
    Operation* control = nullptr;
    QubitIndex firstWire = 0;
    std::vector<BlockPlan> regions;
  };

  struct BlockPlan {
    std::vector<Section> sections;
    SmallVector<std::pair<Operation*, QubitIndex>> readout;

    bool canChangeLayout = false;

    [[nodiscard]] bool hasControlFlow() const { return sections.size() > 1; }
  };

  // Keep the search boundaries so the final traversal releases the same gates.
  struct Route {
    SmallVector<QubitIndexPair, 0> swaps;
    SmallVector<size_t, 0> ends;
    // Replay reconstructs the remaining SWAPs at branch and loop boundaries.
    size_t totalSwaps = 0;
    bool operator==(const Route&) const = default;
  };

  struct Trial {
    Layout<QubitIndex> layout;
    bool adjacent = false;
    std::optional<Score> score;
    Route route;
  };

  /// Invocation data is prepared before trials, then borrowed read-only.
  struct Environment {
    const CompilerTarget& target;
    uint64_t seed;
    QubitIndex numProgramQubits;
    std::unique_ptr<const NativeCostTable> nativeCosts;
    std::optional<size_t> nativeSwapCost;
    // A* scores each trial against the same distance estimates.
    SmallVector<float, 0> swapEstimates;
    // Borrow connectivity once for all trials. A single traversal can
    // also use the target directly without preparing these views.
    SmallVector<ArrayRef<size_t>, 0> neighbors;
    ArrayRef<size_t> hops;
    ArrayRef<size_t> lineRanks;
    SmallVector<QubitIndex, 0> lineSites;
    Streams streams;
    BlockPlan plan;
    std::deque<Matrix2x2> singles;

    [[nodiscard]] ArrayRef<size_t> explicitNeighbours(size_t site) const {
      return neighbors.empty() ? target.explicitNeighbours(site)
                               : neighbors[site];
    }

    [[nodiscard]] size_t distance(size_t i, size_t j) const {
      return hops.empty() ? target.distanceBetween(i, j)
                          : hops[i * neighbors.size() + j];
    }

    [[nodiscard]] bool areAdjacent(size_t i, size_t j) const {
      return hops.empty() ? target.areAdjacent(i, j) : distance(i, j) == 1;
    }

    void prepareConnectivity(size_t trials, size_t memoryLimit) {
      hops = target.distanceMatrix();
      if (hops.empty()) {
        return;
      }
      const auto sites = target.numSites();
      neighbors.reserve(sites);
      for (size_t i = 0; i < sites; ++i) {
        neighbors.push_back(target.explicitNeighbours(i));
      }
      if (sites * sites <= memoryLimit / sizeof(float)) {
        swapEstimates =
            llvm::map_to_vector<0>(hops, DistanceMatrix::swapEstimate);
      }

      // Bound the starting trials' combined index storage by one search
      // budget. Other targets continue to use full layout keys.
      if (target.maxDegree() != 2 ||
          sites * sites > memoryLimit / sizeof(uint32_t) / trials) {
        return;
      }
      // A connected target of maximum degree two with an endpoint is a
      // path. Distances from that endpoint give the sites in path order.
      for (auto [site, adjacent] : llvm::enumerate(neighbors)) {
        if (adjacent.size() == 1) {
          lineRanks = hops.slice(site * sites, sites);
          lineSites.resize(sites);
          for (auto [index, rank] : llvm::enumerate(lineRanks)) {
            lineSites[rank] = static_cast<QubitIndex>(index);
          }
          break;
        }
      }
    }

    // One SWAP can fuse differently on each side of the comparison.
    static constexpr size_t SWAP_MARGIN = 2;
    [[nodiscard]] size_t fusionMargin() const {
      return SWAP_MARGIN * nativeSwapCost.value_or(1);
    }

    [[nodiscard]] bool canScoreNative() const {
      const auto& basis = target.synthesisBasis();
      return basis && basis->entangler &&
             target.nativeOperationsKind() ==
                 CompilerTarget::NativeOperations::Kind::Explicit;
    }

    void prepareNativeCosts(Operation* root, bool repeated) {
      if (!canScoreNative()) {
        return;
      }
      nativeCosts =
          NativeCostTable::precompute(root, seed, repeated ? &target : nullptr);

      // Resolve cost data once before the cold trials borrow the streams.
      if (repeated) {
        for (auto [q, stream] : enumerate(streams)) {
          for (auto& step : stream) {
            if (step.other == q) {
              if (auto matrix = oneQubitRunMemberMatrix(
                      dyn_cast<UnitaryOpInterface>(step.op))) {
                step.cost = &singles.emplace_back(*matrix);
              }
            } else if (step.other != Step::NO_PARTNER) {
              step.cost = nativeCosts->recordedPair(step.op);
            }
          }
        }
      }

      // A synthesized SWAP costs the same on every edge. Each synthesis
      // entangler covers every edge in at least one order, and exchanging
      // operands leaves SWAP unchanged. Only a native SWAP can vary by edge.
      NativeCostAnalysis analysis(seed, nativeCosts.get());
      auto couplings = target.couplings();
      if (target.hasUniformOperationSupport() ||
          !target.supportsOperation("swap", 2, 0)) {
        couplings = couplings.take_front(1);
      }
      for (const auto& [a, b] : couplings) {
        const auto next = analysis.swapCost(target, std::array{a, b});
        if (!next || (nativeSwapCost && nativeSwapCost != next)) {
          nativeSwapCost = std::nullopt;
          break;
        }
        nativeSwapCost = next;
      }
    }
  };

  /// Borrow the target's cached distances without repeating cache
  /// initialization.
  class DistanceMatrix {
  public:
    explicit DistanceMatrix(const Environment& env)
        : distances_(env.hops.empty() ? env.target.distanceMatrix() : env.hops),
          size_(env.hops.empty() ? env.target.numSites()
                                 : env.neighbors.size()),
          estimates_(env.swapEstimates) {}

    explicit DistanceMatrix(const CompilerTarget& target)
        : distances_(target.distanceMatrix()), size_(target.numSites()) {}

    [[nodiscard]] size_t operator()(size_t source, size_t target) const {
      return distances_[source * size_ + target];
    }

    [[nodiscard]] static float swapEstimate(size_t hops) {
      return hops == 0 ? 0.F : static_cast<float>(hops - 1);
    }

    [[nodiscard]] float estimatedSwaps(size_t source, size_t target) const {
      const auto i = source * size_ + target;
      return estimates_.empty() ? swapEstimate(distances_[i]) : estimates_[i];
    }

  private:
    ArrayRef<uint32_t> distances_;
    size_t size_;
    ArrayRef<float> estimates_;
  };

  // Route the leading pair, a complete ready layer, or just the pairs in
  // a fixed window. A* always has the same search budget.
  enum class Focus : uint8_t { Pair, Layer, Window };

  /// Only final insertion needs the current SSA value at each physical site.
  struct RoutingState {
    RoutingState(Wires wires, Layout<QubitIndex> layout, const Environment& env,
                 bool score = true)
        : wires(std::move(wires)), layout(std::move(layout)) {
      if (score && env.nativeCosts) {
        costs.emplace(env.target, env.seed, env.nativeCosts.get(),
                      env.nativeSwapCost);
      }
    }

    // A missing native score ranks below any native route.
    static Score swapScore(size_t swaps) {
      return {std::numeric_limits<size_t>::max(), swaps};
    }

    Score score(size_t swaps) {
      return (costs ? costs->score() : std::nullopt).value_or(swapScore(swaps));
    }

    // Pending runs can still fuse. Keep ties for layout refinement.
    [[nodiscard]] bool exceedsLimit(size_t swaps) const {
      return limit &&
             (costs ? costs->committedScore() : swapScore(swaps)) > *limit;
    }

    Wires wires;
    Layout<QubitIndex> layout;
    std::optional<NativeCostTracker> costs;
    std::optional<Score> limit;
    Focus focus = Focus::Pair;
    bool extended = false;
    bool allowShortcuts = false;
    // Sibling regions and successive routing rounds reuse the same buffers.
    std::vector<RoutingState> children;
  };

  /// Describes a node in the A* search graph.
  struct Node {
    static constexpr QubitIndex SPARE = std::numeric_limits<QubitIndex>::max();

    /// Offset of the projected spectator positions after expansion.
    size_t offset = 0;
    /// One position difference per active qubit, shared by the frontier.
    MutableArrayRef<QubitIndex> deltas;
    QubitIndexPair swap; // From the leading site to its destination.
    /// Sites of the two leading qubits, in window order.
    std::array<QubitIndex, 2> front;
    Node* parent = nullptr;
    int64_t cost = 0;
    size_t layoutHash = 0;
    bool superseded = false;
    QubitIndex displaced = SPARE; // Program index, including idle sites.
    // Initial separation minus the combined lengths of the two tree
    // paths. Zero means the paths may overlap.
    QubitIndex gap = 0;

    /// Find the qubit left by the last departure from a site outside the front.
    [[nodiscard]] QubitIndex occupant(QubitIndex site,
                                      const Layout<QubitIndex>& initial) const {
      for (const auto* n = this; n->parent != nullptr; n = n->parent) {
        if (n->swap.first == site) {
          return n->displaced;
        }
      }
      return initial.getProgramIndex(site);
    }

    /// Undo one move when comparing paths with matching fronts.
    [[nodiscard]] const Node* undo(int& differences) const {
      // The XOR of the SWAP endpoints cancels intermediate sites. Only
      // active qubits with different final positions have a nonzero delta.
      if (displaced < deltas.size()) {
        auto& delta = deltas[displaced];
        differences += static_cast<int>(delta == 0);
        delta ^= swap.first;
        delta ^= swap.second;
        differences -= static_cast<int>(delta == 0);
      }
      return parent != nullptr ? parent : this;
    }

    /// Return the sequence of SWAPs from the root to this node.
    [[nodiscard]] SmallVector<QubitIndexPair> swaps() const {
      SmallVector<QubitIndexPair> seq;
      for (const Node* n = this; n->parent != nullptr; n = n->parent) {
        seq.push_back(std::minmax(n->swap.first, n->swap.second));
      }
      std::ranges::reverse(seq);
      return seq;
    }
  };

  // Fix the rounding order. Even the last bit can break a priority tie.
  [[nodiscard]] static float searchPriority(int64_t cost, float alpha,
                                            size_t standalone,
                                            float remaining) {
    return std::fma(static_cast<float>(standalone), remaining,
                    alpha * static_cast<float>(cost));
  }

  /// A deduplicated priority queue for A* search nodes.
  class SearchFrontier {
  public:
    // Charge for both layout vectors even when nodes share their storage.
    // The node budget affects which routes the search can reach.
    static constexpr unsigned WINDOW_SLOTS =
        2 * llvm::CalculateSmallVectorDefaultInlinedElements<QubitIndex>::value;
    static constexpr size_t NODE_BYTES =
        sizeof(Node) - sizeof(Node::offset) - sizeof(Node::deltas) +
        sizeof(SmallVector<QubitIndex, WINDOW_SLOTS>) +
        sizeof(SmallVector<QubitIndex, 0>);

    SearchFrontier(size_t sites, size_t bytes)
        : budget(std::max<size_t>(
              1, bytes / (NODE_BYTES + 2 * sites * sizeof(QubitIndex)))) {}

    [[nodiscard]] bool full() const { return used == budget; }
    [[nodiscard]] bool fitsFirstMoves(size_t count) const {
      return count < budget;
    }

    [[nodiscard]] size_t capacity() const { return budget; }

    // A direct move can bypass start(). Charge each retained node once.
    [[nodiscard]] size_t takeWork() {
      // Only branching targets use shortcuts. On paths, start() needs
      // the previous node count to invalidate the visited entries.
      assert(lineRanks.empty());
      return std::exchange(used, 0);
    }

    /// Prepare the root layout and the weighted lookahead window.
    Node* start(const Layout<QubitIndex>& layout,
                ArrayRef<QubitIndexPair> window, QubitIndex active,
                float lambda, size_t distance, const Environment& env) {
      // Reaching adjacency takes at least distance - 1 SWAPs plus the root.
      if (distance > budget) {
        return nullptr;
      }
      epoch += static_cast<uint32_t>(used);
      queue.clear();
      lineRanks = budget < std::numeric_limits<uint32_t>::max()
                      ? env.lineRanks
                      : ArrayRef<size_t>{};
      lineSites = env.lineSites;
      best.clear();
      deltas.resize(active);
      used = 0;
      auto* root = candidate();
      ++used;
      root->gap = static_cast<QubitIndex>(distance);
      root->offset = 0;
      auto sites = layout.getProgramToHardware();
      // Small layouts can use program indices directly.
      if (sites.size() <= WINDOW_SLOTS) {
        positions.assign(sites.begin(), sites.end());
        if (windowIndex.empty()) {
          windowIndex.resize_for_overwrite(sites.size());
          std::iota(windowIndex.begin(), windowIndex.end(), QubitIndex{0});
        }
      } else {
        positions.clear();
        windowIndex.assign(sites.size(), Node::SPARE);
      }
      const auto include = [&](QubitIndex program) {
        auto& label = windowIndex[program];
        if (label == Node::SPARE) {
          label = static_cast<QubitIndex>(positions.size());
          positions.push_back(sites[program]);
        }
        return label;
      };
      projected.resize_for_overwrite(window.size());
      float decay = 1;
      for (auto [pair, interaction] : llvm::zip_equal(window, projected)) {
        interaction.wires = {include(pair.first), include(pair.second)};
        interaction.decay = decay;
        decay *= lambda;
      }
      width = positions.size();
      if (!lineRanks.empty()) {
        const auto& front = projected.front().wires;
        root->front = {positions[front[0]], positions[front[1]]};
        low = std::min(lineRanks[root->front[0]], lineRanks[root->front[1]]);
        high = low + distance;
        // Each search gets a fresh range of node indices. An older
        // entry is below epoch, so no per-search table clearing is needed.
        const auto count = lineRanks.size() * lineRanks.size();
        if (count != lineBest.size() ||
            budget >= std::numeric_limits<uint32_t>::max() - epoch) {
          lineBest.assign(count, 0);
          epoch = 0;
        }
        lineBest[lineKey(root)] = ++epoch;
        return root;
      }
      while (weights.size() < active) {
        weights.push_back(llvm::hash_value(weights.size()));
      }
      for (auto [i, pred] : llvm::enumerate(predecessor)) {
        const auto site = positions[projected.front().wires[i]];
        root->front[i] = site;
        frontWeights[i] = weights[layout.getProgramIndex(site)];
        pred.assign(layout.size(), Node::SPARE);
        pred[site] = site;
      }
      best.insert(LayoutKey(root));
      return root;
    }

    /// Store spectator positions only for nodes that generate children.
    void expand(Node* node) {
      if (node->parent == nullptr) {
        return;
      }
      const auto label = windowIndex[node->displaced];
      if (label == Node::SPARE) {
        node->offset = node->parent->offset;
        return;
      }
      node->offset = positions.size();
      positions.resize_for_overwrite(node->offset + width);
      auto* row = positions.data() + node->offset;
      std::copy_n(positions.data() + node->parent->offset, width, row);
      row[label] = node->swap.first;
    }

    /// Retain a candidate only if it improves the cost of its layout.
    void push(const Layout<QubitIndex>& layout, Node* parent, size_t moving,
              QubitIndex to, int64_t cost, size_t standalone, float alpha,
              const DistanceMatrix& distances) {
      auto* node = candidate();
      const auto from = parent->front[moving];
      node->parent = parent;
      node->cost = cost;
      node->swap = {from, to};
      node->front = parent->front;
      node->front[moving] = to;

      if (!lineRanks.empty()) {
        // Only a front qubit can pass a spectator, so removing both
        // front qubits leaves the initial spectator order unchanged.
        auto& slot = lineBest[lineKey(node)];
        if (slot >= epoch) {
          auto& prev = nodes[slot - epoch];
          if (prev.cost <= cost) {
            return;
          }
          prev.superseded = true;
        }
        slot = epoch + static_cast<uint32_t>(used);
        const auto rank = lineRanks[to];
        const auto spectator =
            rank - static_cast<size_t>(lineRanks[parent->front[0]] < rank) -
            static_cast<size_t>(lineRanks[parent->front[1]] < rank);
        // Reinsert the two initial front sites. Removing the lower
        // one shifted the higher one's insertion rank down by one.
        const auto source = spectator + static_cast<size_t>(spectator >= low) +
                            static_cast<size_t>(spectator >= high - 1);
        node->displaced = layout.getProgramIndex(lineSites[source]);
      } else {
        // Each leading qubit follows its own tree of first arrivals. Paths
        // whose combined length is below the initial separation cannot
        // intersect. Their endpoints then determine every spectator position.
        auto& pred = predecessor[moving];
        auto& displaced = node->displaced;
        if (parent->gap > 1 && (pred[to] == Node::SPARE || pred[to] == from)) {
          pred[to] = from;
          node->gap = parent->gap - 1;
          displaced = layout.getProgramIndex(to);
        } else if (parent->gap != 0 && pred[from] == to) {
          // Retracing an edge restores the original occupant of its child.
          node->gap = parent->gap + 1;
          displaced = layout.getProgramIndex(from);
        } else {
          node->gap = 0;
          displaced = parent->occupant(to, layout);
        }

        // Hash the sum of each program weight times its physical site.
        // A transposition changes exactly two terms. Unsigned arithmetic
        // wraps, and a hash match still requires exact layout equality.
        const auto weight =
            displaced < deltas.size() ? weights[displaced] : size_t{0};
        node->layoutHash =
            parent->layoutHash +
            (frontWeights[moving] - weight) * (static_cast<size_t>(to) - from);
        auto [it, inserted] = best.insert(LayoutKey(node));
        if (!inserted) {
          if (node->cost >= it->node->cost) {
            return;
          }
          it->node->superseded = true;
          // The layout is identical, so replacing its representative keeps
          // both the hash and the equality relation unchanged.
          it->node = node;
        }
      }
      const auto displaced = node->displaced;
      ++used;

      // Score each child in the parent's row. The front sites always
      // come from the child, so only the displaced spectator needs restoring.
      auto* row = positions.data() + parent->offset;
      const auto& front = projected.front().wires;
      row[front[0]] = node->front[0];
      row[front[1]] = node->front[1];
      const auto label = windowIndex[displaced];
      if (label != Node::SPARE) {
        row[label] = from;
      }
      float remaining = 0;
      for (const auto& [wires, decay] : projected) {
        remaining +=
            decay * distances.estimatedSwaps(row[wires[0]], row[wires[1]]);
      }
      if (label != Node::SPARE) {
        row[label] = to;
      }
      const auto priority = searchPriority(cost, alpha, standalone, remaining);
      queue.push({.node = node, .priority = priority});
    }

    /// Pop a node from the frontier.
    [[nodiscard]] Node* pop() {
      while (!queue.empty()) {
        Node* node = queue.top().node;
        queue.pop();

        // Descendants can still refer to the replaced path.
        assert(node->superseded ==
               (lineRanks.empty()
                    ? best.find(LayoutKey(node))->node != node
                    : &nodes[lineBest[lineKey(node)] - epoch] != node));
        if (!node->superseded) {
          return node;
        }
      }

      return nullptr;
    }

  private:
    /// Reuse the same slot until the search retains a candidate.
    Node* candidate() {
      if (used == nodes.size()) {
        nodes.resize(used + 1);
      }
      auto& node = nodes[used];
      node.superseded = false;
      node.deltas = deltas;
      return &node;
    }

    // Pages keep parent pointers stable as the frontier grows.
    llvm::PagedVector<Node> nodes;
    size_t used = 0;
    size_t budget;

    struct Entry {
      Node* node;
      float priority;
      bool operator<(const Entry& other) const {
        return priority > other.priority;
      }
    };

    // Heap comparisons only need the priority, not the layout.
    llvm::PriorityQueue<Entry> queue;

    // Keep the hash beside the pointer so that probing an occupied bucket
    // need not fetch a search node and its layout.
    struct LayoutKey {
      explicit LayoutKey(Node* candidate)
          : hash(candidate->layoutHash), node(candidate) {}
      size_t hash;
      Node* node;
    };

    struct LayoutKeyInfo {
      static unsigned getHashValue(const LayoutKey& key) {
        return static_cast<unsigned>(key.hash);
      }

      static bool isEqual(const LayoutKey& lhs, const LayoutKey& rhs) {
        if (lhs.hash != rhs.hash) {
          return false;
        }
        const auto* a = lhs.node;
        const auto* b = rhs.node;
        if (a->front != b->front) {
          return false;
        }
        if (a->gap != 0 && b->gap != 0) {
          return true;
        }
        int differences = 0;
        while (a != b) {
          a = a->undo(differences);
          b = b->undo(differences);
        }
        if (differences == 0) {
          return true;
        }
        llvm::fill(a->deltas, 0);
        return false;
      }
    };

    DenseSet<LayoutKey, LayoutKeyInfo> best;
    ArrayRef<size_t> lineRanks;
    ArrayRef<QubitIndex> lineSites;
    SmallVector<uint32_t, 0> lineBest;
    size_t low = 0;
    size_t high = 0;
    uint32_t epoch = 0;

    [[nodiscard]] size_t lineKey(const Node* n) const {
      return n->front[0] * lineRanks.size() + n->front[1];
    }

    struct Interaction {
      std::array<QubitIndex, 2> wires;
      float decay;
    };
    SmallVector<Interaction> projected;
    SmallVector<size_t> weights;
    std::array<SmallVector<QubitIndex>, 2> predecessor;
    SmallVector<QubitIndex> deltas;
    SmallVector<QubitIndex> windowIndex;
    SmallVector<QubitIndex> positions;
    size_t width = 0;
    std::array<size_t, 2> frontWeights{};
  };

  /// Consecutive layers of the same pair contribute one interaction.
  struct Lookahead {
    Window window;
    SmallVector<QubitIndex> partner;

    bool add(QubitIndex a, QubitIndex b, size_t limit) {
      // Each wire can enter a layer only once. The pair repeats exactly
      // when neither wire met another partner or crossed a barrier.
      if (partner[a] == b && partner[b] == a) {
        return false;
      }
      partner[a] = b;
      partner[b] = a;
      window.push_back(std::minmax(a, b));
      return window.size() - 1 == limit;
    }
  };

  /// Traverse recorded wires for routing and lookahead.
  ///
  /// Arrival order matters only to lookahead. Real routing can advance
  /// independent gates in any order before the next SWAP search.
  struct Traversal {
    SmallVector<const Step*> positions;
    // pending[q] names the partner that q is waiting for.
    SmallVector<QubitIndex> pending;
    // Rotate these worklists in constant time, even for short layers.
    std::vector<QubitIndex> active;
    std::vector<QubitIndex> next;
    // Routing waits for a SWAP. Lookahead waits for a complete layer.
    std::vector<QubitIndex> deferred;
    DenseMap<Operation*, SmallVector<QubitIndex>> barriers;
    Lookahead lookahead;
    llvm::BitVector blocked;

    /// Resume at the blocked pairs in physical site order.
    template <WireDirection Direction>
    void preview(const Traversal& live, RoutingState& state,
                 const Environment& env, size_t limit) {
      const auto site = [&](QubitIndex q) {
        return state.layout.getHardwareIndex(q);
      };
      lookahead.window.clear();
      // Each blocked pair meets at its later site. When this layer fills
      // the window, only the first limit + 1 pairs can affect the search.
      if (live.deferred.size() > limit) {
        blocked.resize(state.layout.size());
        blocked.reset();
        for (auto q : live.deferred) {
          blocked.set(site(q));
        }
        for (auto index : blocked.set_bits()) {
          const auto q = state.layout.getProgramIndex(index);
          lookahead.window.emplace_back(
              std::minmax(q, live.positions[q]->other));
          if (lookahead.window.size() > limit) {
            break;
          }
        }
        return;
      }
      positions = live.positions;
      pending = live.pending;
      active = live.deferred;
      const auto bySite = [&](QubitIndex a, QubitIndex b) {
        return site(a) < site(b);
      };
      llvm::sort(active, bySite);
      barriers.clear();
      for (const auto& [op, wires] : live.barriers) {
        auto& copy = barriers.try_emplace(op, wires).first->second;
        llvm::sort(copy, bySite);
      }
      deferred.clear();
      lookahead.partner.assign(pending.size(), Step::NO_PARTNER);
      walk<Direction, RoutingMode::Lookahead>(state, env, limit);
    }

    template <WireDirection Direction, RoutingMode Mode>
    void walk(RoutingState& state, const Environment& env, size_t limit) {
      constexpr auto stride = Direction == WireDirection::Forward ? 1 : -1;
      const auto& layout = state.layout;

      size_t count = 0;
      const auto release = [&](QubitIndex q) {
        if constexpr (Mode == RoutingMode::Hot) {
          // A replay can target a clone. Follow the live value in that copy.
          auto& wire = state.wires[layout.getHardwareIndex(q)];
          wire = cast<WireOpInterface>(*wire.user_begin())
                     .getOutputQubit(positions[q]->operand);
        }
        positions[q] += stride;
        if (positions[q]->op) {
          if constexpr (Mode == RoutingMode::Lookahead) {
            assert(count < active.size());
            active[count++] = q;
          } else {
            next.push_back(q);
          }
        }
      };
      while (!active.empty()) {
        count = 0;
        next.clear();
        for (const auto q : active) {
          const auto& [op, other, operand, terminal, cost] = *positions[q];
          const size_t site = layout.getHardwareIndex(q);
          if (other == q) {
            if constexpr (Mode != RoutingMode::Lookahead) {
              if (Direction == WireDirection::Forward && terminal) {
                continue;
              }
              if (state.costs) {
                if (const auto* single =
                        dyn_cast_if_present<const Matrix2x2*>(cost)) {
                  state.costs->appendSingle(*single, site);
                } else {
                  state.costs->append(op, {site});
                }
              }
            }
            release(q);
          } else if (other == Step::NO_PARTNER) {
            auto& wires = barriers[op];
            wires.push_back(q);
            if (wires.size() == op->getNumOperands()) {
              if constexpr (Mode == RoutingMode::Lookahead) {
                for (const auto v : wires) {
                  lookahead.partner[v] = Step::NO_PARTNER;
                }
                llvm::append_range(deferred, wires);
              } else {
                if (state.costs) {
                  state.costs->append(
                      op, llvm::map_to_vector(wires, [&](auto wire) -> size_t {
                        return layout.getHardwareIndex(wire);
                      }));
                }
                for (const auto wire : wires) {
                  release(wire);
                }
              }
              barriers.erase(op);
            }
          } else if (pending[other] != q) {
            pending[q] = other;
          } else {
            if constexpr (Mode == RoutingMode::Lookahead) {
              if (lookahead.add(q, other, limit)) {
                return;
              }
              deferred.push_back(other);
              deferred.push_back(q);
            } else {
              const size_t partner = layout.getHardwareIndex(other);
              if (!env.areAdjacent(site, partner)) {
                // A fresh lookahead encounters the later site second.
                const auto a = site < partner ? q : other;
                const auto b = site < partner ? other : q;
                pending[a] = b;
                pending[b] = Step::NO_PARTNER;
                deferred.push_back(b);
                continue;
              }
              if (state.costs) {
                const auto a = operand == 0 ? site : partner;
                const auto b = operand == 0 ? partner : site;
                if (Mode == RoutingMode::Cold && cost) {
                  state.costs->appendRecordedPair(
                      cast<NativeCostTable::RecordedPair>(cost), a, b);
                } else {
                  state.costs->append(op, std::array{a, b});
                }
              }
              release(other);
              release(q);
            }
            pending[other] = Step::NO_PARTNER;
          }
        }
        if constexpr (Mode == RoutingMode::Lookahead) {
          // A single can only advance its own wire. Release all deferred
          // wires in arrival order once the single-qubit runs drain.
          if (count == 0) {
            active.swap(deferred);
            deferred.clear();
            if (active.size() == 2) {
              // Round-robin traversal visits the shorter run first. Ties
              // keep the incoming order, including after a barrier.
              const auto drain = [&](QubitIndex q) {
                auto& position = positions[q];
                const auto* start = position;
                do {
                  position += stride;
                } while (position->other == q);
                return (position - start) * stride;
              };
              auto a = active[0];
              auto b = active[1];
              const auto first = drain(a);
              if (first > drain(b)) {
                std::swap(a, b);
              }
              for (const auto q : {a, b}) {
                if (positions[q]->op) {
                  active[count++] = q;
                }
              }
            } else {
              for (const auto q : active) {
                release(q);
              }
            }
          }
          active.resize(count);
        } else {
          active.swap(next);
        }
      }
    }
  };

  struct Partner {
    QubitIndex wire;
    bool ready;
  };

  /// Workspace shared by all searches and regions in one routing trial.
  struct Arena {
    Traversal live;
    Traversal ahead;
    SmallVector<SmallVector<Partner, 4>, 0> partners;
    // A single cursor replays searches in traversal order. Branch convergence
    // and loop restoration use the resulting layouts and add to the count.
    Route& route;
    // Cold scoring can consume a preplanned route. Never replay batches
    // appended by the search in this arena.
    const size_t replayBatches;
    size_t batch = 0;
    size_t swaps = 0;

    SearchFrontier frontier;

    Arena(size_t nsites, size_t searchMemoryLimit, Route& route)
        : route(route), replayBatches(route.ends.size()),
          frontier(nsites, searchMemoryLimit) {}
  };

  /// Describes the graph F of arXiv:1602.05150v3.
  struct TokenSwapGraph {
    explicit TokenSwapGraph(const CompilerTarget& target)
        : target_(target), distances_(target) {}

    /// Rebuild F with moves that bring a token closer to its destination.
    void construct(const Layout<QubitIndex>& from,
                   const Layout<QubitIndex>& to) {
      for (size_t u = 0; u < target_.numSites(); ++u) {
        update(u, from, to);
      }
    }

    /// Only the token at u determines its outgoing edges.
    void update(size_t u, const Layout<QubitIndex>& from,
                const Layout<QubitIndex>& to) {
      auto& edges = f_[u];
      edges.clear();
      const auto dest = to.getHardwareIndex(from.getProgramIndex(u));
      if (u == dest) {
        return;
      }
      const auto distance = distances_(u, dest);
      for (const auto v : target_.explicitNeighbours(u)) {
        if (distances_(v, dest) < distance) {
          edges.push_back(v);
        }
      }
    }

    /// The first exchange invalidates the closing edge of a happy cycle.
    [[nodiscard]] SmallVector<QubitIndexPair> findHappySWAPChain() const {
      SmallVector<QubitIndexPair> chain;
      const auto cycle = findCycle(f_);
      for (size_t i = cycle.size(); i > 1; --i) {
        chain.emplace_back(cycle[i - 1], cycle[i - 2]);
      }
      return chain;
    }

    /// Move one token closer by displacing a token already at its destination.
    [[nodiscard]] std::optional<QubitIndexPair> findUnhappySWAP() const {
      for (const auto& [u, edges] : f_) {
        for (const auto v : edges) {
          if (f_.at(v).empty()) {
            return {{u, v}};
          }
        }
      }

      return std::nullopt;
    }

  private:
    Graph f_;
    const CompilerTarget& target_;
    DistanceMatrix distances_;
  };

public:
  /// Construct default mapping pass.
  MappingPass() = default;

  explicit MappingPass(const MappingPassOptions& options,
                       std::optional<RouteEstimate>* estimate = nullptr)
      : MappingPassBase(options), estimate_(estimate) {}

protected:
  void runOnOperation() override {
    if (estimate_ != nullptr) {
      estimate_->reset();
    }
    auto moduleOp = getOperation();
    if (!std::isfinite(alpha.getValue()) || alpha <= 0 || ntrials == 0) {
      moduleOp.emitError("mapping requires finite alpha > 0, niterations >= 0, "
                         "and ntrials > 0");
      signalPassFailure();
      return;
    }

    if (failed(verifyLinearity(moduleOp)) ||
        failed(mqt::verifyEntryBlockQuantumAllocations(moduleOp))) {
      signalPassFailure();
      return;
    }

    const auto& targetAnalysis = getAnalysis<TargetEnvironmentAnalysis>();
    if (!targetAnalysis) {
      moduleOp.emitError() << "expected a valid mqt.target_env: "
                           << targetAnalysis.error();
      signalPassFailure();
      return;
    }

    const auto& target = targetAnalysis.environment().target();
    if (target.connectivityKind() !=
        CompilerTarget::Connectivity::Kind::Explicit) {
      moduleOp.emitError() << "expected an explicit target topology";
      signalPassFailure();
      return;
    }

    auto func = mqt::getEntryPoint(moduleOp);
    if (!func) {
      moduleOp.emitError() << "does not contain an entry point function";
      signalPassFailure();
      return;
    }

    if (!needsPlacement(func)) {
      return;
    }

    if (failed(validateRoutingOperations(func))) {
      signalPassFailure();
      return;
    }

    auto computation = discoverComputation(func);
    if (failed(computation) ||
        failed(checkCapacity(func, target, *computation))) {
      signalPassFailure();
      return;
    }

    Environment env{
        .target = target,
        .seed = compilationSeed(moduleOp, seed),
        .numProgramQubits = static_cast<QubitIndex>(computation->wires.size()),
    };
    auto starts = prepareRouting(func, computation->wires, env);
    if (failed(starts)) {
      return signalPassFailure();
    }
    SmallVector<Trial, 0> runners;
    auto winner = generateLayout(std::move(*starts), func, env, runners);
    if (estimate_ != nullptr && winner.score &&
        winner.score->first != std::numeric_limits<size_t>::max()) {
      auto& result = estimate_->emplace(RouteEstimate{
          .twoQubitGates = winner.score->first,
          .twoQubitDepth = winner.score->second,
          .swaps = winner.route.totalSwaps,
          .fusionMargin = env.fusionMargin(),
      });
      // Replay distinct routes before changing the operations
      // referenced by the shared wire streams.
      SmallVector<const Trial*> seen{&winner};
      for (auto& trial : runners) {
        if (llvm::any_of(seen, [&](const Trial* other) {
              return trial.layout == other->layout &&
                     trial.route == other->route;
            })) {
          continue;
        }
        seen.push_back(&trial);
        auto& copy = result.alternatives.emplace_back(moduleOp.clone());
        auto program = discoverComputation(mqt::getEntryPoint(*copy));
        if (failed(program) ||
            failed(applyRoute(*copy, trial, *program, env))) {
          return signalPassFailure();
        }
      }
    }
    if (failed(applyRoute(moduleOp, winner, *computation, env))) {
      signalPassFailure();
    }
  }

private:
  std::optional<RouteEstimate>* estimate_ = nullptr;

  LogicalResult applyRoute(ModuleOp circuit, Trial& trial, Computation& program,
                           const Environment& env) {
    const auto& target = env.target;
    auto& [layout, adjacent, expectedScore, chosen] = trial;
    auto entry = mqt::getEntryPoint(circuit);
    IRRewriter rewriter(&getContext());
    auto wires = applyPlacement(entry.getFunctionBody(), target, layout,
                                program, rewriter);
    if (failed(wires)) {
      return failure();
    }

    Block& block = entry.getFunctionBody().front();
    bool score = true;
#ifdef NDEBUG
    // Only a new search or the consistency assertion needs native costs.
    score = chosen.swaps.empty() && !adjacent;
#endif
    RoutingState state(std::move(*wires), layout, env, score);
    // Even a SWAP-free route threads physical wires through regions.
    if (!adjacent || env.plan.hasControlFlow()) {
      Arena arena(target.numSites(), searchMemoryLimit, chosen);
      route<WireDirection::Forward, RoutingMode::Hot>(env.plan, state, arena,
                                                      env, &rewriter);
      assert(arena.batch == arena.route.ends.size() &&
             "incomplete route replay");
      assert((!expectedScore || state.score(arena.swaps) == *expectedScore) &&
             "cold scoring and hot routing must agree");
      if (circuit == getOperation()) {
        numSwaps += arena.swaps;
      }
    }
    reorderTopologically(block, rewriter);

    if (auto attr = circuit->getAttr(mqt::kLayoutAttr)) {
      auto parsed =
          mqt::QubitLayout::fromAttr(attr, [&] { return circuit.emitError(); });
      if (failed(parsed)) {
        return failure();
      }
      const auto permutation = sitePermutation(layout, state.layout);
      if (std::cmp_not_equal(parsed->initial.size(), permutation.size())) {
        circuit.emitError("routing layout width does not match the target");
        return failure();
      }
      parsed->composeRouting(ArrayRef(permutation));
      circuit->setAttr(mqt::kLayoutAttr, parsed->toAttr(&getContext()));
    }
    return success();
  }

  /// Build a branch or while loop with space for the extra wires.
  static Operation* createExtendedControlFlow(Operation* op, ValueRange addons,
                                              IRRewriter& rewriter) {
    const auto loc = op->getLoc();
    if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      SmallVector<Value> inputs(loop.getInits());
      llvm::append_range(inputs, addons);
      // A while loop can return different classical types than it takes.
      SmallVector<Type> types(loop.getResultTypes());
      llvm::append_range(types, addons.getTypes());
      return scf::WhileOp::create(rewriter, loc, types, inputs);
    }

    SmallVector<Value> inputs(cast<WireOpInterface>(op).getInputQubits());
    llvm::append_range(inputs, addons);
    auto types = ValueRange(inputs).getTypes();
    if (auto branch = dyn_cast<IfOp>(op)) {
      return IfOp::create(rewriter, loc,
                          branch.getClassicalResults().getTypes(), types,
                          branch.getCondition(), inputs);
    }
    auto branch = cast<IndexSwitchOp>(op);
    return IndexSwitchOp::create(
        rewriter, loc, branch.getClassicalResults().getTypes(), types,
        branch.getArg(), branch.getCases(), inputs, branch.getNumCases());
  }

  /// Carry idle wires through all paths of a branch or loop.
  static Operation* extend(Operation* op, ValueRange addons,
                           IRRewriter& rewriter) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(op);

    Operation* replacement = nullptr;
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      auto loop =
          forOp.replaceWithAdditionalIterOperands(rewriter, addons, true);
      assert(succeeded(loop));
      replacement = loop->getOperation();
    } else {
      replacement = createExtendedControlFlow(op, addons, rewriter);
      replacement->setDiscardableAttrs(op->getDiscardableAttrDictionary());
      const SmallVector locations(addons.size(), op->getLoc());
      for (auto [region, dest] :
           llvm::zip_equal(op->getRegions(), replacement->getRegions())) {
        auto& block = region.front();
        block.addArguments(addons.getTypes(), locations);
        auto* terminator = block.getTerminator();
        rewriter.modifyOpInPlace(terminator, [&] {
          terminator->insertOperands(
              terminator->getNumOperands(),
              block.getArguments().take_back(addons.size()));
        });
        rewriter.inlineRegionBefore(region, dest, dest.end());
      }
      rewriter.replaceOp(
          op, replacement->getResults().take_front(op->getNumResults()));
    }
    for (auto [before, after] : llvm::zip_equal(
             addons, replacement->getResults().take_back(addons.size()))) {
      rewriter.replaceAllUsesExcept(before, after, replacement);
    }
    return replacement;
  }

  /// Record the circuit in block order and count interactions for placement.
  ///
  /// Linearity verification establishes positional correspondence. Each region
  /// inherits program labels from the parent, regardless of site order.
  struct Recorder {
    Streams& streams;
    const size_t maximumWeight;
    bool canSkipRanking;
    bool requiresIdentity = false;
    DenseSet<Operation*> routingMeasurements;
    DenseMap<QubitIndexPair, size_t> weights;

    LogicalResult record(Block& block, BlockPlan& plan,
                         DenseMap<Value, QubitIndex> labels,
                         size_t repetitions) {
      auto& sections = plan.sections;
      sections.emplace_back();
      // Null steps separate consecutive ranges in either traversal direction.
      const auto append = [&](QubitIndex q, Step step) {
        auto& stream = streams[q];
        if (!stream.back().op) {
          sections.back().ranges.push_back(
              {.wire = q, .begin = stream.size(), .end = 0});
        }
        stream.push_back(step);
      };
      const auto finish = [&] {
        for (auto& range : sections.back().ranges) {
          auto& stream = streams[range.wire];
          range.end = stream.size();
          stream.emplace_back();
        }
      };
      SmallVector<QubitIndex> wires;
      for (Operation& op : block) {
        wires.clear();
        if (!isa<WireOpInterface, scf::ForOp, scf::WhileOp>(op)) {
          continue;
        }
        for (auto [input, output] :
             zip_equal(getQubitValues(op.getOperands()),
                       getQubitValues(op.getResults()))) {
          const auto it = labels.find(input);
          if (it == labels.end()) {
            return op.emitError(
                "mapping requires qubit wires rooted in entry allocations");
          }
          const auto q = it->second;
          labels.erase(it);
          labels[output] = q;
          wires.push_back(q);
        }
        if (wires.empty()) {
          continue;
        }
        if (isa<IfOp, IndexSwitchOp, scf::ForOp, scf::WhileOp>(op)) {
          finish();
          size_t weight = repetitions;
          auto loop = dyn_cast<scf::ForOp>(op);
          // A for loop restores the layout even if its body inserts SWAPs.
          plan.canChangeLayout |= !loop;
          const auto count = loop ? loop.getStaticTripCount() : std::nullopt;
          if (count && !count->isZero()) {
            const size_t iterations = count->getLimitedValue(maximumWeight);
            weight = repetitions > maximumWeight / iterations
                         ? maximumWeight
                         : repetitions * iterations;
          }
          auto& section = sections.back();
          section.control = &op;
          section.firstWire = wires.front();
          for (auto& region : op.getRegions()) {
            DenseMap<Value, QubitIndex> arguments;
            for (auto [arg, q] : zip_equal(
                     getQubitValues(region.front().getArguments()), wires)) {
              arguments[arg] = q;
            }
            if (failed(record(region.front(), section.regions.emplace_back(),
                              std::move(arguments), weight))) {
              return failure();
            }
          }
          sections.emplace_back();
        } else if (wires.size() == 1) {
          const auto q = wires.front();
          const bool terminal =
              isa<MeasureOp>(op) && !routingMeasurements.contains(&op);
          append(q, {.op = &op, .other = q, .terminal = terminal});
          if (terminal) {
            plan.readout.emplace_back(&op, q);
          }
        } else if (isa<BarrierOp>(op)) {
          for (auto [i, q] : enumerate(wires)) {
            append(q, {.op = &op, .operand = static_cast<QubitIndex>(i)});
          }
        } else {
          const auto a = wires[0];
          const auto b = wires[1];
          append(a, {&op, b});
          append(b, {&op, a, 1});
          auto gate = cast<UnitaryOpInterface>(op);
          plan.canChangeLayout = true;
          auto& weight = weights[std::minmax(a, b)];
          canSkipRanking =
              canSkipRanking &&
              (gate.isControlled() ||
               isa<ECROp, RXXOp, RYYOp, RZZOp, RZXOp>(op)) &&
              (weight == 0 || preservesRunCost(gate, requiresIdentity));
          weight += std::min(repetitions, maximumWeight - weight);
        }
      }
      finish();
      return success();
    }
  };

  using InteractionGraph = SmallVector<SmallVector<Interaction>>;

  struct InitialLayouts {
    std::optional<Trial> primary;
    std::optional<Trial> alternative;
    bool rankAdjacent = false;
    InteractionGraph graph;
  };

  // The neighbors of a vertex must all have the opposite color.
  // Join their color classes and reject any edge within one class.
  static bool isBipartite(size_t size, auto neighbors) {
    llvm::IntEqClasses colors(static_cast<unsigned>(size));
    for (const auto u : llvm::seq(size)) {
      auto adjacent = neighbors(u);
      for (const auto v : adjacent) {
        colors.join(adjacent.front(), v);
        if (colors.findLeader(u) == colors.findLeader(v)) {
          return false;
        }
      }
    }
    return true;
  }

  // A parity can use any tree rooted at the target. Reversing all
  // CNOTs gives the same freedom for a fan-out.
  struct ParityFan {
    SmallVector<std::pair<Operation*, Operation*>> gates;
    SmallVector<TreeVertex> tree;
    unsigned operand = 0;

    bool match(const Environment& env, const InteractionGraph& graph) {
      const auto limit = env.target.maxDegree();
      for (const auto [wire, edges] : llvm::enumerate(graph)) {
        if (edges.size() <= limit) {
          continue;
        }
        for (const auto& step : env.streams[wire]) {
          if (!isCX(dyn_cast_if_present<CtrlOp>(step.op)) ||
              graph[step.other].size() != 1 ||
              graph[step.other].front().weight != 2) {
            continue;
          }
          const auto i = step.operand;
          const auto j = i ^ 1U;
          const auto out = step.op->getResult(j);
          auto* undo = *out.user_begin();
          if (!isCX(dyn_cast<CtrlOp>(undo)) || undo->getOperand(j) != out) {
            continue;
          }
          if (!gates.empty() &&
              (operand != i ||
               gates.back().first->getResult(i) != step.op->getOperand(i) ||
               gates.back().second->getOperand(i) != undo->getResult(i))) {
            break;
          }
          operand = i;
          gates.emplace_back(step.op, undo);
          tree.push_back({step.other});
          // Leave one fixed interaction to anchor the root.
          if (gates.size() + 1 == edges.size()) {
            break;
          }
        }
        tree.push_back({wire});
        return edges.size() - gates.size() < limit;
      }
      return false;
    }

    void rewrite() const {
      // Attach descendants before moving their parent.
      const auto i = operand;
      const auto j = i ^ 1U;
      for (const auto [branch, v] :
           llvm::zip_equal(gates, ArrayRef(tree).drop_back())) {
        if (v.parent == gates.size()) {
          continue;
        }
        const auto [first, last] = branch;
        const auto [parent, inverse] = gates[v.parent];
        first->getResult(i).replaceAllUsesWith(first->getOperand(i));
        first->setOperand(i, parent->getOperand(j));
        parent->setOperand(j, first->getResult(i));
        last->getResult(i).replaceAllUsesWith(last->getOperand(i));
        inverse->getResult(j).replaceAllUsesWith(last->getResult(i));
        last->setOperand(i, inverse->getResult(j));
        first->moveBefore(parent);
        last->moveAfter(inverse);
      }
    }
  };

  /// Try the full graph first, then spend the remaining budget on subgraphs.
  [[nodiscard]] static std::optional<Trial>
  embedInteractions(const Environment& env, const InteractionGraph& graph,
                    size_t cutoff, size_t maxOmitted,
                    SmallVectorImpl<size_t>& partial, ParityFan* fan) {
    const auto& target = env.target;
    constexpr size_t budget = 100'000;
    const size_t reserved = cutoff == 0 ? 0 : budget / 2;
    size_t remaining = budget - reserved;
    // A bipartite target cannot contain an odd cycle. The solver can
    // still place a single odd cycle with one distance-two interaction.
    const auto neighbors = [&](size_t wire) {
      return graph[wire] | std::views::transform(&Interaction::neighbor);
    };
    const bool oddCycle = !isBipartite(graph.size(), neighbors) &&
                          isBipartite(target.numSites(), [&](size_t site) {
                            return target.explicitNeighbours(site);
                          });
    auto vertices =
        findTopologyLayout(graph, target, remaining, 0, oddCycle, &partial);
    bool adjacent = vertices.has_value() && !oddCycle;
    if (!vertices && maxOmitted != 0 && remaining >= graph.size()) {
      // A site cannot host more partners than its degree. On a bipartite
      // device two neighbors of the same wire cannot also be adjacent.
      const auto limit = target.maxDegree();
      InteractionGraph subset(graph.size());
      size_t omitted = 0;
      for (auto [u, row] : llvm::enumerate(graph)) {
        for (const auto& edge : row) {
          const auto v = edge.neighbor;
          if (row.size() > limit || graph[v].size() > limit ||
              (oddCycle && llvm::any_of(neighbors(u), [&](size_t w) {
                 return llvm::is_contained(neighbors(v), w);
               }))) {
            omitted += edge.weight;
          } else {
            subset[u].push_back(edge);
          }
        }
      }
      // Each interaction appears at both endpoints.
      if (omitted != 0 && omitted <= 2 * maxOmitted) {
        vertices = findTopologyLayout(subset, target, remaining);
      }
    }
    if (!vertices && cutoff != 0) {
      remaining += reserved;
      vertices = findTopologyLayout(graph, target, remaining, cutoff);
    }
    if (!vertices && fan != nullptr && fan->match(env, graph)) {
      const auto tree = ArrayRef(fan->tree);
      auto fixed = graph;
      for (const auto leaf : tree.drop_back()) {
        fixed[leaf.wire].clear();
      }
      llvm::erase_if(fixed[tree.back().wire], [&](const Interaction& edge) {
        return fixed[edge.neighbor].empty();
      });
      vertices = findTopologyLayout(fixed, target, remaining, 0, false, nullptr,
                                    fan->tree);
      adjacent = vertices.has_value();
    }
    if (!vertices) {
      return std::nullopt;
    }
    SmallVector<QubitIndex> mapping(vertices->begin(), vertices->end());
    return Trial{Layout<QubitIndex>::fromMapping(mapping), adjacent};
  }

  static void compactLayout(Layout<QubitIndex>& layout,
                            const InteractionGraph& graph,
                            const CompilerTarget& target) {
    auto wires = cuthillMcKeeOrder(graph.size(), [&](size_t wire) {
      return graph[wire] | std::views::transform(&Interaction::neighbor);
    });
    llvm::erase_if(wires, [&](size_t wire) { return graph[wire].empty(); });
    const auto sites = cuthillMcKeeOrder(target.numSites(), [&](size_t site) {
      return target.explicitNeighbours(site);
    });

    for (auto [wire, site] : llvm::zip(wires, sites)) {
      layout.swap(layout.getHardwareIndex(wire), site);
    }
  }

  /// Record the circuit and prepare the starting layouts.
  FailureOr<InitialLayouts> prepareRouting(func::FuncOp func, ValueRange wires,
                                           Environment& env) {
    // Bound both sums over neighbors and their distance-weighted costs.
    const size_t maximumWeight = std::numeric_limits<size_t>::max() /
                                 std::max(wires.size(), size_t{1}) /
                                 env.target.numSites();
    // A controlled gate, ECR or Pauli rotation has at most one nonzero
    // Weyl coordinate and costs at most two entanglers. With a SWAP, two
    // coordinates are pi/4. Only iSWAP can realize that with one gate.
    const bool canSkipRanking =
        env.canScoreNative() && env.target.hasUniformRoutingCosts() &&
        llvm::none_of(env.target.synthesisEntanglers(), [](auto entangler) {
          return entangler.gate == CompilerTarget::GateKind::ISWAP;
        });
    env.streams.resize(wires.size(), std::vector<Step>(1));
    Recorder recorder{
        .streams = env.streams,
        .maximumWeight = maximumWeight,
        .canSkipRanking = canSkipRanking,
        .routingMeasurements = findRoutingMeasurements(func),
        .weights{},
    };
    DenseMap<Value, QubitIndex> labels;
    for (auto [q, root] : llvm::enumerate(wires)) {
      labels[root] = q;
    }
    if (failed(recorder.record(func.front(), env.plan, std::move(labels), 1))) {
      return failure();
    }
    return generateInitialLayouts(env, recorder);
  }

  /// Generate at most two structured starts for the routing trials.
  [[nodiscard]] InitialLayouts
  generateInitialLayouts(const Environment& env, const Recorder& recorder) {
    const auto& weights = recorder.weights;
    bool rankAdjacent = env.canScoreNative() && !recorder.canSkipRanking;

    // Physical links need not support any two-qubit operation. In that
    // case even an adjacent layout needs to be checked by the embedding.
    const bool allLinks = env.target.interactionCouplings().size() ==
                          env.target.couplings().size();
    if (allLinks && llvm::all_of(weights, [&](const auto& interaction) {
          const auto [a, b] = interaction.first;
          return env.target.areAdjacent(a, b);
        })) {
      return {
          Trial{Layout<QubitIndex>::identity(env.target.numSites()), true},
          std::nullopt,
          rankAdjacent ||
              (recorder.requiresIdentity && env.plan.hasControlFlow()),
          {},
      };
    }

    const size_t nprogram = env.numProgramQubits;
    const size_t nhardware = env.target.numSites();
    InteractionGraph neighbours(nprogram);
    size_t minimum = std::numeric_limits<size_t>::max();
    size_t totalWeight = 0;
    size_t lightWeight = 0;
    SmallVector<size_t> degree(nprogram, 0);
    SmallVector<size_t> attached(nprogram, 0);
    for (const auto& [pair, weight] : weights) {
      const auto [a, b] = pair;
      neighbours[a].emplace_back(b, weight);
      neighbours[b].emplace_back(a, weight);
      degree[a] += weight;
      degree[b] += weight;
      totalWeight += weight;
      if (weight < minimum) {
        minimum = weight;
        lightWeight = 0;
      }
      if (weight == minimum) {
        lightWeight += weight;
      }
    }

    const size_t maxOmitted = ntrials >= 3 ? totalWeight / 5 : 0;
    SmallVector<size_t> partial;
    const bool native = estimate_ != nullptr && env.canScoreNative() &&
                        !env.plan.hasControlFlow();
    ParityFan fan;
    auto alternative = embedInteractions(
        env, neighbours, lightWeight <= maxOmitted ? minimum : 0, maxOmitted,
        partial, native ? &fan : nullptr);
    if (alternative && !fan.tree.empty()) {
      fan.rewrite();
      return {std::move(alternative), std::nullopt, false, {}};
    }
    // A greedy start can beat a non-identity embedding on a native cost tie.
    rankAdjacent |= recorder.requiresIdentity;
    if (alternative && alternative->adjacent &&
        (!rankAdjacent || ntrials < 3)) {
      return {std::move(alternative), std::nullopt, rankAdjacent, {}};
    }

    const DistanceMatrix distances(env.target);
    SmallVector<std::pair<size_t, size_t>> siteRank;
    siteRank.reserve(nhardware);
    for (size_t hw = 0; hw < nhardware; ++hw) {
      size_t centrality = 0;
      for (size_t other = 0; other < nhardware; ++other) {
        centrality += distances(hw, other);
      }
      siteRank.emplace_back(
          centrality, nhardware - env.target.explicitNeighbours(hw).size());
    }

    // The out-of-range hardware index marks an unplaced program qubit.
    SmallVector<QubitIndex> mapping(nhardware,
                                    static_cast<QubitIndex>(nhardware));
    SmallVector<bool> used(nhardware, false);
    const auto place = [&](size_t wire, size_t site) {
      mapping[wire] = static_cast<QubitIndex>(site);
      used[site] = true;
      for (const auto& [partner, weight] : neighbours[wire]) {
        attached[partner] += weight;
      }
    };
    // Finish the largest embedding reached within the search budget.
    // Preserve a separate greedy start when a full alternative is available.
    size_t placed = 0;
    if (!alternative) {
      for (auto [wire, site] : enumerate(partial)) {
        if (site != nhardware) {
          place(wire, site);
          ++placed;
        }
      }
    }
    for (; placed < nprogram; ++placed) {
      size_t prog = nprogram;
      for (size_t candidate = 0; candidate < nprogram; ++candidate) {
        if (mapping[candidate] == nhardware &&
            (prog == nprogram ||
             std::tie(attached[candidate], degree[candidate]) >
                 std::tie(attached[prog], degree[prog]))) {
          prog = candidate;
        }
      }

      size_t best = nhardware;
      size_t bestCost = 0;
      for (size_t hw = 0; hw < nhardware; ++hw) {
        if (used[hw]) {
          continue;
        }
        size_t cost = 0;
        for (const auto& [partner, weight] : neighbours[prog]) {
          if (mapping[partner] != nhardware) {
            cost += weight * distances(hw, mapping[partner]);
          }
        }
        if (best == nhardware ||
            std::tie(cost, siteRank[hw]) < std::tie(bestCost, siteRank[best])) {
          best = hw;
          bestCost = cost;
        }
      }
      place(prog, best);
    }

    // Complete the permutation with unused sites for routing workspace.
    size_t prog = nprogram;
    for (size_t hw = 0; hw < nhardware; ++hw) {
      if (!used[hw]) {
        mapping[prog++] = static_cast<QubitIndex>(hw);
      }
    }
    auto greedy = Layout<QubitIndex>::fromMapping(mapping);
    if (ntrials >= 3 && !alternative) {
      // A sweep visits every pair containing a program qubit and scans each
      // endpoint's neighbors once per possible partner, including unused sites.
      const auto pairs = nprogram * (2ULL * nhardware - nprogram - 1) / 2;
      const auto sweepWork = pairs + 2ULL * weights.size() * (nhardware - 1);
      const auto gain = [&](size_t moving, size_t replacing) {
        if (moving >= nprogram) {
          return 0.0;
        }
        double result = 0.0;
        for (const auto& [neighbor, weight] : neighbours[moving]) {
          if (neighbor != replacing) {
            const auto before = distances(mapping[moving], mapping[neighbor]);
            const auto after = distances(mapping[replacing], mapping[neighbor]);
            result +=
                static_cast<double>(weight) *
                (static_cast<double>(before) - static_cast<double>(after));
          }
        }
        return result;
      };
      size_t exchanges = 0;
      for (; exchanges < 4 && (exchanges + 1) * sweepWork <= 1'000'000;
           ++exchanges) {
        std::pair<size_t, size_t> best;
        double bestGain = 0.0;
        for (size_t wire = 0; wire < nprogram; ++wire) {
          for (size_t other = wire + 1; other < nhardware; ++other) {
            const auto improvement = gain(wire, other) + gain(other, wire);
            if (improvement > bestGain) {
              best = {wire, other};
              bestGain = improvement;
            }
          }
        }
        if (bestGain == 0.0) {
          break;
        }
        std::swap(mapping[best.first], mapping[best.second]);
      }
      if (exchanges != 0) {
        alternative = Trial{Layout<QubitIndex>::fromMapping(mapping)};
      }
    }
    return {
        Trial{std::move(greedy)},
        std::move(alternative),
        rankAdjacent,
        native ? std::move(neighbours) : InteractionGraph{},
    };
  }

  /// Refine greedy, identity, and random starts with forward/backward routing.
  ///
  /// Score each candidate with a forward traversal, preserving its start
  /// layout.
  Trial generateLayout(InitialLayouts initialLayouts, func::FuncOp func,
                       Environment& env, SmallVectorImpl<Trial>& runners) {
    auto [primary, alternative, rankAdjacent, graph] =
        std::move(initialLayouts);
    if (primary && primary->adjacent && !rankAdjacent) {
      return std::move(*primary);
    }
    // Avoid embedding a layout in the vector object.
    SmallVector<Trial, 0> trials;
    trials.reserve(ntrials);
    size_t randomBegin = ntrials;
    size_t alternativeIndex = ntrials;

    {
      // The reserved trial slots keep these borrowed permutations stable.
      DenseMap<ArrayRef<QubitIndex>, size_t> starts;
      const auto addStart = [&](Trial start) {
        const auto index = trials.size();
        auto& trial = trials.emplace_back(std::move(start));
        const auto mapping = trial.layout.getProgramToHardware();
        if (!starts.try_emplace(mapping, index).second) {
          trials.pop_back();
        }
      };
      if (primary) {
        addStart(std::move(*primary));
      }
      if (trials.size() < ntrials) {
        const size_t firstRandom = trials.size() + 1;
        addStart({Layout<QubitIndex>::identity(env.target.numSites())});
        randomBegin = trials.size();
        auto rng = makeMt19937(env.seed);
        for (size_t i = firstRandom; i < ntrials; ++i) {
          auto random =
              Layout<QubitIndex>::random(env.target.numSites(), rng());
          addStart({std::move(random)});
        }
        if (alternative && trials.size() > randomBegin) {
          // A random draw can already contain the graph-based layout.
          // Keep its tie order and use the full search for it in either case.
          if (const auto it =
                  starts.find(alternative->layout.getProgramToHardware());
              it != starts.end()) {
            alternativeIndex = it->second;
          } else {
            alternativeIndex = trials.size() - 1;
            starts.clear();
            trials.back() = std::move(*alternative);
          }
        }
      }
    }

    // A sole complete embedding needs neither ranking nor SWAP guidance.
    if (trials.size() == 1 && trials.front().adjacent) {
      return std::move(trials.front());
    }
    env.prepareNativeCosts(func, trials.size() > 1 || niterations != 0);
    if (trials.size() == 1 && niterations == 0) {
      return std::move(trials.front());
    }

    const auto sites = env.target.numSites();
    env.prepareConnectivity(trials.size(), searchMemoryLimit);

    std::mutex trialsMutex;
    const Trial* bestCompleted = nullptr;
    // A common layout implies the same suffix only within one strategy.
    std::array<DenseMap<SmallVector<QubitIndex>, const Trial*>, 2> ends, roots;
    const auto refine = [&, this](Trial& t, Focus focus, size_t rounds,
                                  bool extended = false, bool sampled = false) {
      Route path;
      Arena arena(env.target.numSites(), searchMemoryLimit, path);
      RoutingState state({}, t.layout, env);
      state.focus = focus;
      state.extended = extended;
      const bool share =
          focus == Focus::Pair && !extended && rounds != 0 && trials.size() > 1;
      // Use the number of ordered endpoint pairs as a lower bound on
      // the full layout space. Keep A* when even this projection fits
      // the frontier, or when the target has no branching sites.
      state.allowShortcuts = share && sampled && env.nativeCosts &&
                             !env.plan.hasControlFlow() &&
                             env.target.maxDegree() > 2 && nlookahead != 0 &&
                             arena.frontier.capacity() < sites * (sites - 1);
      SmallVector<QubitIndex> previousEnd;
      for (size_t i = 0;; ++i) {
        const auto start = state.layout;
        path.swaps.clear();
        path.ends.clear();

        // Earlier rounds need the final layout even when the score loses.
        if (i == rounds && t.score) {
          state.limit = t.score;
          // The best start before the winner also advances. Only an
          // earlier trial can rule out both ways to reach refinement.
          if (share) {
            std::scoped_lock lock(trialsMutex);
            if (bestCompleted && bestCompleted < &t) {
              state.limit = std::min(*bestCompleted->score, *t.score);
            }
          }
        }
        arena.swaps = 0;
        route<WireDirection::Forward>(env.plan, state, arena, env);
        if (state.exceedsLimit(arena.swaps)) {
          return;
        }
        const auto score = state.score(arena.swaps);
        // A tie is worth keeping only if it gives us a new layout to refine.
        if (!t.score || score < *t.score ||
            (score == *t.score && start != t.layout)) {
          t.layout = start;
          t.adjacent = arena.swaps == 0;
          t.score = score;
          std::swap(t.route, path);
          t.route.totalSwaps = arena.swaps;
        }
        if (i == rounds || arena.swaps == 0 || !env.plan.canChangeLayout) {
          break;
        }
        // The backward pass starts with fresh costs. From the same end
        // as last time, it would return to this round's starting layout.
        // Keep the forward score above, even when the end is unchanged.
        const auto placement = state.layout.getProgramToHardware();
        if (i != 0 && placement == ArrayRef<QubitIndex>(previousEnd)) {
          break;
        }
        if (i + 1 < rounds) {
          previousEnd.assign(placement.begin(), placement.end());
        }
        // A shared layout at either end gives the same remaining route.
        // An earlier trial in its first round has at least as many rounds
        // left and wins ties. Only store that round to bound the cache.
        const auto covered = [&](auto& layouts) {
          if (!share) {
            return false;
          }
          auto layout = llvm::to_vector(state.layout.getProgramToHardware());
          std::scoped_lock lock(trialsMutex);
          if (auto it = layouts.find(layout);
              it != layouts.end() && it->second < &t) {
            return true;
          }
          if (i == 0) {
            layouts[std::move(layout)] = &t;
          }
          return false;
        };
        if (covered(ends[state.allowShortcuts])) {
          break;
        }
        route<WireDirection::Backward>(env.plan, state, arena, env);
        if (state.layout == start || covered(roots[state.allowShortcuts])) {
          break;
        }
      }
    };
    parallelFor(&getContext(), 0, trials.size(), [&](size_t i) {
      auto& t = trials[i];
      refine(t, Focus::Pair, niterations, /*extended=*/false,
             /*sampled=*/i >= randomBegin && i != alternativeIndex);
      std::scoped_lock lock(trialsMutex);
      if (!bestCompleted || t.score < bestCompleted->score) {
        bestCompleted = &t;
      }
    });
    auto* winner = std::ranges::min_element(trials, {}, &Trial::score);
    auto best = std::move(*winner);
    if (best.route.swaps.empty() ||
        best.score->first == std::numeric_limits<size_t>::max() ||
        niterations == 0 || nlookahead == 0 || searchMemoryLimit == 0 ||
        trials.size() == 1) {
      return best;
    }

    // A later start can win on pairs but lose on whole layers. The best
    // earlier trial is stable even when workers skip shared suffixes.
    auto* previous =
        std::ranges::min_element(trials.begin(), winner, {}, &Trial::score);
    const bool wide = env.numProgramQubits > nlookahead;
    const size_t count = (wide ? 4U : 3U) + (graph.empty() ? 0U : 1U);
    runners.assign(env.plan.hasControlFlow() ? 2 * count : count,
                   Trial{best.layout, false, best.score});
    auto windows = MutableArrayRef(runners).drop_front(count);
    std::optional<Trial> line;
    const size_t searches = count + 1 + static_cast<size_t>(previous != winner);
    parallelFor(&getContext(), 0, searches, [&](size_t i) {
      if (i > count) {
        refine(*previous, Focus::Layer, niterations);
        return;
      }
      if (i == count) {
        line = routePairLayers(env);
        return;
      }
      auto& trial = runners[i];
      if (i == 0) {
        refine(trial, Focus::Layer, niterations);
      } else if (i == 1) {
        refine(trial, Focus::Window, 0);
      } else if (i == 2) {
        refine(trial, Focus::Pair, niterations, /*extended=*/true);
        if (trial.layout != best.layout) {
          refine(trial, Focus::Window, niterations, /*extended=*/true);
        }
      } else if (i == 3 && wide) {
        refine(trial, Focus::Window, niterations, /*extended=*/true);
      } else {
        compactLayout(trial.layout, graph, env.target);
        refine(trial, Focus::Pair, 0);
      }
      // Lookahead stops at region boundaries. Try the fixed window once
      // from each new layout and keep both routes for close native scores.
      if (!windows.empty() && trial.layout != best.layout) {
        windows[i].layout = trial.layout;
        refine(windows[i], Focus::Window, 0);
      }
    });
    if (previous != winner) {
      runners.push_back(std::move(*previous));
    }
    llvm::erase_if(runners,
                   [&](const Trial& t) { return t.score >= best.score; });
    if (!runners.empty()) {
      std::swap(best, *std::ranges::min_element(runners, {}, &Trial::score));
      llvm::erase_if(runners, [&](const Trial& trial) {
        return trial.score->first - best.score->first > env.fusionMargin();
      });
    }
    if (line && line->score < best.score &&
        line->score->second <= best.score->second) {
      // Changing interaction order can change fusion throughout the route.
      // Skip replay only when both estimates agree on a clear lead.
      if (best.route.totalSwaps >
              line->route.totalSwaps + Environment::SWAP_MARGIN &&
          best.score->first - line->score->first > env.fusionMargin()) {
        runners.clear();
      } else if (estimate_ != nullptr) {
        runners.push_back(std::move(best));
      }
      best = std::move(*line);
    }
    return best;
  }

  /// Collect dense layers of independent pairs in wire order.
  ///
  /// Keep consecutive interactions on a pair together, including any
  /// intervening single-qubit gates. Represent an idle wire by (q, q).
  static SmallVector<Window, 0> pairLayers(const Streams& streams,
                                           size_t maxLayers) {
    auto pending = llvm::map_to_vector(streams, [](const auto& stream) {
      return ArrayRef(stream).drop_front();
    });
    const auto partner = [&](size_t q) {
      auto& steps = pending[q];
      steps = steps.drop_while([&](const Step& step) {
        return step.other == q || step.other == Step::NO_PARTNER;
      });
      return steps.empty() ? Step::NO_PARTNER : steps.front().other;
    };
    size_t interactions = 0;
    SmallVector<Window, 0> layers;
    while (true) {
      Window layer;
      size_t pairs = 0;
      for (size_t q = 0; q < streams.size(); ++q) {
        const auto other = partner(q);
        if (other == Step::NO_PARTNER || partner(other) != q) {
          layer.emplace_back(q, q);
        } else if (q < other) {
          layer.emplace_back(q, other);
          ++pairs;
        }
      }
      if (pairs == 0) {
        if (4 * interactions < layers.size() * streams.size()) {
          return {};
        }
        return layers;
      }
      interactions += pairs;
      if (layers.size() == maxLayers) {
        return {};
      }
      for (const auto& [a, b] : layer) {
        if (a != b) {
          do {
            pending[a] = pending[a].drop_front();
            pending[b] = pending[b].drop_front();
          } while (partner(a) == b && partner(b) == a);
        }
      }
      layers.push_back(std::move(layer));
    }
  }

  /// Place pairs by their mean position in the neighboring layers.
  static Trial placePairLayers(MutableArrayRef<Window> layers,
                               ArrayRef<size_t> line,
                               ArrayRef<QubitIndex> start) {
    const auto width = start.size();
    SmallVector<double> scores(width);
    const auto neighbors = [&](size_t i, const auto& positions) {
      for (size_t q = 0; q < width; ++q) {
        scores[q] = (i == 0 ? 0 : positions[i - 1][q]) +
                    (i + 1 == layers.size() ? 0 : positions[i + 1][q]);
      }
    };
    const auto sweep = [&](size_t rounds, auto update) {
      for (size_t round = 0; round < rounds; ++round) {
        for (size_t j = 0; j < layers.size(); ++j) {
          update(round % 2 == 0 ? layers.size() - 1 - j : j);
        }
      }
    };

    // Relax the position of each pair towards its neighbors without
    // rounding to sites after every step. This lets distant layers affect
    // the order before the first sort.
    const auto seed = llvm::map_to_vector(start, [width](auto site) {
      return site - 0.5 * (static_cast<double>(width) - 1);
    });
    SmallVector<SmallVector<double>, 0> coordinates(layers.size(), seed);
    sweep(32, [&](size_t i) {
      neighbors(i, coordinates);
      const auto weight = i == 0 || i + 1 == layers.size() ? 0.5 : 0.25;
      for (auto [a, b] : layers[i]) {
        const auto mean = weight * (scores[a] + scores[b]);
        coordinates[i][a] = mean;
        coordinates[i][b] = mean;
      }
    });

    SmallVector<SmallVector<QubitIndex>, 0> positions(layers.size());
    const auto place = [&](size_t i, const auto& adjacent,
                           bool refine = false) {
      neighbors(i, adjacent);
      auto& layer = layers[i];
      if (refine) {
        // Swap if a majority of endpoint comparisons favor the other order.
        // Count an idle wire twice so it has the same weight as a pair.
        for (auto [left, right] : llvm::zip(layer, llvm::drop_begin(layer))) {
          auto [a, b] = left;
          auto [c, d] = right;
          const auto crossings = [&](ArrayRef<QubitIndex> row) {
            return (row[a] > row[c]) + (row[a] > row[d]) + (row[b] > row[c]) +
                   (row[b] > row[d]);
          };
          if ((i == 0 ? 2 : crossings(positions[i - 1])) +
                  (i + 1 == layers.size() ? 2 : crossings(positions[i + 1])) >
              4) {
            std::swap(left, right);
          }
        }
      } else {
        std::ranges::sort(layer, {}, [&](QubitIndexPair pair) {
          return std::pair{scores[pair.first] + scores[pair.second], pair};
        });
      }
      auto& pos = positions[i];
      pos.resize_for_overwrite(width);
      QubitIndex next = 0;
      for (auto [a, b] : layer) {
        if (scores[a] > scores[b]) {
          std::swap(a, b);
        }
        pos[a] = next++;
        if (a != b) {
          pos[b] = next++;
        }
      }
    };
    for (size_t i = 0; i < layers.size(); ++i) {
      place(i, coordinates);
    }
    sweep(4, [&](size_t i) { place(i, positions); });
    sweep(5, [&](size_t i) { place(i, positions, /*refine=*/true); });

    SmallVector<QubitIndex> order(width);
    SmallVector<QubitIndex> mapping(line.begin(), line.end());
    for (auto [q, pos] : enumerate(positions.front())) {
      order[pos] = static_cast<QubitIndex>(q);
      mapping[q] = static_cast<QubitIndex>(line[pos]);
    }
    Trial trial{Layout<QubitIndex>::fromMapping(mapping)};
    auto& path = trial.route;
    // Odd-even transposition sort exchanges each inverted pair once.
    // SWAPs within a phase act on disjoint edges.
    for (const auto& dest : ArrayRef(positions).drop_front()) {
      const auto begin = path.swaps.size();
      bool idle = false;
      for (size_t phase = 0; phase < width; ++phase) {
        const auto count = path.swaps.size();
        for (size_t i = phase % 2; i + 1 < width; i += 2) {
          if (dest[order[i]] > dest[order[i + 1]]) {
            std::swap(order[i], order[i + 1]);
            path.swaps.emplace_back(line[i], line[i + 1]);
          }
        }
        // Two idle phases cover every edge of the line.
        const bool unchanged = count == path.swaps.size();
        if (idle && unchanged) {
          break;
        }
        idle = unchanged;
      }
      if (path.swaps.size() != begin) {
        path.ends.push_back(path.swaps.size());
      }
    }
    return trial;
  }

  /// Plan several layers together on a uniform line.
  std::optional<Trial> routePairLayers(const Environment& env) {
    const auto& target = env.target;
    const size_t width = env.numProgramQubits;
    if (env.plan.hasControlFlow() || width < 4 || target.maxDegree() != 2 ||
        !target.hasUniformRoutingCosts()) {
      return std::nullopt;
    }
    SmallVector<size_t, 2> ends;
    for (size_t site = 0; site < target.numSites(); ++site) {
      if (target.explicitNeighbours(site).size() == 1) {
        ends.push_back(site);
      }
    }
    if (ends.size() != 2) {
      return std::nullopt;
    }
    const auto line = target.shortestPathBetween(ends.front(), ends.back());
    if (line.size() != target.numSites()) {
      return std::nullopt;
    }

    // A transition needs at most width squared comparisons and half as
    // many SWAPs. Keep space for the incumbent and the current candidate.
    const auto budget =
        std::min<size_t>(searchMemoryLimit, size_t{32} * 1024 * 1024);
    const auto bytesPerLayer =
        sizeof(Window) + sizeof(SmallVector<QubitIndex>) +
        sizeof(SmallVector<double>) +
        width * (sizeof(double) + sizeof(QubitIndex) + sizeof(QubitIndexPair)) +
        sizeof(QubitIndexPair) * width * width;
    const auto maxLayers = budget / bytesPerLayer;
    if (maxLayers < 3) {
      return std::nullopt;
    }
    auto layers = pairLayers(env.streams, maxLayers);
    if (layers.size() < 3) {
      return std::nullopt;
    }
    auto start = llvm::to_vector(llvm::seq(env.numProgramQubits));
    auto candidate = placePairLayers(layers, line, start);
    auto rng = makeMt19937(env.seed);
    for (size_t i = 1; i < std::min<size_t>(ntrials, 4); ++i) {
      llvm::shuffle(start.begin(), start.end(), rng);
      auto next = placePairLayers(layers, line, start);
      if (next.route.swaps.size() < candidate.route.swaps.size()) {
        candidate = std::move(next);
      }
    }

    // Score the planned transitions with the same traversal as replay.
    // If early adjacency releases the final gates, omit unused transitions.
    auto& path = candidate.route;
    Arena arena(target.numSites(), searchMemoryLimit, path);
    RoutingState state({}, candidate.layout, env);
    route<WireDirection::Forward>(env.plan, state, arena, env);
    if (arena.batch < arena.replayBatches) {
      path.ends.resize(arena.batch);
      path.swaps.resize(arena.swaps);
    }
    path.totalSwaps = arena.swaps;
    candidate.adjacent = arena.swaps == 0;
    candidate.score = state.score(arena.swaps);
    return candidate;
  }

  /// Shorten a layer of disjoint interactions together.
  ///
  /// Favor a hop saved on a ready pair over several hops saved later.
  /// Commit the sequence only if at least one ready pair becomes adjacent.
  /// Otherwise the normal search guarantees progress on the leading pair.
  [[nodiscard]] static Window routeLayer(ArrayRef<QubitIndexPair> pairs,
                                         size_t frontSize,
                                         Layout<QubitIndex>& layout,
                                         const Environment& env, size_t limit,
                                         Arena& arena) {
    // Each candidate moves just two program qubits. Visit only the
    // interactions incident to those qubits, including any repeated pairs.
    auto& partners = arena.partners;
    partners.resize(layout.size());
    for (const auto& [i, pair] : enumerate(pairs)) {
      partners[pair.first].push_back(
          {.wire = pair.second, .ready = i < frontSize});
      partners[pair.second].push_back(
          {.wire = pair.first, .ready = i < frontSize});
    }

    const DistanceMatrix distance(env);
    auto front = pairs.take_front(frontSize);
    const auto gain = [&](QubitIndex a, QubitIndex b) {
      int ready = 0;
      int future = 0;
      for (const auto from : {a, b}) {
        const auto to = from == a ? b : a;
        for (const auto& partner : partners[layout.getProgramIndex(from)]) {
          const auto other = layout.getHardwareIndex(partner.wire);
          if (other == to) {
            continue; // Exchanging the pair itself preserves its distance.
          }
          const auto before = distance(from, other);
          const auto after = distance(to, other);
          // Each affected distance changes by at most one hop.
          (partner.ready ? ready : future) +=
              (before > after) - (before < after);
        }
      }
      return std::pair{ready, future};
    };

    Window swaps;
    bool finished = false;
    while (swaps.size() < limit) {
      std::pair<int, int> bestGain{};
      QubitIndexPair best;
      for (const auto& [a, b] : front) {
        for (const auto wire : {a, b}) {
          const auto from = layout.getHardwareIndex(wire);
          for (const QubitIndex to : env.explicitNeighbours(from)) {
            if (const auto score = gain(from, to); score > bestGain) {
              best = std::minmax(from, to);
              bestGain = score;
            }
          }
        }
      }
      if (bestGain == std::pair{0, 0}) {
        break;
      }
      swaps.push_back(best);
      layout.swap(best.first, best.second);
      if (llvm::any_of(front, [&](const auto& pair) {
            return distance(layout.getHardwareIndex(pair.first),
                            layout.getHardwareIndex(pair.second)) == 1;
          })) {
        finished = true;
        break;
      }
    }
    // Undo tentative moves before the caller applies the chosen route.
    for (const auto& [a, b] : llvm::reverse(swaps)) {
      layout.swap(a, b);
    }
    for (const auto& [a, b] : pairs) {
      partners[a].clear();
      partners[b].clear();
    }
    if (!finished) {
      swaps.clear();
    }
    return swaps;
  }

  /// Move either endpoint along a shortest path. All eligible moves save
  /// one hop. Prefer the one that leaves cheaper interactions in the window.
  [[nodiscard]] static Window
  descend(Layout<QubitIndex>& layout, const Environment& env,
          const DistanceMatrix& distances, ArrayRef<QubitIndexPair> window,
          size_t distance, float reduction, float alpha, size_t standalone,
          const auto& adjustment) {
    Window moves;
    moves.reserve(distance - 1);
    const auto [a, b] = window.front();
    while (distance > 1) {
      const auto [first, second] = layout.getHardwareIndices(a, b);
      std::optional<QubitIndexPair> best;
      float priority = 0;
      for (const auto from : {first, second}) {
        const auto other = from == first ? second : first;
        for (const QubitIndex to : env.explicitNeighbours(from)) {
          if (distances(other, to) != distance - 1) {
            continue;
          }
          const QubitIndexPair sites(std::minmax(from, to));
          const auto prefix = moves.empty() ? adjustment(sites) : 0;
          layout.swap(from, to);
          float remaining = 0;
          float decay = reduction;
          for (const auto& [x, y] : window.drop_front()) {
            const auto [u, v] = layout.getHardwareIndices(x, y);
            remaining += decay * distances.estimatedSwaps(u, v);
            decay *= reduction;
          }
          layout.swap(from, to);
          const auto score =
              searchPriority(prefix, alpha, standalone, remaining);
          if (!best || score < priority) {
            best = sites;
            priority = score;
          }
        }
      }
      assert(best && "a shortest path must advance");
      layout.swap(best->first, best->second);
      moves.push_back(*best);
      --distance;
    }
    for (const auto& [u, v] : llvm::reverse(moves)) {
      layout.swap(u, v);
    }
    return moves;
  }

  /// Route the leading interaction with bounded A* node storage.
  ///
  /// Drain queued states at the limit, then use distance-reducing SWAPs.
  [[nodiscard]] SmallVector<QubitIndexPair>
  search(ArrayRef<QubitIndexPair> interactions, RoutingState& state,
         Arena& arena, const Environment& env, bool shortest) const {
    auto& frontier = arena.frontier;
    const DistanceMatrix distances(env);
    const auto [first, second] = state.layout.getHardwareIndices(
        interactions.front().first, interactions.front().second);
    const auto distance = distances(first, second);
    if (distance == 1) {
      return {};
    }

    // Give interactions four steps away roughly half the leading weight.
    constexpr float slowDecay = 0.85F;
    const float reduction = state.extended ? slowDecay : lambda.getValue();
    const auto standalone = env.nativeSwapCost.value_or(1L);
    const auto adjustment = [&](QubitIndexPair sites) {
      return state.costs && env.nativeSwapCost.has_value()
                 ? state.costs->swapCostAdjustment(sites.first, sites.second,
                                                   standalone)
                 : int64_t{0};
    };
    if (shortest && distance > 2 && reduction >= 0.F && reduction <= 1.F &&
        frontier.fitsFirstMoves(distance - 1)) {
      return descend(state.layout, env, distances, interactions, distance,
                     reduction, alpha, standalone, adjustment);
    }
    // Two hops apart, the first move popped can already solve the search.
    // Every move changes a different leading site or destination. Rank
    // them in insertion order without projecting or hashing their layouts.
    if (distance == 2 && reduction >= 0.F && reduction <= 1.F &&
        frontier.fitsFirstMoves(env.explicitNeighbours(first).size() +
                                env.explicitNeighbours(second).size())) {
      float best = std::numeric_limits<float>::infinity();
      std::optional<QubitIndexPair> move;
      const auto rest = interactions.drop_front();
      for (auto from : {first, second}) {
        for (const QubitIndex to : env.explicitNeighbours(from)) {
          const QubitIndexPair sites(std::minmax(from, to));
          const auto cost =
              static_cast<int64_t>(standalone) + adjustment(sites);
          const auto other = from == first ? second : first;
          float remaining = distances.estimatedSwaps(to, other);
          // Later interactions have nonnegative weight. Preserve heap ties.
          if (searchPriority(cost, alpha, standalone, remaining) > best) {
            continue;
          }
          state.layout.swap(from, to);
          float decay = reduction;
          for (const auto& [a, b] : rest) {
            const auto [u, v] = state.layout.getHardwareIndices(a, b);
            remaining += decay * distances.estimatedSwaps(u, v);
            decay *= reduction;
          }
          state.layout.swap(from, to);
          const auto priority =
              searchPriority(cost, alpha, standalone, remaining);
          if (priority < best) {
            best = priority;
            move.reset();
            if (distances(to, other) == 1) {
              move = sites;
            }
          } else if (priority == best) {
            // Let the heap break ties as it would in the full search.
            move.reset();
          }
        }
      }
      if (move) {
        return {*move};
      }
    }
    auto* root = frontier.start(state.layout, interactions,
                                env.numProgramQubits, reduction, distance, env);
    bool expandedTwoHops = false;
    for (auto* curr = root; curr != nullptr; curr = frontier.pop()) {
      const auto separation = distances(curr->front[0], curr->front[1]);
      if (separation == 1) {
        return curr->swaps();
      }
      if (frontier.full()) {
        // One SWAP shortens the distance by at most one hop. Unless a
        // two-hop node was expanded, no queued move can finish the route.
        if (!expandedTwoHops) {
          break;
        }
        continue;
      }
      expandedTwoHops |= separation == 2;
      frontier.expand(curr);

      // The nonadjacent front sites have disjoint sets of incident edges.
      for (const auto [moving, hw0] : llvm::enumerate(curr->front)) {
        for (const QubitIndex hw1 : env.explicitNeighbours(hw0)) {
          const QubitIndexPair indices(std::minmax(hw0, hw1));
          // An immediate reversal returns to a known layout. Check its
          // cost because the first SWAP can have a negative marginal cost.
          if (curr->parent != nullptr && curr->parent->front[moving] == hw1 &&
              curr->cost + static_cast<int64_t>(standalone) >=
                  curr->parent->cost) {
            continue;
          }
          if (frontier.full()) {
            break;
          }
          const auto prefix = curr == root ? adjustment(indices) : 0;
          const auto cost =
              curr->cost + static_cast<int64_t>(standalone) + prefix;
          frontier.push(state.layout, curr, moving, hw1, cost, standalone,
                        alpha, distances);
        }
      }
    }

    const auto path = env.target.shortestPathBetween(first, second);

    SmallVector<QubitIndexPair> swaps;
    for (size_t i = 0; i < path.size() - 2; ++i) {
      swaps.emplace_back(path[i], path[i + 1]);
    }

    return swaps;
  }

  /// Return the SWAP sequence to move from one layout to another.
  ///
  /// Implements the 4-Approximation algorithm described in arXiv:1602.05150v3.
  [[nodiscard]] SmallVector<QubitIndexPair>
  restore(const Layout<QubitIndex>& from, const Layout<QubitIndex>& to,
          const Environment& env) const {
    if (from == to) {
      return {};
    }
    Layout curr(from);
    TokenSwapGraph f(env.target);
    SmallVector<QubitIndexPair> swaps;

    f.construct(curr, to);
    while (curr != to) {
      auto chain = f.findHappySWAPChain();
      if (chain.empty()) {
        const auto swap = f.findUnhappySWAP();
        if (!swap) {
          break;
        }
        chain.push_back(*swap);
      }
      for (auto [u, v] : chain) {
        swaps.emplace_back(u, v);
        curr.swap(u, v);
        f.update(u, curr, to);
        f.update(v, curr, to);
      }
    }

    assert(curr == to);

    return swaps;
  }

  /// Reconcile switch branches with one forward and one backward sweep of
  /// happy SWAP chains, starting from the first branch's layout.
  static Layout<QubitIndex> driveby(ArrayRef<RoutingState> children,
                                    const Environment& env) {
    Layout curr(children.front().layout);
    if (llvm::all_of(children.drop_front(), [&](const RoutingState& child) {
          return child.layout == curr;
        })) {
      return curr;
    }

    TokenSwapGraph f(env.target);
    const auto merge = [&](const RoutingState& child) {
      f.construct(curr, child.layout);
      for (auto [u, v] : f.findHappySWAPChain()) {
        curr.swap(u, v);
      }
    };
    llvm::for_each(children.drop_front(), merge);
    llvm::for_each(llvm::reverse(children.drop_back()), merge);
    return curr;
  }

  /// Update the layout and any physical wire cursors together.
  template <RoutingMode Mode>
  static void insertSWAPs(ArrayRef<QubitIndexPair> swaps, RoutingState& state,
                          Arena& arena, IRRewriter* rewriter) {
    for (const auto& [a, b] : swaps) {
      if (state.costs) {
        state.costs->appendSwap(a, b);
      }

      if constexpr (Mode == RoutingMode::Hot) {
        auto in0 = state.wires[a];
        auto in1 = state.wires[b];
        rewriter->setInsertionPointAfterValue(in0);
        auto swap = SWAPOp::create(*rewriter, in0.getLoc(), in0, in1);
        rewriter->replaceAllUsesExcept(in0, swap.getQubit1Out(), swap);
        rewriter->replaceAllUsesExcept(in1, swap.getQubit0Out(), swap);
        state.wires[a] = swap.getQubit0Out();
        state.wires[b] = swap.getQubit1Out();
      }

      state.layout.swap(a, b);
    }

    arena.swaps += swaps.size();
  }

  /// Find measurements required by logical quantum work before placement.
  ///
  /// Other measurements stay pending until the end of their block, even
  /// across an independent region that can change the layout.
  static DenseSet<Operation*> findRoutingMeasurements(func::FuncOp func) {
    DenseSet<Operation*> measurements;
    func.walk([&](Block* block) {
      auto first = llvm::find_if(
          *block, [](Operation& op) { return isa<MeasureOp>(op); });
      if (first == block->end()) {
        return;
      }

      // SSA and effect dependencies run forward in the input block. Only
      // quantum work after the first measurement can depend on readout.
      SetVector<Operation*> required;
      for (Operation& op : llvm::make_range(std::next(first), block->end())) {
        if (!isa<MeasureOp, SinkOp, qtensor::InsertOp>(op) &&
            any_of(op.getOperandTypes(),
                   [](Type type) { return isa<QubitType>(type); })) {
          required.insert(&op);
        }
      }
      if (required.empty()) {
        return;
      }

      DenseMap<Operation*, SmallVector<Operation*, 2>> predecessors;
      walkOperationDependencies(*block,
                                [&](Operation* before, Operation* after) {
                                  predecessors[after].push_back(before);
                                });
      for (size_t cursor = 0; cursor < required.size(); ++cursor) {
        Operation* op = required[cursor];
        if (isa<MeasureOp>(op)) {
          measurements.insert(op);
        }
        if (auto it = predecessors.find(op); it != predecessors.end()) {
          required.insert(it->second.begin(), it->second.end());
        }
      }
    });
    return measurements;
  }

  /// Thread idle sites through the region before their next pending operation,
  /// including terminal readout. Return sites in region argument order.
  static SmallVector<QubitIndex> place(Operation*& op, RoutingState& parent,
                                       IRRewriter& rewriter) {
    SmallVector<Value> addons;
    SmallVector<QubitIndex> sites(op->getNumOperands(), Step::NO_PARTNER);
    for (auto [site, wire] : enumerate(parent.wires)) {
      auto& use = *wire.use_begin();
      if (use.getOwner() == op) {
        sites[use.getOperandNumber()] = site;
      } else {
        sites.push_back(site);
        addons.push_back(wire);
      }
    }
    llvm::erase(sites, Step::NO_PARTNER);
    if (!addons.empty()) {
      op = extend(op, addons, rewriter);
    }
    for (auto [site, result] :
         zip_equal(sites, getQubitValues(op->getResults()))) {
      parent.wires[site] = result;
    }
    return sites;
  }

  /// Return `values` with only the qubit entries realigned according to the
  /// given permutation of hardware indices.
  static SmallVector<Value> realignQubitValues(ValueRange values,
                                               ArrayRef<QubitIndex> perm,
                                               const RoutingState& bundle) {
    SmallVector<Value> realigned(values);
    size_t qubitIndex = 0;
    for (Value& value : realigned) {
      if (isa<QubitType>(value.getType())) {
        value = bundle.wires[perm[qubitIndex++]];
      }
    }
    assert(qubitIndex == perm.size());
    return realigned;
  }

  /// Destination of each physical slot after a layout change.
  static SmallVector<QubitIndex> sitePermutation(const Layout<QubitIndex>& from,
                                                 const Layout<QubitIndex>& to) {
    SmallVector<QubitIndex> permutation(from.size());
    for (size_t site = 0; site < permutation.size(); ++site) {
      permutation[site] = to.getHardwareIndex(from.getProgramIndex(site));
    }
    return permutation;
  }

  /// Capture uses before rebinding so permutation cycles are safe.
  static void realignQubitUses(ValueRange values, ArrayRef<QubitIndex> sites,
                               ArrayRef<QubitIndex> permutation,
                               IRRewriter& rewriter) {
    auto qubits = getQubitValues(values);
    SmallVector<Value> atSite(permutation.size());
    for (auto [site, qubit] : llvm::zip_equal(sites, qubits)) {
      atSite[site] = qubit;
    }
    SmallVector<std::pair<OpOperand*, Value>> replacements;
    for (auto [site, qubit] : llvm::zip_equal(sites, qubits)) {
      replacements.emplace_back(&*qubit.getUses().begin(),
                                atSite[permutation[site]]);
    }
    for (auto [use, value] : replacements) {
      rewriter.modifyOpInPlace(use->getOwner(), [&] { use->set(value); });
    }
  }

  /// Construct child states, route their bodies, reconcile layouts, then
  /// publish the physical result order to the parent.
  template <WireDirection Direction, RoutingMode Mode>
  void routeComposite(const Section& section, RoutingState& parent,
                      Arena& arena, const Environment& env,
                      IRRewriter* rewriter) {
    if (parent.costs) {
      parent.costs->flush();
    }

    auto* op = section.control;
    SmallVector<QubitIndex> sites;
    if constexpr (Mode == RoutingMode::Hot) {
      // Resolve the region on the live wire, including in a cloned circuit.
      const auto site = parent.layout.getHardwareIndex(section.firstWire);
      op = *parent.wires[site].user_begin();
      sites = place(op, parent, *rewriter);
    }

    while (parent.children.size() < op->getNumRegions()) {
      parent.children.emplace_back(Wires{}, Layout<QubitIndex>{}, env,
                                   parent.costs.has_value());
    }
    auto children =
        MutableArrayRef(parent.children).take_front(op->getNumRegions());
    for (auto [index, region] : enumerate(op->getRegions())) {
      const bool after = isa<scf::WhileOp>(op) && index == 1;
      auto& child = children[index];
      child.focus = parent.focus;
      child.extended = parent.extended;
      child.layout = after ? children.front().layout : parent.layout;
      if constexpr (Mode == RoutingMode::Hot) {
        child.wires.resize(env.target.numSites());
        auto args = region.front().getArguments();
        for (auto [site, root] : zip_equal(sites, getQubitValues(args))) {
          child.wires[site] = root;
        }
        if (after) {
          realignQubitUses(args, sites,
                           sitePermutation(parent.layout, child.layout),
                           *rewriter);
        }
      }
      route<Direction, Mode>(section.regions[index], child, arena, env,
                             rewriter);
    }

    Layout<QubitIndex> exit =
        TypeSwitch<Operation*, Layout<QubitIndex>>(op)
            .Case([&](scf::ForOp) {
              insertSWAPs<Mode>(restore(children[0].layout, parent.layout, env),
                                children[0], arena, rewriter);
              return parent.layout;
            })
            .Case([&](scf::WhileOp) {
              insertSWAPs<Mode>(restore(children[1].layout, parent.layout, env),
                                children[1], arena, rewriter);
              return children[0].layout;
            })
            .Case([&](IfOp) {
              // Restore in a canonical direction. Reversing the condition
              // must not change which end gets the odd SWAP.
              auto* from = &children.front();
              auto* to = &children.back();
              if (from->layout.getProgramToHardware() <
                  to->layout.getProgramToHardware()) {
                std::swap(from, to);
              }
              auto swaps = restore(from->layout, to->layout, env);
              const auto half = swaps.size() / 2;
              insertSWAPs<Mode>(ArrayRef(swaps).take_front(half), *from, arena,
                                rewriter);
              std::ranges::reverse(swaps);
              insertSWAPs<Mode>(ArrayRef(swaps).drop_back(half), *to, arena,
                                rewriter);
              assert(from->layout == to->layout);
              return from->layout;
            })
            .Case([&](IndexSwitchOp) {
              auto layout = driveby(children, env);
              for (auto& child : children) {
                insertSWAPs<Mode>(restore(child.layout, layout, env), child,
                                  arena, rewriter);
              }
              return layout;
            });

    for (auto [region, child] : zip_equal(op->getRegions(), children)) {
      if (parent.costs) {
        parent.costs->merge(*child.costs);
      }

      if constexpr (Mode == RoutingMode::Hot) {
        auto* terminator = region.front().getTerminator();
        auto values =
            realignQubitValues(getYieldedValues(region.front()), sites, child);

        rewriter->modifyOpInPlace(terminator, [&] {
          if (auto condition = dyn_cast<scf::ConditionOp>(terminator)) {
            condition.getArgsMutable().assign(values);
          } else {
            terminator->setOperands(values);
          }
        });

        reorderTopologically(region.front(), *rewriter);
      }
    }

    if constexpr (Mode == RoutingMode::Hot) {
      realignQubitUses(op->getResults(), sites,
                       sitePermutation(parent.layout, exit), *rewriter);
    }
    parent.layout = std::move(exit);
  }

  template <WireDirection Direction, RoutingMode Mode>
  void routeStreams(const Section& section, RoutingState& state, Arena& arena,
                    const Environment& env, IRRewriter* rewriter) {
    // Each section drains the frontier before the next section starts.
    auto& live = arena.live;
    // Give each traversal one frontier's worth of A* nodes before taking
    // shortcuts. Reset the budget so identical layouts share a suffix.
    size_t allowance = arena.frontier.capacity();
    live.pending.resize(env.streams.size(), Step::NO_PARTNER);
    live.positions.resize(env.streams.size());
    for (const auto& [q, begin, end] : section.ranges) {
      const auto index = Direction == WireDirection::Forward ? begin : end - 1;
      live.positions[q] = &env.streams[q][index];
      live.active.push_back(q);
    }
    while (true) {
      live.walk<Direction, Mode>(state, env, nlookahead);
      if (live.deferred.empty() || state.exceedsLimit(arena.swaps)) {
        break;
      }
      auto& path = arena.route;
      assert((Mode != RoutingMode::Hot || path.ends.empty() ||
              arena.batch < arena.replayBatches) &&
             "route replay exhausted before the final gate");
      if (arena.batch < arena.replayBatches) {
        const auto begin = arena.batch ? path.ends[arena.batch - 1] : 0;
        const auto end = path.ends[arena.batch++];
        const auto swaps = ArrayRef(path.swaps).slice(begin, end - begin);
        insertSWAPs<Mode>(swaps, state, arena, rewriter);
      } else {
        auto& ahead = arena.ahead;
        const size_t extra = live.deferred.size() - 1;
        size_t limit = nlookahead;
        // A SWAP can save at most one hop for any blocked pair.
        const bool attemptLayer =
            state.focus != Focus::Pair &&
            llvm::any_of(live.deferred, [&](QubitIndex wire) {
              const auto a = state.layout.getHardwareIndex(wire);
              const auto b =
                  state.layout.getHardwareIndex(live.positions[wire]->other);
              return env.distance(a, b) - 1 <= limit;
            });
        if (attemptLayer && state.focus == Focus::Layer) {
          limit = extra + std::min<size_t>(limit, env.numProgramQubits - extra);
        } else if (attemptLayer && state.extended &&
                   state.focus == Focus::Window) {
          limit = env.numProgramQubits;
        }
        ahead.preview<Direction>(live, state, env, limit);
        const ArrayRef<QubitIndexPair> window = ahead.lookahead.window;
        Window swaps;
        if (attemptLayer) {
          const auto ready = std::min(window.size(), live.deferred.size());
          swaps =
              routeLayer(window, ready, state.layout, env, nlookahead, arena);
        }
        if (swaps.empty()) {
          const auto size = 1 + std::min<size_t>(window.size() - 1, nlookahead);
          swaps = search(window.take_front(size), state, arena, env,
                         state.allowShortcuts && allowance == 0);
          if (state.allowShortcuts) {
            allowance -= std::min(allowance, arena.frontier.takeWork());
          }
        }
        insertSWAPs<Mode>(swaps, state, arena, rewriter);
        if constexpr (Direction == WireDirection::Forward &&
                      Mode == RoutingMode::Cold) {
          llvm::append_range(path.swaps, swaps);
          path.ends.push_back(path.swaps.size());
        }
      }
      live.active.swap(live.deferred);
    }
  }

  /// Lookahead stops at each control-flow boundary, even on independent wires.
  template <WireDirection Direction, RoutingMode Mode = RoutingMode::Cold>
  void route(const BlockPlan& plan, RoutingState& state, Arena& arena,
             const Environment& env, IRRewriter* rewriter = nullptr) {
    if (state.costs) {
      state.costs->reset(Direction, Direction == WireDirection::Forward);
    }
    const auto visit = [&](const Section& section) {
      if (!section.ranges.empty()) {
        routeStreams<Direction, Mode>(section, state, arena, env, rewriter);
      }
    };
    const auto visitControl = [&](const Section& section) {
      if (section.control) {
        routeComposite<Direction, Mode>(section, state, arena, env, rewriter);
      }
    };
    if constexpr (Direction == WireDirection::Forward) {
      for (const auto& section : plan.sections) {
        visit(section);
        if (state.exceedsLimit(arena.swaps)) {
          return;
        }
        visitControl(section);
      }
      if (state.costs) {
        for (const auto& [op, q] : plan.readout) {
          state.costs->append(op, {state.layout.getHardwareIndex(q)});
        }
      }
    } else {
      for (const auto& section : llvm::reverse(plan.sections)) {
        visitControl(section);
        visit(section);
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass>
createMappingPass(const MappingPassOptions& options,
                  std::optional<RouteEstimate>& estimate) {
  return std::make_unique<MappingPass>(options, &estimate);
}
} // namespace mlir::qco
