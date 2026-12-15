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
#include "mqt/Dialect/QCO/Utils/Drivers.h"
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
#include "mlir/IR/Dominance.h"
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
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/PriorityQueue.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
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
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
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

using Wires = SmallVector<WireIterator>;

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
    llvm::SmallBitVector used(layout_->initial.size());
    for (const auto vertex : layout_->initial) {
      if (vertex >= 0) {
        if (used[vertex]) {
          return module_.emitError("input qubits share a physical site");
        }
        used[vertex] = true;
      }
    }
    size_t next = 0;
    for (auto& vertex : layout_->initial) {
      if (vertex < 0) {
        while (used[next]) {
          ++next;
        }
        vertex = static_cast<int64_t>(next);
        used[next] = true;
      }
    }
    // Source wires now have sites. Compose the circuit-wire layout, whose
    // positions are those wires, including permutations of elided SWAPs.
    auto circuit = mqt::getCircuitLayout(module_, layout_->inputCount);
    if (failed(circuit)) {
      return failure();
    }
    const auto sites = layout_->initial;
    for (auto [program, wire] : llvm::enumerate(circuit->initial)) {
      layout_->initial[program] = sites[wire];
    }
    layout_->inputCount = circuit->inputCount;
    if (circuit->routing) {
      auto& routing = layout_->routing.emplace(sites.size());
      std::iota(routing.begin(), routing.end(), int64_t{0});
      for (auto [wire, destination] : llvm::enumerate(*circuit->routing)) {
        routing[sites[wire]] = sites[destination];
      }
    }
    module_->setAttr(mqt::kLayoutAttr, layout_->toAttr(module_.getContext()));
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
    computation.wires.emplace_back(alloc.getResult());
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

        computation.wires.emplace_back(qubit);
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
  const auto nhardware = layout.nHardwareQubits();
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

  return map_to_vector(staticQubits,
                       [](Value qubit) { return WireIterator(qubit); });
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
    if (auto it = sites.find(wires[i].qubit()); it != sites.end()) {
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
  SmallVector<Operation*> allocations;
  size_t required = 0;
  for (Operation& op : func.getOps()) {
    size_t width = 0;
    if (isa<AllocOp>(op)) {
      width = 1;
    } else if (auto tensor = dyn_cast<qtensor::AllocOp>(op)) {
      auto type = tensor.getResult().getType();
      if (!type.hasStaticShape()) {
        return tensor.emitError(
            "placement requires a statically sized qubit tensor");
      }
      width = static_cast<size_t>(type.getNumElements());
    } else {
      continue;
    }
    if (required > target.numSites() || width > target.numSites() - required) {
      return func.emitError()
             << "requires more program qubits than the target site count of "
             << target.numSites();
    }
    required += width;
    allocations.push_back(&op);
  }

  size_t vertex = 0;
  LayoutRecorder recorder(func, target);
  for (Operation* alloc : allocations) {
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
    qubits.reserve(static_cast<size_t>(type.getNumElements()));
    for (int64_t index = 0; index < type.getNumElements(); ++index) {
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

  /// Wire order within a block is independent of trial layouts and SWAPs.
  struct Step {
    Operation* op = nullptr;
    // Singles name their own wire. A multi-wire barrier has no partner.
    static constexpr QubitIndex NO_PARTNER =
        std::numeric_limits<QubitIndex>::max();
    QubitIndex other = NO_PARTNER;
    bool first = false;
    const Matrix2x2* single = nullptr;
  };
  using Streams = SmallVector<std::vector<Step>>;

  // Keep the search boundaries so the final traversal releases the same gates.
  struct Route {
    SmallVector<QubitIndexPair, 0> swaps;
    SmallVector<size_t, 0> ends;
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
    DenseSet<Operation*> routingMeasurements;
    Streams streams;
    // Indexed by the original region owner, then by region number.
    DenseMap<Operation*, SmallVector<Streams, 0>> bodies;
    std::deque<Matrix2x2> singles;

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

      // Only a matrix is needed to fuse a numeric single-qubit gate.
      // Keep its address stable as subsequent wires append their matrices.
      if (repeated) {
        const auto prepare = [&](Streams& records) {
          for (auto [q, stream] : enumerate(records)) {
            for (auto& step : stream) {
              if (step.other != q) {
                continue;
              }
              if (auto matrix = oneQubitRunMemberMatrix(
                      dyn_cast<UnitaryOpInterface>(step.op))) {
                step.single = &singles.emplace_back(*matrix);
              }
            }
          }
        };
        prepare(streams);
        for (auto& entry : bodies) {
          for (auto& body : entry.second) {
            prepare(body);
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

  /// Describes a control-flow operation that acts on qubits.
  struct CompositeUnitary {
    /// The composite op (e.g. SCF).
    Operation* op = nullptr;
    /// Indices into a wire vector, where the order of indices has no meaning.
    SmallVector<size_t> indices;
  };

  /// Statistics collected while routing.
  struct Statistics {
    /// The number of inserted swaps.
    size_t nswaps{0};
    /// Merge another statistics object into this one.
    void merge(const Statistics& other) { nswaps += other.nswaps; }
  };

  /// Borrow the target's cached distances without repeating cache
  /// initialization.
  class DistanceMatrix {
  public:
    explicit DistanceMatrix(const CompilerTarget& target)
        : distances_(target.distanceMatrix()), size_(target.numSites()) {}

    [[nodiscard]] size_t operator()(size_t source, size_t target) const {
      return distances_[source * size_ + target];
    }

  private:
    ArrayRef<size_t> distances_;
    size_t size_;
  };

  // Route the leading pair, a complete ready layer, or just the pairs in
  // a fixed window. A* always has the same search budget.
  enum class Focus : uint8_t { Pair, Layer, Window };

  /// Wire slots are physical sites; layout alone tracks logical qubits.
  struct RoutingState {
    /// Create state from layout, enforcing wire[i] = i-th site.
    static RoutingState fromLayout(ArrayRef<WireIterator> roots,
                                   const Layout<QubitIndex>& layout,
                                   const Environment& env) {
      if (!env.streams.empty()) {
        return {{}, layout, env};
      }
      RoutingState state(Wires(layout.nHardwareQubits()), layout, env);
      for (auto [program, wire] : enumerate(roots)) {
        state.wires[layout.getHardwareIndex(program)] = wire;
      }
      return state;
    }

    /// Construct a routing state from a vector of wires and a layout.
    RoutingState(Wires wires, Layout<QubitIndex> layout, const Environment& env)
        : wires(std::move(wires)), layout(std::move(layout)) {
      if (env.nativeCosts) {
        costs.emplace(env.target, env.seed, env.nativeCosts.get(),
                      env.nativeSwapCost);
      }
    }

    // Fall back to the SWAP count if native lowering is unavailable.
    Score score(Statistics stats) {
      return (costs ? costs->score() : std::nullopt)
          .value_or(Score{std::numeric_limits<size_t>::max(), stats.nswaps});
    }

    Wires wires;
    Layout<QubitIndex> layout;
    std::optional<NativeCostTracker> costs;
    Route route;
    Focus focus = Focus::Pair;
    bool extended = false;
  };

  /// Describes a node in the A* search graph.
  struct Node {
    static constexpr QubitIndex SPARE = std::numeric_limits<QubitIndex>::max();

    /// Physical positions of the program qubits in the window.
    SmallVector<QubitIndex> programToHardware;
    /// Labels by site, populated only for expansion or equality checks.
    /// Spectators are distinct, spare sites are interchangeable.
    mutable SmallVector<QubitIndex> hardwareToProgram;
    QubitIndexPair swap;
    Node* parent = nullptr;
    int64_t cost = 0;
    size_t layoutHash = 0;
    float f = 0;
    bool superseded = false;

    /// Cache the inverse for expansion or an exact layout comparison.
    ArrayRef<QubitIndex> layout() const {
      if (hardwareToProgram.empty() && parent != nullptr) {
        hardwareToProgram = parent->hardwareToProgram;
        std::swap(hardwareToProgram[swap.first],
                  hardwareToProgram[swap.second]);
      }
      return hardwareToProgram;
    }

    /// Return the sequence of SWAPs from the root to this node.
    [[nodiscard]] SmallVector<QubitIndexPair> swaps() const {
      SmallVector<QubitIndexPair> seq;
      for (const Node* n = this; n->parent != nullptr; n = n->parent) {
        seq.push_back(n->swap);
      }
      std::ranges::reverse(seq);
      return seq;
    }
  };

  /// A deduplicated priority queue for A* search nodes.
  class SearchFrontier {
  public:
    void clear() {
      queue.clear();
      best.clear();
    }

    /// Number the window wires first. Keep spectator identities in the
    /// inverse only, so scoring does not copy their positions to every child.
    void addRoot(Node* root, const Layout<QubitIndex>& layout,
                 ArrayRef<QubitIndexPair> window, QubitIndex active,
                 float lambda) {
      // The first arena slot always holds the root. Only its layout changes.
      root->programToHardware.clear();
      auto& labels = root->hardwareToProgram;
      labels.assign(layout.nHardwareQubits(), Node::SPARE);
      projected.clear();
      const auto include = [&](QubitIndex program) {
        const auto site = layout.getHardwareIndex(program);
        auto& label = labels[site];
        if (label == Node::SPARE) {
          label = static_cast<QubitIndex>(root->programToHardware.size());
          root->programToHardware.push_back(site);
        }
        return label;
      };
      // Project each interaction once. The leading pair always receives
      // labels 0 and 1, in order. All nodes use the same lookahead weights.
      float decay = 1;
      for (const auto& [a, b] : window) {
        const auto first = include(a);
        projected.push_back(
            {.first = first, .second = include(b), .decay = decay});
        decay *= lambda;
      }
      // Each occupied site outside the window must still compare distinctly.
      auto next = static_cast<QubitIndex>(root->programToHardware.size());
      for (auto site : layout.getProgramToHardware().take_front(active)) {
        if (labels[site] == Node::SPARE) {
          labels[site] = next++;
        }
      }
      while (weights.size() < active) {
        weights.push_back(llvm::hash_value(weights.size()));
      }
      best.insert(LayoutKey(root));
    }

    /// Retain a candidate only if it improves the cost of its layout.
    [[nodiscard]] bool push(Node* node, Node* parent, QubitIndexPair swap,
                            int64_t cost, size_t standalone, float alpha,
                            const DistanceMatrix& distances) {
      node->parent = parent;
      node->swap = swap;
      node->cost = cost;
      node->hardwareToProgram.clear();
      const auto [a, b] = swap;
      const auto& before = parent->hardwareToProgram;
      // Hash the sum of each program weight times its physical site.
      // A transposition changes exactly two terms. Unsigned arithmetic
      // wraps, and a hash match still requires exact layout equality.
      const auto weight = [&](QubitIndex program) {
        return program == Node::SPARE ? size_t{0} : weights[program];
      };
      node->layoutHash = parent->layoutHash +
                         (weight(before[a]) - weight(before[b])) * (b - a);
      auto [it, inserted] = best.insert(LayoutKey(node));
      if (!inserted) {
        if (node->cost >= it->node->cost) {
          return false;
        }
        it->node->superseded = true;
        // The layout is identical, so replacing its representative keeps
        // both the hash and the equality relation unchanged.
        it->node = node;
      }
      // Score only distinct successors. Reuse these positions if the node
      // is expanded, leaving the inverse lazy until then.
      auto& positions = node->programToHardware;
      positions = parent->programToHardware;
      const auto move = [&](QubitIndex from, QubitIndex to) {
        const auto program = parent->hardwareToProgram[from];
        if (program < positions.size()) {
          positions[program] = to;
        }
      };
      move(swap.first, swap.second);
      move(swap.second, swap.first);
      float remaining = 0;
      for (const auto& [first, second, decay] : projected) {
        const auto hops = distances(positions[first], positions[second]);
        remaining += decay * static_cast<float>(hops - 1);
      }
      // Fix the rounding order. Even the last bit can break a priority tie.
      node->f = std::fma(static_cast<float>(standalone), remaining,
                         alpha * static_cast<float>(cost));
      queue.push(node);
      return true;
    }

    /// Pop a node from the frontier.
    [[nodiscard]] Node* pop() {
      while (!queue.empty()) {
        Node* node = queue.top();
        queue.pop();

        // Descendants can still refer to the replaced path.
        assert(node->superseded == (best.find(LayoutKey(node))->node != node));
        if (!node->superseded) {
          return node;
        }
      }

      return nullptr;
    }

  private:
    struct CompareNodePointer {
      bool operator()(const Node* lhs, const Node* rhs) const {
        return lhs->f > rhs->f;
      }
    };

    /// Priority queue of node pointers managed by the caller.
    llvm::PriorityQueue<Node*, std::vector<Node*>, CompareNodePointer> queue;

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
        return lhs.hash == rhs.hash &&
               (lhs.node == rhs.node ||
                lhs.node->layout() == rhs.node->layout());
      }
    };

    DenseSet<LayoutKey, LayoutKeyInfo> best;
    struct Interaction {
      QubitIndex first;
      QubitIndex second;
      float decay;
    };
    SmallVector<Interaction> projected;
    SmallVector<size_t> weights;
  };

  /// Memory arena for A* search nodes, enabling reuse across searches to reduce
  /// allocation overhead.
  ///
  /// Initializing a retained node reuses its layout.
  class Arena {
  public:
    /// Constructs an arena with a limited memory budget.
    ///
    /// The budget of nodes is derived as
    ///
    ///    `searchMemoryLimit / (sizeof(Node) + 2 * nsites *
    ///    sizeof(QubitIndex))`
    ///
    /// The full-layout allowance keeps the search-node limit independent of
    /// compact layout storage, so storage changes do not change routing.
    explicit Arena(size_t nsites, size_t searchMemoryLimit)
        : budget(std::max<size_t>(
              1, searchMemoryLimit /
                     (sizeof(Node) + 2 * nsites * sizeof(QubitIndex)))) {}

    [[nodiscard]] bool full() const { return index == budget; }

    /// Return a node slot to initialize, or nullptr when the arena is full.
    Node* allocate() {
      if (full()) {
        return nullptr;
      }

      if (index == nodes.size()) {
        nodes.emplace_back();
      }
      auto& node = nodes[index++];
      node.superseded = false;
      return &node;
    }

    /// Drop all references to the previous search before reusing its nodes.
    SearchFrontier& reset() {
      frontier.clear();
      index = 0;
      return frontier;
    }

    /// Reclaim the newest candidate before publishing it to the frontier.
    void discardLast() {
      assert(index > 0);
      --index;
    }

  private:
    /// Storage for nodes.
    ///
    /// Uses deque for stable pointers across insertions.
    std::deque<Node> nodes;
    SearchFrontier frontier;
    /// Maximum number of nodes permitted by the memory budget.
    size_t budget;
    /// Next available slot in nodes.
    ///
    /// Acts as the logical size counter.
    size_t index{0};
  };

  /// Describes the graph F of arXiv:1602.05150v3.
  struct TokenSwapGraph {
    explicit TokenSwapGraph(const CompilerTarget& target)
        : f_(llvm::to_vector(llvm::seq(target.numSites()))), target_(target),
          distances_(target) {}

    /// Rebuild F with moves that bring a token closer to its destination.
    void construct(const Layout<QubitIndex>& from,
                   const Layout<QubitIndex>& to) {
      f_.clearEdges();
      for (size_t u = 0; u < target_.numSites(); ++u) {
        const auto dest = to.getHardwareIndex(from.getProgramIndex(u));
        if (u == dest) {
          continue;
        }
        const auto distance = distances_(u, dest);
        for (const auto v : target_.explicitNeighbours(u)) {
          if (distances_(v, dest) < distance) {
            f_.addEdge(u, v);
          }
        }
      }
    }

    /// Try to find a directed cycle in the F graph.
    ///
    /// If there is one, we can apply a happy swap chain. Note that this happy
    /// swap chain does not include the final back edge closing the cycle
    /// because the first SWAP changes the token (the qubit) on the target,
    /// invalidating the edge in F.
    [[nodiscard]] std::optional<SmallVector<QubitIndexPair>>
    findHappySWAPChain() const {
      const auto optCycle = f_.findCycle();
      if (!optCycle) {
        return std::nullopt;
      }
      const auto& cycle = *optCycle;

      SmallVector<QubitIndexPair> swaps;
      for (size_t i = cycle.size() - 1; i > 0; --i) {
        swaps.emplace_back(cycle[i], cycle[i - 1]);
      }
      return swaps;
    }

    /// Find an unhappy SWAP.
    ///
    /// That is, find an edge (u, v), where exchanging u and v, reduces u's
    /// distance to its target location (by one) and increases v's distance from
    /// 0 (already at the correct location) to one.
    [[nodiscard]] std::optional<QubitIndexPair> findUnhappySWAP() const {
      for (const auto u : f_.getNodes()) {
        for (const auto v : f_.getNeighbours(u)) {
          if (f_.getDegree(v) == 0) {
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

  /// A stateful iterator over routing boundaries in a block.
  ///
  /// A routing boundary is a control flow operation (IfOp, IndexSwitchOp,
  /// scf::ForOp, scf::WhileOp) that produces qubit types. These boundaries
  /// delimit regions where qubit routing must account for control flow.
  template <WireDirection Direction> struct Boundary {
    /// Initialize the routing boundary.
    explicit Boundary(Block& block) {
      if constexpr (Direction == WireDirection::Forward) {
        boundary_ = findNextBoundary(&block.front());
      } else {
        boundary_ = findNextBoundary(&block.back());
      }
    }

    /// Advance before rewriting the current routing boundary.
    void advance() {
      assert(boundary_ != nullptr && "cannot advance an exhausted boundary");
      boundary_ = findNextBoundary(next(boundary_));
    }

    /// Return the current boundary operation, or nullptr if exhausted.
    [[nodiscard]] Operation* operation() const { return boundary_; }

  private:
    /// Starting from op, walk the IR in block-order until a boundary operation
    /// is discovered or the block is exhausted.
    Operation* findNextBoundary(Operation* op) {
      for (; op != nullptr; op = next(op)) {
        if (isa<IfOp, IndexSwitchOp, scf::ForOp, scf::WhileOp>(op) &&
            any_of(op->getResultTypes(),
                   [](Type type) { return isa<QubitType>(type); })) {
          return op;
        }
      }
      return nullptr;
    }

    /// Return the next (or previous) operation in block-order.
    static Operation* next(Operation* op) {
      return Direction == WireDirection::Forward ? op->getNextNode()
                                                 : op->getPrevNode();
    }

    Operation* boundary_;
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
        .routingMeasurements = findRoutingMeasurements(func),
        .bodies{},
    };
    SmallVector<Trial, 0> runners;
    auto winner = generateLayout(computation->wires, func, env, runners);
    if (estimate_ != nullptr && winner.score && !env.streams.empty() &&
        winner.score->first != std::numeric_limits<size_t>::max()) {
      auto& result = estimate_->emplace(RouteEstimate{
          .twoQubitGates = winner.score->first,
          .twoQubitDepth = winner.score->second,
          .swaps = winner.route.swaps.size(),
          .fusionMargin = 2 * env.nativeSwapCost.value_or(1),
      });
      // Replay close, distinct routes before changing the operations
      // referenced by the shared wire streams.
      SmallVector<const Trial*> seen{&winner};
      for (auto& trial : runners) {
        if (trial.score->first - result.twoQubitGates > result.fusionMargin ||
            llvm::any_of(seen, [&](const Trial* other) {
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
    RoutingState state(std::move(*wires), layout, env);
    state.route = std::move(chosen);
#ifdef NDEBUG
    // Only the consistency assertion below needs the score during replay.
    if (!state.route.swaps.empty()) {
      state.costs.reset();
    }
#endif
    // Even a SWAP-free route threads physical wires through regions.
    if (!adjacent ||
        Boundary<WireDirection::Forward>(block).operation() != nullptr) {
      Arena arena(target.numSites(), searchMemoryLimit);
      const auto stats = route<WireDirection::Forward, RoutingMode::Hot>(
          block, state, arena, env, &rewriter);
      assert((!expectedScore || state.score(stats) == *expectedScore) &&
             "cold scoring and hot routing must agree");
      if (circuit == getOperation()) {
        numSwaps += stats.nswaps;
      }
    }
    chosen = std::move(state.route);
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
      // Compose this routing after any routing an earlier pass recorded.
      std::vector<int64_t> routing(permutation.size());
      for (auto [site, output] : llvm::enumerate(routing)) {
        output = static_cast<int64_t>(
            permutation[parsed->routing
                            ? static_cast<size_t>((*parsed->routing)[site])
                            : site]);
      }
      parsed->routing = std::move(routing);
      circuit->setAttr(mqt::kLayoutAttr, parsed->toAttr(&getContext()));
    }
    return success();
  }

  /// Return true, if a precedes b (or b precedes a for backwards iteration).
  template <WireDirection Direction>
  static bool precedes(Operation* a, Operation* b) {
    if constexpr (Direction == WireDirection::Forward) {
      return a->isBeforeInBlock(b);
    }
    return b->isBeforeInBlock(a);
  }

  /// Return the qubit values in `values`, preserving their relative order.
  static SmallVector<Value> getQubitValues(ValueRange values) {
    return llvm::filter_to_vector(
        values, [](Value value) { return isa<QubitType>(value.getType()); });
  }

  /// Extend the init arguments of an `scf::ForOp` by adding a given range of
  /// additional SSA values.
  ///
  /// Replaces the existing operation and returns the newly created one.
  static scf::ForOp extend(scf::ForOp forOp, ValueRange addons,
                           IRRewriter& rewriter) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(forOp);

    const auto res =
        forOp.replaceWithAdditionalIterOperands(rewriter, addons, true);
    assert(succeeded(res));
    auto newForOp = cast<scf::ForOp>(*res);

    for (auto [before, after] : llvm::zip_equal(
             addons, newForOp.getResults().take_back(addons.size()))) {
      rewriter.replaceAllUsesExcept(before, after, newForOp);
    }
    return newForOp;
  }

  /// Extend the qubit arguments of an `IfOp` by adding a given range of
  /// additional SSA values.
  ///
  /// Replaces the existing operation and returns the newly created one.
  static IfOp extend(IfOp ifOp, ValueRange addons, IRRewriter& rewriter) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(ifOp);

    auto newIfOp = ifOp.replaceWithAdditionalQubits(rewriter, addons);

    for (auto [before, after] : llvm::zip_equal(
             addons, newIfOp->getResults().take_back(addons.size()))) {
      rewriter.replaceAllUsesExcept(before, after, newIfOp);
    }

    return newIfOp;
  }

  /// Extend the target arguments of an `IndexSwitchOp` by adding a given range
  /// of additional SSA values.
  ///
  /// Replaces the existing operation and returns the newly created one.
  static IndexSwitchOp extend(IndexSwitchOp switchOp, ValueRange addons,
                              IRRewriter& rewriter) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(switchOp);

    auto newSwitchOp = switchOp.replaceWithAdditionalTargets(rewriter, addons);
    for (auto [before, after] : llvm::zip_equal(
             addons, newSwitchOp.getLinearResults().take_back(addons.size()))) {
      rewriter.replaceAllUsesExcept(before, after, newSwitchOp);
    }
    return newSwitchOp;
  }

  /// Extend the arguments of an `scf::WhileOp` by adding a given range of
  /// additional SSA values.
  ///
  /// Replaces the existing operation and returns the newly created one.
  static scf::WhileOp extend(scf::WhileOp whileOp, ValueRange addons,
                             IRRewriter& rewriter) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(whileOp);

    Block* oldBefBlock = whileOp.getBeforeBody();
    Block* oldAftBlock = whileOp.getAfterBody();

    const auto oldBefNumArgs = oldBefBlock->getNumArguments();
    const auto oldAftNumArgs = oldAftBlock->getNumArguments();

    // Create a new while op at the same location as the old one with the
    // additional arguments.

    SmallVector<Value> newInits(whileOp.getInits());
    newInits.append(addons.begin(), addons.end());

    SmallVector<Type> newTypes(whileOp.getResultTypes());
    newTypes.append(addons.getTypes().begin(), addons.getTypes().end());

    auto newWhileOp =
        scf::WhileOp::create(rewriter, whileOp.getLoc(), newTypes, newInits);

    const SmallVector<Location> beforeLocs(newInits.size(), whileOp.getLoc());
    const SmallVector<Location> afterLocs(newTypes.size(), whileOp.getLoc());
    Block* newBefBlock =
        rewriter.createBlock(&newWhileOp.getBefore(), {},
                             ValueRange(newInits).getTypes(), beforeLocs);
    Block* newAftBlock =
        rewriter.createBlock(&newWhileOp.getAfter(), {}, newTypes, afterLocs);

    rewriter.mergeBlocks(oldBefBlock, newBefBlock,
                         newBefBlock->getArguments().take_front(oldBefNumArgs));
    rewriter.mergeBlocks(oldAftBlock, newAftBlock,
                         newAftBlock->getArguments().take_front(oldAftNumArgs));

    auto conditionOp = cast<scf::ConditionOp>(newBefBlock->getTerminator());
    rewriter.setInsertionPoint(conditionOp);

    // Replace the old condition operation with one that includes the new
    // "before" block arguments.

    SmallVector<Value> newConditionArgs(conditionOp.getArgs());
    llvm::append_range(newConditionArgs,
                       newBefBlock->getArguments().drop_front(oldBefNumArgs));

    scf::ConditionOp::create(rewriter, conditionOp.getLoc(),
                             conditionOp.getCondition(), newConditionArgs);
    rewriter.eraseOp(conditionOp);

    // Replace the old yield operation with one that includes the new "after"
    // block arguments.

    auto yieldOp = cast<scf::YieldOp>(newAftBlock->getTerminator());
    rewriter.setInsertionPoint(yieldOp);

    SmallVector<Value> newYieldArgs(yieldOp.getResults());
    llvm::append_range(newYieldArgs,
                       newAftBlock->getArguments().drop_front(oldAftNumArgs));

    scf::YieldOp::create(rewriter, yieldOp.getLoc(), newYieldArgs);
    rewriter.eraseOp(yieldOp);

    // Finally, replace the old while operation with the new one.

    rewriter.replaceOp(
        whileOp, newWhileOp.getResults().take_front(whileOp.getNumResults()));

    for (auto [before, after] : llvm::zip_equal(
             addons, newWhileOp->getResults().take_back(addons.size()))) {
      rewriter.replaceAllUsesExcept(before, after, newWhileOp);
    }

    return newWhileOp;
  }

  /// Record a gate in wire order, retaining the operand order for scoring.
  static bool recordStep(Streams& streams, ArrayRef<WireIterator> wires,
                         Operation* op, ArrayRef<size_t> indices,
                         UnitaryOpInterface gate) {
    if (indices.size() == 1 && (gate || isa<MeasureOp, DelayOp, ResetOp>(op))) {
      const auto q = static_cast<QubitIndex>(indices.front());
      streams[q].push_back({op, q});
    } else if (isa<BarrierOp>(op)) {
      for (auto q : indices) {
        streams[q].push_back({op});
      }
    } else if (gate && indices.size() == 2) {
      const auto a = static_cast<QubitIndex>(indices[0]);
      const auto b = static_cast<QubitIndex>(indices[1]);
      const bool first = wires[a].qubit() == gate.getOutputQubit(0);
      streams[a].push_back({op, b, first});
      streams[b].push_back({op, a, !first});
    } else {
      return false;
    }
    return true;
  }

  /// Discard incomplete recordings and terminate each complete wire.
  static void finishRecording(Streams& streams, ArrayRef<WireIterator> wires) {
    if (!llvm::all_of(wires, [](const WireIterator& wire) {
          return wire == std::default_sentinel;
        })) {
      streams.clear();
    }
    for (auto& stream : streams) {
      stream.emplace_back();
    }
  }

  /// Record each complete branch or loop body independently. Nested control
  /// flow needs the graph traversal in its enclosing block.
  static void recordBodies(func::FuncOp func, Environment& env) {
    func.walk([&](Operation* op) {
      if (!isa<IfOp, IndexSwitchOp, scf::ForOp, scf::WhileOp>(op)) {
        return;
      }
      for (auto [i, region] : enumerate(op->getRegions())) {
        auto roots = getQubitValues(region.front().getArguments());
        if (roots.empty()) {
          continue;
        }
        auto wires =
            llvm::map_to_vector(roots, [](Value q) { return WireIterator(q); });
        Streams records(roots.size(), std::vector<Step>(1));
        walkProgramGraph<WireDirection::Forward>(
            wires, [&](const Frontier& frontier,
                       SmallVectorImpl<Operation*>& released) {
              for (const auto& [step, indices] : frontier) {
                if (!step->hasTrait<OpTrait::IsTerminator>() &&
                    !recordStep(records, wires, step, indices,
                                dyn_cast<UnitaryOpInterface>(step))) {
                  return WalkResult::interrupt();
                }
                released.push_back(step);
              }
              return WalkResult::advance();
            });
        finishRecording(records, wires);
        if (!records.empty()) {
          auto& bodies = env.bodies[op];
          bodies.resize(op->getNumRegions());
          bodies[i] = std::move(records);
        }
      }
    });
  }

  /// Collect bounded interaction frequencies through wire-preserving loops.
  ///
  /// Track whether each two-qubit run contains just one gate whose cost
  /// cannot improve with routing. Loop boundaries end runs.
  static bool
  collectInteractionWeights(Wires wires,
                            DenseMap<QubitIndexPair, size_t>& weights,
                            size_t repetitions, size_t maximumWeight,
                            bool& canSkipRanking, Streams& streams) {
    bool supported = true;
    walkProgramGraph<WireDirection::Forward>(
        MutableArrayRef(wires.data(), wires.size()),
        [&](const Frontier& frontier, SmallVectorImpl<Operation*>& released) {
          for (const auto& [op, indices] : frontier) {
            if (auto loop = dyn_cast<scf::ForOp>(op)) {
              streams.clear();
              const auto tripCount = loop.getStaticTripCount();
              if (!tripCount || tripCount->isZero()) {
                supported = false;
                return WalkResult::interrupt();
              }
              Wires children(wires.size());
              for (size_t index : indices) {
                const auto position =
                    cast<OpResult>(wires[index].qubit()).getResultNumber();
                auto argument = loop.getRegionIterArgs()[position];
                children[index] = WireIterator(argument);
              }
              const size_t iterations =
                  tripCount->getLimitedValue(maximumWeight);
              const size_t weight = repetitions > maximumWeight / iterations
                                        ? maximumWeight
                                        : repetitions * iterations;
              if (!collectInteractionWeights(std::move(children), weights,
                                             weight, maximumWeight,
                                             canSkipRanking, streams)) {
                supported = false;
                return WalkResult::interrupt();
              }
            } else if (op->getNumRegions() != 0 &&
                       !isa<UnitaryOpInterface>(op)) {
              supported = false;
              return WalkResult::interrupt();
            }
            auto gate = dyn_cast<UnitaryOpInterface>(op);
            if (!streams.empty() &&
                !isa<AllocOp, qtensor::ExtractOp, SinkOp, qtensor::InsertOp>(
                    op) &&
                !recordStep(streams, wires, op, indices, gate)) {
              streams.clear();
            }
            if (gate && indices.size() == 2 && !isa<BarrierOp>(op)) {
              const auto a = static_cast<QubitIndex>(indices[0]);
              const auto b = static_cast<QubitIndex>(indices[1]);
              auto& weight = weights[std::minmax(a, b)];
              // Routing SWAPs within a run preserve the unordered program
              // pair. A SWAP involving a third site ends the run.
              canSkipRanking = canSkipRanking &&
                               (gate.isControlled() ||
                                isa<ECROp, RXXOp, RYYOp, RZZOp, RZXOp>(op)) &&
                               (weight == 0 || !feedsFromSameTwoQubitRun(gate));
              weight += std::min(repetitions, maximumWeight - weight);
            }
            released.emplace_back(op);
          }
          return WalkResult::advance();
        });
    if (!streams.empty()) {
      finishRecording(streams, wires);
    }
    return supported;
  }

  struct InitialLayouts {
    std::optional<Trial> primary;
    std::optional<Trial> alternative;
    bool rankAdjacent = false;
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

  /// Try the full graph first and, if requested, omit its lightest edges.
  [[nodiscard]] static std::optional<Trial>
  embedInteractions(ArrayRef<SmallVector<Interaction>> graph,
                    const CompilerTarget& target, size_t cutoff) {
    constexpr size_t budget = 100'000;
    const size_t reserved = cutoff == 0 ? 0 : budget / 2;
    size_t remaining = budget - reserved;
    // A bipartite target cannot contain an odd cycle. The solver can
    // still place a single odd cycle with one distance-two interaction.
    const auto neighbors = [&](size_t wire) {
      return graph[wire] | std::views::transform(&Interaction::neighbor);
    };
    const bool attachLeaf = cutoff == 0 &&
                            !isBipartite(graph.size(), neighbors) &&
                            isBipartite(target.numSites(), [&](size_t site) {
                              return target.explicitNeighbours(site);
                            });
    auto vertices = findTopologyLayout(graph, target, remaining, 0, attachLeaf);
    const bool adjacent = vertices.has_value() && !attachLeaf;
    if (!vertices && cutoff != 0) {
      remaining += reserved;
      vertices = findTopologyLayout(graph, target, remaining, cutoff);
    }
    if (!vertices) {
      return std::nullopt;
    }
    SmallVector<QubitIndex> mapping(vertices->begin(), vertices->end());
    return Trial{Layout<QubitIndex>::fromMapping(mapping), adjacent};
  }

  /// Generate at most two structured starts for the routing trials.
  [[nodiscard]] InitialLayouts generateInitialLayouts(const Wires& wires,
                                                      Environment& env) {
    const bool scoreNative = env.canScoreNative();
    DenseMap<QubitIndexPair, size_t> weights;
    // Bound both sums over neighbors and their distance-weighted costs.
    const size_t maximumWeight = std::numeric_limits<size_t>::max() /
                                 std::max(wires.size(), size_t{1}) /
                                 env.target.numSites();

    // A controlled gate, ECR or Pauli rotation has at most one nonzero
    // Weyl coordinate and costs at most two entanglers. With a SWAP, two
    // coordinates are pi/4. Only iSWAP can realize that with one gate.
    bool canSkipRanking =
        scoreNative && env.target.hasUniformRoutingCosts() &&
        llvm::none_of(env.target.synthesisEntanglers(), [](auto entangler) {
          return entangler.gate == CompilerTarget::GateKind::ISWAP;
        });
    // Null steps bound each wire in both traversal directions. Placement
    // replaces the allocation and sink operations at these boundaries.
    auto& streams = env.streams;
    streams.resize(wires.size(), std::vector<Step>(1));
    if (!collectInteractionWeights(wires, weights, 1, maximumWeight,
                                   canSkipRanking, streams)) {
      streams.clear();
      return {};
    }
    const bool rankAdjacent = scoreNative && !canSkipRanking;

    if (llvm::all_of(weights, [&](const auto& interaction) {
          const auto [a, b] = interaction.first;
          return env.target.areAdjacent(a, b);
        })) {
      return {
          Trial{Layout<QubitIndex>::identity(env.target.numSites()), true},
          std::nullopt,
          rankAdjacent,
      };
    }

    const size_t nprogram = wires.size();
    const size_t nhardware = env.target.numSites();
    SmallVector<SmallVector<Interaction>> neighbours(nprogram);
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

    // Embed disjoint logical paths along one path through the target sites.
    // Use one hardware walk to bound the search; this can miss valid
    // embeddings.
    if (llvm::all_of(neighbours, [](const auto& adjacent) {
          return adjacent.size() <= 2;
        })) {
      SmallVector<size_t> order;
      SmallVector<bool> visited(nprogram, false);
      for (size_t start = 0; start < nprogram; ++start) {
        if (neighbours[start].size() > 1 || visited[start]) {
          continue;
        }
        size_t current = start;
        while (current != nprogram) {
          order.push_back(current);
          visited[current] = true;
          size_t next = nprogram;
          for (const auto& edge : neighbours[current]) {
            if (!visited[edge.neighbor]) {
              next = edge.neighbor;
            }
          }
          current = next;
        }
      }
      if (order.size() == nprogram) {
        SmallVector<size_t> remaining(nhardware, 0);
        SmallVector<bool> usedHardware(nhardware, false);
        for (size_t hw = 0; hw < nhardware; ++hw) {
          remaining[hw] = env.target.explicitNeighbours(hw).size();
        }
        auto current = static_cast<size_t>(
            std::distance(remaining.begin(), llvm::min_element(remaining)));
        SmallVector<QubitIndex> mapping(nhardware,
                                        static_cast<QubitIndex>(nhardware));
        size_t placed = 0;
        while (current != nhardware && placed < nprogram) {
          mapping[order[placed++]] = static_cast<QubitIndex>(current);
          usedHardware[current] = true;
          size_t next = nhardware;
          for (const auto neighbour : env.target.explicitNeighbours(current)) {
            --remaining[neighbour];
            if (!usedHardware[neighbour] &&
                (remaining[neighbour] != 0 || placed + 1 == nprogram) &&
                (next == nhardware ||
                 std::tie(remaining[neighbour], neighbour) <
                     std::tie(remaining[next], next))) {
              next = neighbour;
            }
          }
          current = next;
        }
        if (placed == nprogram) {
          for (size_t hw = 0; hw < nhardware; ++hw) {
            if (!usedHardware[hw]) {
              mapping[placed++] = static_cast<QubitIndex>(hw);
            }
          }
          return {
              Trial{Layout<QubitIndex>::fromMapping(mapping), true},
              std::nullopt,
              rankAdjacent,
          };
        }
      }
    }

    std::optional<Trial> alternative;
    if (!rankAdjacent || ntrials >= 3) {
      const bool tryRepeated = ntrials >= 3 && lightWeight <= totalWeight / 5;
      alternative =
          embedInteractions(neighbours, env.target, tryRepeated ? minimum : 0);
      if (alternative && alternative->adjacent && !rankAdjacent) {
        return {std::move(alternative), std::nullopt, false};
      }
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
    for (size_t placed = 0; placed < nprogram; ++placed) {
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
      mapping[prog] = static_cast<QubitIndex>(best);
      used[best] = true;
      for (const auto& [partner, weight] : neighbours[prog]) {
        attached[partner] += weight;
      }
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
    return {Trial{std::move(greedy)}, std::move(alternative), rankAdjacent};
  }

  /// Refine greedy, identity, and random starts with forward/backward routing.
  ///
  /// Score each candidate with a forward traversal, preserving its start
  /// layout.
  Trial generateLayout(ArrayRef<WireIterator> wires, func::FuncOp func,
                       Environment& env, SmallVectorImpl<Trial>& runners) {
    auto [primary, alternative, rankAdjacent] =
        generateInitialLayouts(Wires(wires), env);
    if (primary && primary->adjacent && !rankAdjacent) {
      return std::move(*primary);
    }
    // Avoid embedding a layout in the vector object.
    SmallVector<Trial, 0> trials;
    trials.reserve(ntrials);

    {
      // The reserved trial slots keep these borrowed permutations stable.
      DenseSet<ArrayRef<QubitIndex>> starts;
      const auto addStart = [&](Trial start) {
        auto& trial = trials.emplace_back(std::move(start));
        if (!starts.insert(trial.layout.getProgramToHardware()).second) {
          trials.pop_back();
        }
      };
      if (primary) {
        addStart(std::move(*primary));
      }
      if (trials.size() < ntrials) {
        const size_t firstRandom = trials.size() + 1;
        addStart({Layout<QubitIndex>::identity(env.target.numSites())});
        const auto randomBegin = trials.size();
        auto rng = makeMt19937(env.seed);
        for (size_t i = firstRandom; i < ntrials; ++i) {
          auto random = Layout<QubitIndex>::random(
              env.target.numSites(), env.target.numSites(), rng());
          addStart({std::move(random)});
        }
        if (alternative && trials.size() > randomBegin &&
            !starts.contains(alternative->layout.getProgramToHardware())) {
          // Replace the last distinct random start, preserving the trial budget
          // and the precedence of the other layouts on ties.
          starts.clear();
          trials.back() = std::move(*alternative);
        }
      }
    }

    // A sole complete embedding needs neither ranking nor SWAP guidance.
    if (trials.size() == 1 && trials.front().adjacent) {
      return std::move(trials.front());
    }
    const bool repeated = trials.size() > 1 || niterations != 0;
    if (repeated && env.streams.empty()) {
      recordBodies(func, env);
    }
    env.prepareNativeCosts(func, repeated);
    if (trials.size() == 1 && niterations == 0) {
      return std::move(trials.front());
    }

    Block& block = func.getFunctionBody().front();
    std::mutex endsMutex;
    std::map<SmallVector<QubitIndex>, const Trial*> ends;
    const auto refine = [&, this](Trial& t, Focus focus,
                                  bool extended = false) {
      Arena arena(env.target.numSites(), searchMemoryLimit);
      auto state = RoutingState::fromLayout(wires, t.layout, env);
      state.focus = focus;
      state.extended = extended;
      for (size_t i = 0;; ++i) {
        const auto start = state.layout;
        state.route.swaps.clear();
        state.route.ends.clear();

        const auto stats =
            route<WireDirection::Forward>(block, state, arena, env);
        const auto score = state.score(stats);
        // A layer rewrite must pay for its extra moves. Keep the
        // original layout and its route until a rewrite improves it.
        const bool accept = focus == Focus::Pair
                                ? !t.score || score <= *t.score
                                : score.first < t.score->first &&
                                      score.second <= t.score->second &&
                                      (focus != Focus::Layer ||
                                       stats.nswaps <= t.route.swaps.size());
        if (accept) {
          Trial previous = std::exchange(t, Trial{
                                                start,
                                                stats.nswaps == 0,
                                                score,
                                                std::move(state.route),
                                            });
          if (focus == Focus::Layer) {
            // Keep only the preceding improvement, even for many rounds.
            runners.clear();
            runners.push_back(std::move(previous));
          } else {
            state.route = std::move(previous.route);
          }
        }
        if (i == niterations || stats.nswaps == 0 ||
            (focus == Focus::Window && !extended)) {
          break;
        }
        // On fixed streams the end layout determines the backward route.
        // An earlier trial at that layout on its first round explores the
        // same suffix with at least as many rounds left and wins any tie.
        if (focus == Focus::Pair && !extended && !env.streams.empty() &&
            trials.size() > 1) {
          auto end = llvm::to_vector(state.layout.getProgramToHardware());
          std::scoped_lock lock(endsMutex);
          if (auto it = ends.find(end); it != ends.end() && it->second < &t) {
            break;
          }
          if (i == 0) {
            ends[std::move(end)] = &t;
          }
        }
        route<WireDirection::Backward>(block, state, arena, env);
        // Back at the roots each wire occupies its layout entry.
        if (state.layout == start) {
          break;
        }
      }
    };
    parallelForEach(&getContext(), trials,
                    [&](Trial& t) { refine(t, Focus::Pair); });
    auto best = std::move(*std::ranges::min_element(trials, {}, &Trial::score));
    if (best.route.swaps.empty() ||
        best.score->first == std::numeric_limits<size_t>::max() ||
        niterations == 0 || nlookahead == 0 || searchMemoryLimit == 0 ||
        trials.size() == 1) {
      return best;
    }

    // A dense front can fill the window before a later pair gets a vote.
    // Compare both views from the same layout. A window that can hold
    // an entire matching also admits a second placement refinement with
    // slower decay, provided the user did not override the decay factor.
    const auto swaps = best.route.swaps.size();
    const size_t width = env.numProgramQubits;
    if (width / 2 > nlookahead) {
      refine(best, Focus::Layer);
      return best;
    }
    const bool extend = lambda == MappingPassOptions{}.lambda;
    const auto initial = *best.score;
    Trial fixed{best.layout, false, initial};
    Trial distant{best.layout};
    parallelFor(&getContext(), 0, extend ? 3 : 2, [&](size_t i) {
      if (i == 0) {
        refine(best, Focus::Layer);
      } else if (i == 1) {
        refine(fixed, Focus::Window);
      } else {
        const auto start = distant.layout;
        refine(distant, Focus::Pair, true);
        if (distant.score->first >= initial.first ||
            distant.score->second > initial.second) {
          distant = Trial{start, false, initial};
        }
        if (distant.layout != start || width > nlookahead) {
          refine(distant, Focus::Window, true);
        }
      }
    });
    const auto consider = [&](Trial& t) {
      if (t.route.swaps.empty()) {
        return;
      }
      if (t.score < best.score) {
        std::swap(t, best);
      }
      runners.push_back(std::move(t));
    };
    consider(fixed);
    if (distant.route.swaps.size() <= swaps) {
      consider(distant);
    }
    return best;
  }

  /// Shorten a layer of disjoint interactions together.
  ///
  /// Favor a hop saved on a ready pair over several hops saved later.
  /// Commit the sequence only if at least one ready pair becomes adjacent.
  /// Otherwise the normal search guarantees progress on the leading pair.
  [[nodiscard]] static Window routeLayer(ArrayRef<QubitIndexPair> pairs,
                                         size_t frontSize,
                                         Layout<QubitIndex> layout,
                                         const CompilerTarget& target,
                                         size_t limit) {
    // Each candidate moves just two program qubits. Visit only the
    // interactions incident to those qubits, including any repeated pairs.
    struct Partner {
      QubitIndex wire;
      bool ready;
    };
    SmallVector<SmallVector<Partner, 4>, 0> partners(layout.nProgramQubits());
    for (const auto& [i, pair] : enumerate(pairs)) {
      partners[pair.first].push_back(
          {.wire = pair.second, .ready = i < frontSize});
      partners[pair.second].push_back(
          {.wire = pair.first, .ready = i < frontSize});
    }

    const DistanceMatrix distance(target);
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
    while (swaps.size() < limit) {
      std::pair<int, int> bestGain{};
      QubitIndexPair best;
      for (const auto& [a, b] : front) {
        for (const auto wire : {a, b}) {
          const auto from = layout.getHardwareIndex(wire);
          for (const QubitIndex to : target.explicitNeighbours(from)) {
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
        return swaps;
      }
    }
    return {};
  }

  /// Route the leading interaction with bounded A* node storage.
  ///
  /// Drain queued states at the limit, then use distance-reducing SWAPs.
  [[nodiscard]] SmallVector<QubitIndexPair>
  search(ArrayRef<QubitIndexPair> interactions, RoutingState& state,
         Arena& arena, const Environment& env) const {
    auto& frontier = arena.reset();
    Node* root = arena.allocate();
    assert(root != nullptr && "expected root allocation to succeed");

    const DistanceMatrix distances(env.target);
    const auto [first, second] = state.layout.getHardwareIndices(
        interactions.front().first, interactions.front().second);
    if (distances(first, second) == 1) {
      return SmallVector<QubitIndexPair>{};
    }

    // Give interactions four steps away roughly half the leading weight.
    constexpr float slowDecay = 0.85F;
    frontier.addRoot(root, state.layout, interactions, env.numProgramQubits,
                     state.extended ? slowDecay : lambda.getValue());
    const auto standalone = env.nativeSwapCost.value_or(1L);
    for (Node* curr = root; curr != nullptr; curr = frontier.pop()) {
      const auto& sites = curr->programToHardware;
      if (distances(sites[0], sites[1]) == 1) {
        return curr->swaps();
      }
      if (arena.full()) {
        continue;
      }

      std::ignore = curr->layout();
      // The nonadjacent front sites have disjoint sets of incident edges.
      for (const auto hw0 : {sites[0], sites[1]}) {
        for (const QubitIndex hw1 : env.target.explicitNeighbours(hw0)) {
          const QubitIndexPair indices(std::minmax(hw0, hw1));
          // An immediate reversal returns to a known layout. Check its
          // cost because the first SWAP can have a negative marginal cost.
          if (curr->parent != nullptr && indices == curr->swap &&
              curr->cost + static_cast<int64_t>(standalone) >=
                  curr->parent->cost) {
            continue;
          }
          Node* child = arena.allocate();
          if (child == nullptr) {
            break;
          }

          const auto prefix =
              curr == root && state.costs && env.nativeSwapCost.has_value()
                  ? state.costs->swapCostAdjustment(indices.first,
                                                    indices.second, standalone)
                  : 0;
          const auto cost =
              curr->cost + static_cast<int64_t>(standalone) + prefix;
          if (!frontier.push(child, curr, indices, cost, standalone, alpha,
                             distances)) {
            arena.discardLast();
          }
        }
      }
    }

    // Fallback to shortest-path swapping, if the budget is exhausted.
    // Greedy completion can cost later gates. Thus, increase the search
    // budget when routing quality matters more than memory use.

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

    while (true) {
      f.construct(curr, to);

      if (const auto happy = f.findHappySWAPChain()) {
        for (const auto& swap : *happy) {
          swaps.emplace_back(swap);
          curr.swap(swap.first, swap.second);
        }
        continue;
      }

      // If there are no happy or unhappy swaps anymore,
      // the final placement of every token is reached.

      const auto unhappy = f.findUnhappySWAP();
      if (!unhappy) {
        break;
      }

      swaps.emplace_back(*unhappy);
      curr.swap(unhappy->first, unhappy->second);
    }

    assert(curr == to);

    return swaps;
  }

  /// Return a pair of SWAP sequences to transform two layouts into each other.
  ///
  /// Inspired by the 4-Approximation algorithm described in arXiv:1602.05150v3,
  /// with the key difference that the goal permutation is not static.
  [[nodiscard]] std::tuple<Layout<QubitIndex>, SmallVector<QubitIndexPair>,
                           SmallVector<QubitIndexPair>>
  converge(const Layout<QubitIndex>& lhs, const Layout<QubitIndex>& rhs,
           const Environment& env) {
    if (lhs == rhs) {
      return {lhs, {}, {}};
    }

    std::array layouts{Layout(lhs), Layout(rhs)};
    std::array graphs{
        TokenSwapGraph(env.target),
        TokenSwapGraph(env.target),
    };
    std::array<SmallVector<QubitIndexPair>, 2> swaps{};

    auto gen = makeMt19937(env.seed);
    std::uniform_int_distribution coin(0, 1);

    while (true) {
      size_t i = 0;
      for (; i < 2; ++i) {
        TokenSwapGraph& f = graphs[i];

        f.construct(layouts[i], layouts[(i + 1) % 2]);

        if (const auto happy = f.findHappySWAPChain()) {
          for (const auto& swap : *happy) {
            swaps[i].emplace_back(swap);
            layouts[i].swap(swap.first, swap.second);
          }
          break;
        }
      }

      // If we exit early from the loop, we've found a happy SWAP chain.
      if (i != 2) {
        continue;
      }

      // Otherwise, we randomly apply an unhappy SWAP to one of the layouts.
      // If there is no happy or unhappy swaps anymore, the final placement of
      // every token is reached.

      i = coin(gen);

      const auto unhappy = graphs[i].findUnhappySWAP();
      if (!unhappy) {
        break;
      }

      swaps[i].emplace_back(*unhappy);
      layouts[i].swap(unhappy->first, unhappy->second);
    }

    assert(layouts[0] == layouts[1]);

    return {layouts[0], std::move(swaps[0]), std::move(swaps[1])};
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
      if (const auto happy = f.findHappySWAPChain()) {
        for (const auto& swap : *happy) {
          curr.swap(swap.first, swap.second);
        }
      }
    };
    llvm::for_each(children.drop_front(), merge);
    llvm::for_each(llvm::reverse(children.drop_back()), merge);
    return curr;
  }

  /// Consecutive layers of the same pair contribute one interaction.
  struct Lookahead {
    Window window;
    Window previous;
    Window current;

    bool add(QubitIndex a, QubitIndex b, size_t limit) {
      const auto& pair = current.emplace_back(std::minmax(a, b));
      if (is_contained(previous, pair)) {
        return false;
      }
      window.push_back(pair);
      return window.size() - 1 == limit;
    }

    void nextLayer() {
      previous.swap(current);
      current.clear();
    }
  };

  /// Collect a routing lookahead window of up to `1 + nlookahead` ready
  /// two-qubit gates, while skipping qubit-pair blocks.
  template <WireDirection Direction>
  Window getWindow(Wires wires, const Layout<QubitIndex>& layout,
                   const Boundary<Direction>& boundary) {
    Lookahead lookahead;

    walkProgramGraph<Direction>(
        MutableArrayRef(wires.data(), wires.size()),
        [&](const Frontier& frontier, SmallVectorImpl<Operation*>& released) {
          for (const auto& [op, indices] : frontier) {
            if (indices.size() == 1 &&
                (boundary.operation() == nullptr ||
                 precedes<Direction>(op, boundary.operation()))) {
              released.emplace_back(op);
            }
          }

          if (released.empty()) {
            for (const auto& [op, indices] : frontier) {
              if (boundary.operation() != nullptr &&
                  !precedes<Direction>(op, boundary.operation())) {
                continue;
              }
              if (!isa<BarrierOp>(op) && isa<UnitaryOpInterface>(op) &&
                  lookahead.add(layout.getProgramIndex(indices[0]),
                                layout.getProgramIndex(indices[1]),
                                nlookahead)) {
                return WalkResult::interrupt();
              }
              released.emplace_back(op);
            }

            lookahead.nextLayer();
          }

          return WalkResult::advance();
        });

    return std::move(lookahead.window);
  }

  /// Update the layout and any physical wire cursors together.
  template <RoutingMode Mode>
  static void insertSWAPs(ArrayRef<QubitIndexPair> swaps, RoutingState& state,
                          Statistics& stats, IRRewriter* rewriter) {
    for (const auto& [a, b] : swaps) {
      if (state.costs) {
        state.costs->appendSwap(a, b);
      }

      if constexpr (Mode == RoutingMode::Hot) {
        auto in0 = std::prev(state.wires[a]).qubit();
        auto in1 = std::prev(state.wires[b]).qubit();
        rewriter->setInsertionPointAfterValue(in0);
        auto swap = SWAPOp::create(*rewriter, in0.getLoc(), in0, in1);
        rewriter->replaceAllUsesExcept(in0, swap.getQubit1Out(), swap);
        rewriter->replaceAllUsesExcept(in1, swap.getQubit0Out(), swap);
        state.wires[a] = std::next(WireIterator(swap.getQubit0Out()));
        state.wires[b] = std::next(WireIterator(swap.getQubit1Out()));
      } else if (!state.wires.empty()) {
        std::swap(state.wires[a], state.wires[b]);
      }

      state.layout.swap(a, b);
    }

    stats.nswaps += swaps.size();
  }

  /// Find measurements required by logical quantum work before placement.
  ///
  /// Placement preserves measurement identities and inserts physical routing
  /// before pending operations, so both routing modes use this immutable set.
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

  /// Advance past executable gates and return the first ready composite.
  ///
  /// Leave wires at non-executable gates, composites, terminal measurements, or
  /// sink-like operations. Backward traversal can exhaust block arguments.
  template <WireDirection Direction>
  std::optional<CompositeUnitary> advance(RoutingState& state,
                                          const Boundary<Direction>& boundary,
                                          const Environment& env) {
    auto& wires = state.wires;
    std::optional<CompositeUnitary> composite;
    // The wire traversal does not follow classical dependencies. Defer a
    // composite until earlier routing work is complete, but let independent
    // composites pass terminal wires. Reverse block order for backward routing.

    const auto defer = [&](Operation* candidate) {
      return any_of(wires, [&](WireIterator& it) {
        if (it == std::default_sentinel) {
          return false;
        }

        Operation* op = it.operation();
        if (op == nullptr || op == candidate) {
          return false;
        }

        // A wire at its traversal boundary has no pending routing work.
        if (std::next(it, WireTraversalTraits<Direction>::stride()) ==
            std::default_sentinel) {
          return false;
        }
        if constexpr (Direction == WireDirection::Forward) {
          if (auto measurement = dyn_cast<MeasureOp>(op);
              measurement && !env.routingMeasurements.contains(measurement)) {
            return false;
          }
          return op->isBeforeInBlock(candidate);
        }

        return candidate->isBeforeInBlock(op);
      });
    };

    // Keep the earliest ready region in block order. Hot placement threads
    // every wire through it, so later regions must wait for its exit layout.

    size_t blocked = 0;
    walkProgramGraph<Direction>(wires, [&](const Frontier& frontier,
                                           SmallVectorImpl<Operation*>&
                                               released) {
      for (const auto& [op, indices] :
           frontier.getArrayRef().drop_front(blocked)) {
        if (boundary.operation() != nullptr &&
            precedes<Direction>(boundary.operation(), op)) {
          continue;
        }

        const auto release =
            TypeSwitch<Operation*, bool>(op)
                .Case([](BarrierOp) { return true; })
                .Case([&](UnitaryOpInterface) {
                  if (indices.size() == 1) {
                    return true;
                  }
                  return env.target.areAdjacent(indices[0], indices[1]);
                })
                .template Case<ResetOp, DelayOp>([](auto) { return true; })
                .Case([&](MeasureOp m) {
                  if (Direction == WireDirection::Backward) {
                    return true;
                  }
                  return env.routingMeasurements.contains(m);
                })
                .template Case<AllocOp, StaticOp, qtensor::ExtractOp>(
                    [](auto) { return Direction == WireDirection::Forward; })
                .template Case<SinkOp, qtensor::InsertOp, YieldOp, scf::YieldOp,
                               scf::ConditionOp>(
                    [](auto) { return Direction == WireDirection::Backward; })
                .template Case<IfOp, IndexSwitchOp, scf::ForOp, scf::WhileOp>(
                    [&](auto cf) {
                      if (!defer(cf) &&
                          (!composite ||
                           precedes<Direction>(op, composite->op))) {
                        composite.emplace(op, indices);
                      }
                      return false;
                    })
                .Default([&](auto) { return false; });

        if (release) {
          released.emplace_back(op);

          if (state.costs) {
            SmallVector<size_t, 2> vertices(indices.begin(), indices.end());
            // Frontier indices are in traversal order, not operand order.
            if (auto gate = dyn_cast<UnitaryOpInterface>(op);
                gate && gate.isTwoQubit() &&
                wires[indices[0]].qubit() != gate.getOutputQubit(0)) {
              std::swap(vertices[0], vertices[1]);
            }
            state.costs->append(op, vertices);
          }
        }
      }

      if (released.empty()) {
        return WalkResult::interrupt();
      }

      // Blocked gates stay at the front until routing changes the layout.
      // A region can become executable when another wire advances.
      if (boundary.operation() == nullptr) {
        blocked = frontier.size() - released.size();
      }
      return WalkResult::advance();
    });

    return composite;
  }

  /// Extends the composite unitary's operation to cover all target qubits by
  /// adding operands for sites outside the composite.
  ///
  /// Keeps the parent cursors at the corresponding physical results.
  void place(CompositeUnitary& composite, RoutingState& parent,
             IRRewriter& rewriter) {
    SmallVector<Value> addons;
    SmallVector<unsigned> resultNumbers(parent.wires.size());

    for (size_t site = 0; site < parent.wires.size(); ++site) {
      WireIterator it(parent.wires[site]);
      if (it.operation() == composite.op) {
        resultNumbers[site] = cast<OpResult>(it.qubit()).getResultNumber();
      } else {
        resultNumbers[site] = composite.op->getNumResults() + addons.size();

        // Thread the value before the next pending operation through the
        // region. Particularly, terminal measurements must remain after the
        // region.

        --it;
        while (it.operation() != nullptr &&
               !it.operation()->isBeforeInBlock(composite.op)) {
          --it;
        }

        addons.push_back(it.qubit());
      }
    }

    composite.op =
        TypeSwitch<Operation*, Operation*>(composite.op)
            .Case<scf::ForOp, scf::WhileOp, IfOp, IndexSwitchOp>(
                [&](auto op) { return extend(op, addons, rewriter); });
    composite.indices = to_vector(llvm::seq(parent.wires.size()));

    for (auto [site, result] : enumerate(resultNumbers)) {
      parent.wires[site] = WireIterator(composite.op->getResult(result));
    }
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
        value = std::prev(bundle.wires[perm[qubitIndex++]]).qubit();
      }
    }
    assert(qubitIndex == perm.size());
    return realigned;
  }

  /// Destination of each physical slot after a layout change.
  static SmallVector<QubitIndex> sitePermutation(const Layout<QubitIndex>& from,
                                                 const Layout<QubitIndex>& to) {
    SmallVector<QubitIndex> permutation(from.nHardwareQubits());
    for (size_t site = 0; site < permutation.size(); ++site) {
      permutation[site] = to.getHardwareIndex(from.getProgramIndex(site));
    }
    return permutation;
  }

  static void permuteWires(SmallVectorImpl<WireIterator>& wires,
                           ArrayRef<QubitIndex> permutation) {
    Wires reordered(wires.size());
    for (size_t site = 0; site < wires.size(); ++site) {
      reordered[permutation[site]] = wires[site];
    }
    wires = std::move(reordered);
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

  /// Place the region arguments, route each body, reconcile layouts, then
  /// publish the physical result order to the parent.
  template <WireDirection Direction, RoutingMode Mode>
  Statistics routeComposite(CompositeUnitary& composite, RoutingState& parent,
                            Arena& arena, const Environment& env,
                            IRRewriter* rewriter) {
    // Placement can replace the region owner and its blocks. It moves the
    // recorded operations and appends any additional workspace arguments.
    ArrayRef<Streams> bodies;
    if (auto it = env.bodies.find(composite.op); it != env.bodies.end()) {
      bodies = it->second;
    }
    if constexpr (Mode == RoutingMode::Hot) {
      place(composite, parent, *rewriter);
    }
    const auto& [op, indices] = composite;
    if (parent.costs) {
      parent.costs->flush();
    }

    SmallVector<QubitIndex> resultSites(op->getNumResults());
    for (size_t site : indices) {
      resultSites[cast<OpResult>(parent.wires[site].qubit())
                      .getResultNumber()] = site;
    }

    SmallVector<QubitIndex> sites;
    for (auto result : op->getResults()) {
      if (isa<QubitType>(result.getType())) {
        sites.push_back(resultSites[result.getResultNumber()]);
      }
    }
    assert(sites.size() == indices.size());

    Statistics totalStats;

    // RoutingState exceeds LLVM's size limit for default inline capacity.
    SmallVector<RoutingState, 0> children;
    children.reserve(op->getNumRegions());
    SmallVector<QubitIndex> program;

    for (auto [index, region] : enumerate(op->getRegions())) {
      const auto* body =
          bodies.empty() || bodies[index].empty() ? nullptr : &bodies[index];
      const bool after = isa<scf::WhileOp>(op) && index == 1;
      // The exit of the before region places the after region and loop results.
      auto& child = children.emplace_back(
          Wires{}, after ? children.front().layout : parent.layout, env);
      if (Mode == RoutingMode::Hot || !body) {
        child.wires.resize(env.target.numSites());
        auto roots =
            getQubitValues(Direction == WireDirection::Forward
                               ? ValueRange(region.front().getArguments())
                               : getYieldedValues(region.front()));
        for (auto [site, root] : zip_equal(sites, roots)) {
          child.wires[site] = WireIterator(root);
        }
        if (after) {
          const auto permutation = sitePermutation(parent.layout, child.layout);
          if constexpr (Mode == RoutingMode::Hot) {
            realignQubitUses(region.front().getArguments(), sites, permutation,
                             *rewriter);
          } else {
            permuteWires(child.wires, permutation);
          }
        }
      }

      if (body) {
        // Original arguments name the same program qubits in every region,
        // even when the after region starts in a different layout.
        if (program.empty()) {
          for (auto site : ArrayRef(sites).take_front(body->size())) {
            program.push_back(parent.layout.getProgramIndex(site));
          }
        }
        totalStats.merge(routeStreams<Direction, Mode>(
            child, arena, env, rewriter, *body, program));
      } else {
        totalStats.merge(route<Direction, Mode>(region.front(), child, arena,
                                                env, rewriter));
      }
    }

    Layout<QubitIndex> exit =
        TypeSwitch<Operation*, Layout<QubitIndex>>(op)
            .Case([&](scf::ForOp) {
              insertSWAPs<Mode>(restore(children[0].layout, parent.layout, env),
                                children[0], totalStats, rewriter);
              return parent.layout;
            })
            .Case([&](scf::WhileOp) {
              insertSWAPs<Mode>(restore(children[1].layout, parent.layout, env),
                                children[1], totalStats, rewriter);
              return children[0].layout;
            })
            .Case([&](IfOp) {
              const auto [layout, first, second] =
                  converge(children[0].layout, children[1].layout, env);
              insertSWAPs<Mode>(first, children[0], totalStats, rewriter);
              insertSWAPs<Mode>(second, children[1], totalStats, rewriter);
              return layout;
            })
            .Case([&](IndexSwitchOp) {
              auto layout = driveby(children, env);
              for (auto& child : children) {
                insertSWAPs<Mode>(restore(child.layout, layout, env), child,
                                  totalStats, rewriter);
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

    const auto permutation = sitePermutation(parent.layout, exit);
    if constexpr (Mode == RoutingMode::Hot) {
      realignQubitUses(op->getResults(), sites, permutation, *rewriter);
    } else {
      permuteWires(parent.wires, permutation);
    }
    parent.layout = std::move(exit);
    return totalStats;
  }

  /// Traverse recorded wires for routing and lookahead.
  ///
  /// Arrival order matters only to lookahead. Real routing can advance
  /// independent gates in any order before the next SWAP search.
  struct Traversal {
    explicit Traversal(ArrayRef<QubitIndex> program) : program(program) {}

    // Region records use argument order. Entry wires already use program order.
    ArrayRef<QubitIndex> program;

    [[nodiscard]] QubitIndex label(QubitIndex wire) const {
      return program.empty() ? wire : program[wire];
    }

    SmallVector<const Step*> positions;
    // pending[q] names the partner that q is waiting for.
    SmallVector<QubitIndex> pending;
    SmallVector<QubitIndex> active;
    SmallVector<QubitIndex> next;
    // Routing waits for a SWAP. Lookahead waits for a complete layer.
    SmallVector<QubitIndex> deferred;
    DenseMap<Operation*, SmallVector<QubitIndex>> barriers;
    Lookahead lookahead;

    /// Resume at the blocked pairs in physical site order.
    void preview(const Traversal& live, const Layout<QubitIndex>& layout) {
      positions = live.positions;
      pending = live.pending;
      active = live.deferred;
      const auto site = [&](QubitIndex q) {
        return layout.getHardwareIndex(label(q));
      };
      std::ranges::sort(active, {}, site);
      barriers = live.barriers;
      for (auto& [op, wires] : barriers) {
        std::ranges::sort(wires, {}, site);
      }
      deferred.clear();
      lookahead.window.clear();
      lookahead.previous.clear();
      lookahead.current.clear();
    }

    template <WireDirection Direction, RoutingMode Mode>
    void walk(RoutingState& state, const Environment& env, size_t limit) {
      constexpr auto stride = WireTraversalTraits<Direction>::stride();
      const auto& layout = state.layout;

      const auto release = [&](QubitIndex q) {
        if constexpr (Mode == RoutingMode::Hot) {
          ++state.wires[layout.getHardwareIndex(label(q))];
        }
        positions[q] += stride;
        if (positions[q]->op) {
          next.push_back(q);
        }
      };
      while (!active.empty()) {
        next.clear();
        for (const auto q : active) {
          const auto& [op, other, first, single] = *positions[q];
          const size_t site = layout.getHardwareIndex(label(q));
          if (other == q) {
            if constexpr (Mode != RoutingMode::Lookahead) {
              if (Direction == WireDirection::Forward && isa<MeasureOp>(op) &&
                  !env.routingMeasurements.contains(op)) {
                continue;
              }
              if (state.costs) {
                if (single) {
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
                llvm::append_range(deferred, wires);
              } else {
                if (state.costs) {
                  state.costs->append(
                      op, llvm::map_to_vector(wires, [&](auto wire) -> size_t {
                        return layout.getHardwareIndex(label(wire));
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
              if (lookahead.add(label(q), label(other), limit)) {
                return;
              }
              deferred.push_back(other);
              deferred.push_back(q);
            } else {
              const size_t partner = layout.getHardwareIndex(label(other));
              if (!env.target.areAdjacent(site, partner)) {
                // A fresh lookahead encounters the later site second.
                const auto a = site < partner ? q : other;
                const auto b = site < partner ? other : q;
                pending[a] = b;
                pending[b] = Step::NO_PARTNER;
                deferred.push_back(b);
                continue;
              }
              if (state.costs) {
                state.costs->append(op, first ? std::array{site, partner}
                                              : std::array{partner, site});
              }
              release(other);
              release(q);
            }
            pending[other] = Step::NO_PARTNER;
          }
        }
        if constexpr (Mode == RoutingMode::Lookahead) {
          // Release a layer only after draining all single-qubit gates.
          if (next.empty()) {
            for (const auto q : deferred) {
              release(q);
            }
            deferred.clear();
            lookahead.nextLayer();
          }
        }
        active.swap(next);
      }
    }
  };

  template <WireDirection Direction, RoutingMode Mode>
  Statistics routeStreams(RoutingState& state, Arena& arena,
                          const Environment& env, IRRewriter* rewriter,
                          const Streams& streams,
                          ArrayRef<QubitIndex> program = {}) {
    if (state.costs) {
      state.costs->reset(Direction);
    }
    Statistics stats;
    size_t batch = 0;
    Traversal live(program);
    Traversal ahead(program);
    live.pending.assign(streams.size(), Step::NO_PARTNER);
    for (auto [q, stream] : enumerate(streams)) {
      const auto* step = Direction == WireDirection::Forward
                             ? &stream[1]
                             : &stream[stream.size() - 2];
      live.positions.push_back(step);
      if (step->op) {
        live.active.push_back(q);
      }
    }
    if constexpr (Mode == RoutingMode::Hot) {
      for (auto& wire : state.wires) {
        ++wire;
      }
    }
    while (true) {
      live.walk<Direction, Mode>(state, env, nlookahead);
      if (live.deferred.empty()) {
        break;
      }
      auto& path = state.route;
      if (Mode == RoutingMode::Hot && !path.ends.empty()) {
        assert(batch < path.ends.size());
        const auto end = path.ends[batch++];
        const auto swaps =
            ArrayRef(path.swaps).slice(stats.nswaps, end - stats.nswaps);
        insertSWAPs<Mode>(swaps, state, stats, rewriter);
      } else {
        ahead.preview(live, state.layout);
        const size_t extra = live.deferred.size() - 1;
        size_t limit = nlookahead;
        if (state.focus == Focus::Layer) {
          limit = extra + std::min<size_t>(limit, env.numProgramQubits - extra);
        } else if (state.extended && state.focus == Focus::Window) {
          limit = env.numProgramQubits;
        }
        ahead.walk<Direction, RoutingMode::Lookahead>(state, env, limit);
        const ArrayRef<QubitIndexPair> window = ahead.lookahead.window;
        Window swaps;
        if (state.focus != Focus::Pair) {
          const auto ready = std::min(window.size(), live.deferred.size());
          swaps =
              routeLayer(window, ready, state.layout, env.target, nlookahead);
        }
        if (swaps.empty()) {
          const auto size = 1 + std::min<size_t>(window.size() - 1, nlookahead);
          swaps = search(window.take_front(size), state, arena, env);
        }
        insertSWAPs<Mode>(swaps, state, stats, rewriter);
        if constexpr (Direction == WireDirection::Forward &&
                      Mode == RoutingMode::Cold) {
          llvm::append_range(path.swaps, swaps);
          path.ends.push_back(path.swaps.size());
        }
      }
      live.active.swap(live.deferred);
    }
    assert((Mode != RoutingMode::Hot || batch == state.route.ends.size()) &&
           "the entire winning route must be replayed");
    if constexpr (Direction == WireDirection::Forward) {
      if (state.costs) {
        for (auto [q, step] : enumerate(live.positions)) {
          const size_t site = state.layout.getHardwareIndex(live.label(q));
          while (step->op) {
            assert(isa<MeasureOp>(step->op));
            state.costs->append(step->op, {site});
            ++step;
          }
        }
      }
    }
    return stats;
  }

  /// Advance executable operations, route ready regions, or search for SWAPs
  /// that release the next interaction.
  ///
  /// Finish terminal measurements last.
  template <WireDirection Direction, RoutingMode Mode = RoutingMode::Cold>
    requires(Mode != RoutingMode::Hot || Direction == WireDirection::Forward)
  Statistics route(Block& block, RoutingState& state, Arena& arena,
                   const Environment& env, IRRewriter* rewriter = nullptr) {
    if (!env.streams.empty()) {
      return routeStreams<Direction, Mode>(state, arena, env, rewriter,
                                           env.streams);
    }
    if (state.costs) {
      state.costs->reset(Direction);
    }
    Statistics stats;
    Boundary<Direction> boundary(block);

    while (true) {
      auto composite = advance<Direction>(state, boundary, env);
      if (composite) {
        assert(composite->op == boundary.operation());
        boundary.advance();

        stats.merge(routeComposite<Direction, Mode>(*composite, state, arena,
                                                    env, rewriter));

        for (auto& wire : state.wires) {
          if (wire != std::default_sentinel &&
              wire.operation() == composite->op) {
            std::ranges::advance(wire,
                                 WireTraversalTraits<Direction>::stride());
          }
        }
      } else {
        const auto window =
            getWindow<Direction>(state.wires, state.layout, boundary);
        if (window.empty()) {
          break;
        }

        const auto swaps = search(window, state, arena, env);
        insertSWAPs<Mode>(swaps, state, stats, rewriter);
      }
    }

    if constexpr (Direction == WireDirection::Forward) {
      for (auto [site, wire] : enumerate(state.wires)) {
        while (wire != std::default_sentinel &&
               isa_and_nonnull<MeasureOp>(wire.operation())) {
          if (state.costs) {
            const std::array vertex{site};
            state.costs->append(wire.operation(), vertex);
          }
          ++wire;
        }
      }
    }

    return stats;
  }
};

} // namespace

std::unique_ptr<Pass>
createMappingPass(const MappingPassOptions& options,
                  std::optional<RouteEstimate>& estimate) {
  return std::make_unique<MappingPass>(options, &estimate);
}
} // namespace mlir::qco
