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
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/Support/MathExtras.h"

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
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <tuple>
#include <utility>
#include <vector>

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

/// Build a branch or while loop with space for the extra wires.
static Operation* createExtendedControlFlow(Operation* op, ValueRange addons,
                                            RewriterBase& rewriter) {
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
    return IfOp::create(rewriter, loc, branch.getClassicalResults().getTypes(),
                        types, branch.getCondition(), inputs);
  }
  auto branch = cast<IndexSwitchOp>(op);
  return IndexSwitchOp::create(
      rewriter, loc, branch.getClassicalResults().getTypes(), types,
      branch.getArg(), branch.getCases(), inputs, branch.getNumCases());
}

Operation* extendControlFlow(Operation* op, ValueRange addons,
                             RewriterBase& rewriter) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);

  Operation* replacement = nullptr;
  if (auto forOp = dyn_cast<scf::ForOp>(op)) {
    auto loop = forOp.replaceWithAdditionalIterOperands(rewriter, addons, true);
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
    // Borrow the target's hop counts once placement or scoring needs them.
    ArrayRef<uint32_t> hops;
    SmallVector<ArrayRef<size_t>, 0> neighbors;
    Streams streams;
    BlockPlan plan;
    std::deque<Matrix2x2> singles;

    // Spare sites do not distinguish two placements of the program.
    [[nodiscard]] ArrayRef<QubitIndex> sites(const Trial& trial) const {
      return trial.layout.getProgramToHardware().take_front(numProgramQubits);
    }

    [[nodiscard]] bool areAdjacent(size_t a, size_t b) const {
      return hops.empty() ? llvm::is_contained(neighbors[a], b)
                          : hops[a * neighbors.size() + b] == 1;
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
    explicit DistanceMatrix(const CompilerTarget& target)
        : distances_(target.distanceMatrix()), size_(target.numSites()) {}
    explicit DistanceMatrix(const Environment& env)
        : distances_(env.hops.empty() ? env.target.distanceMatrix() : env.hops),
          size_(env.neighbors.size()) {}

    [[nodiscard]] size_t operator()(size_t source, size_t target) const {
      return distances_[source * size_ + target];
    }

  private:
    ArrayRef<uint32_t> distances_;
    size_t size_;
  };

  // Route the leading pair, a complete ready layer, or just the pairs in
  // a fixed window.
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
    // Sibling regions and successive routing rounds reuse the same buffers.
    std::vector<RoutingState> children;
  };

  // Tokens are named by their sites at the start of this search.
  struct Contact {
    QubitIndex partner;
    double weight;
    const Contact* next;
  };

  struct Label {
    static constexpr double INF = std::numeric_limits<double>::infinity();
    double left = INF;
    double right = INF;
    QubitIndex before = 0;
    QubitIndex after = 0;
    const Contact* first = nullptr;
    double layer = 1;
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

    /// Resume at the blocked pairs in arrival order. In the extended
    /// pair trial, also explore the other end of the ready list.
    template <WireDirection Direction>
    void preview(const Traversal& live, RoutingState& state,
                 const Environment& env, size_t limit) {
      lookahead.window.clear();
      active = live.deferred;
      if (state.extended && state.focus == Focus::Pair) {
        std::ranges::reverse(active);
      }
      if (active.size() > limit) {
        for (const auto q : ArrayRef(active).take_front(limit + 1)) {
          lookahead.window.emplace_back(
              std::minmax(q, live.positions[q]->other));
        }
        return;
      }
      positions = live.positions;
      pending = live.pending;
      barriers = live.barriers;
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
                deferred.push_back(q);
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

  /// Search storage shared across regions in one routing trial.
  struct Arena {
    Traversal live;
    Traversal ahead;
    SmallVector<std::array<Contact, 2>> contacts;

    // A single cursor replays searches in traversal order. Branch convergence
    // and loop restoration use the resulting layouts and add to the count.
    Route& route;
    // Cold scoring can consume a preplanned route. Never replay batches
    // appended by the search in this arena.
    const size_t replayBatches;
    size_t batch = 0;
    size_t swaps = 0;

    SmallVector<Label> labels;
    SmallVector<QubitIndex> order;
    explicit Arena(Route& route)
        : route(route), replayBatches(route.ends.size()) {}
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
    if (!std::isfinite(alpha.getValue()) || alpha <= 0 ||
        !(lambda >= 0 && lambda <= 1) || ntrials == 0) {
      moduleOp.emitError("mapping requires finite alpha > 0, lambda in [0, 1], "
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
        .neighbors = llvm::map_to_vector<0>(
            llvm::seq(target.numSites()),
            [&](size_t site) { return target.explicitNeighbours(site); }),
    };
    SmallVector<Trial, 0> runners;
    auto selected = generateLayout(func, *computation, env, runners);
    if (failed(selected)) {
      return signalPassFailure();
    }
    auto& winner = *selected;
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
      Arena arena(chosen);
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
    SmallVector<QubitIndexPair, 0> contacts;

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
          contacts.emplace_back(a, b);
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
    Trial primary;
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

  /// Embed the sequence of interactions on a bipartite target.
  ///
  /// Build edges between positions instead of qubits. When a new edge
  /// would close a triangle, exchange two occupants on an existing edge.
  /// The requested pair then fits the other edge of the triangle.
  static std::optional<Trial>
  embedTrajectory(const Environment& env, Recorder& program, size_t& budget) {
    auto occupants = Layout<QubitIndex>::identity(env.numProgramQubits);
    InteractionGraph graph(env.numProgramQubits);
    Route path;
    const auto edge = [&](size_t a, size_t b) {
      return std::ranges::find(graph[a], b, &Interaction::neighbor);
    };
    // Count the change in distinct future partners at a if b moves there.
    const auto gain = [&](size_t a, size_t b) {
      const auto x = occupants.getProgramIndex(a);
      const auto y = occupants.getProgramIndex(b);
      int score = 0;
      for (const auto& link : graph[a]) {
        if (link.neighbor == b) {
          continue;
        }
        const auto z = occupants.getProgramIndex(link.neighbor);
        score += (program.weights.lookup(std::minmax(y, z)) != 0) -
                 (program.weights.lookup(std::minmax(x, z)) != 0);
      }
      return score;
    };
    for (const auto [i, pair] : llvm::enumerate(program.contacts)) {
      const auto [u, v] = pair;
      auto [a, b] = occupants.getHardwareIndices(u, v);
      // Placement copied the frequencies. Use the remaining counts here.
      auto& remaining = program.weights[std::minmax(u, v)];
      if (remaining > 0) {
        --remaining;
      }
      if (edge(a, b) == graph[a].end()) {
        // Prefer the exchange that covers more future pairs. Break ties
        // by moving along the edge used less recently.
        std::optional<QubitIndexPair> cross;
        std::pair<int, size_t> best;
        for (const auto& [c, last] : graph[a]) {
          const auto* other = edge(b, c);
          if (other == graph[b].end()) {
            continue;
          }
          for (const auto site : {a, b}) {
            const auto time = site == a ? last : other->weight;
            const std::pair rank{-gain(site, c) - gain(c, site), time};
            if (!cross || rank < best) {
              best = rank;
              cross.emplace(site, c);
            }
          }
        }
        if (cross) {
          path.swaps.push_back(*cross);
          occupants.swap(cross->first, cross->second);
          std::tie(a, b) = occupants.getHardwareIndices(u, v);
        } else {
          if (graph[a].size() >= env.target.maxDegree() ||
              graph[b].size() >= env.target.maxDegree()) {
            return std::nullopt;
          }
          graph[a].emplace_back(b, 0);
          graph[b].emplace_back(a, 0);
        }
      }
      edge(a, b)->weight = edge(b, a)->weight = i + 1;
    }
    if (path.swaps.empty()) {
      return std::nullopt;
    }
    const auto sites = findTopologyLayout(graph, env.target, budget);
    if (!sites) {
      return std::nullopt;
    }
    SmallVector<QubitIndex> mapping(sites->begin(), sites->end());
    for (auto& [a, b] : path.swaps) {
      std::tie(a, b) = std::minmax(mapping[a], mapping[b]);
    }
    return Trial{
        Layout<QubitIndex>::fromMapping(mapping),
        false,
        std::nullopt,
        std::move(path),
    };
  }

  /// Share the placement budget across exact and partial embeddings.
  [[nodiscard]] static std::optional<Trial>
  embedInteractions(const Environment& env, const InteractionGraph& graph,
                    Recorder& recorder, size_t cutoff, size_t maxOmitted,
                    SmallVectorImpl<size_t>& partial, ParityFan* fan) {
    const auto& target = env.target;
    constexpr size_t budget = 100'000;
    const size_t reserved = cutoff == 0 ? 0 : budget / 2;
    size_t remaining = budget - reserved;
    // A bipartite target cannot contain an odd cycle.
    const auto neighbors = [&](size_t wire) {
      return graph[wire] | std::views::transform(&Interaction::neighbor);
    };
    const bool oddCycle = !isBipartite(graph.size(), neighbors) &&
                          isBipartite(target.numSites(), [&](size_t site) {
                            return env.neighbors[site];
                          });
    if (oddCycle && maxOmitted != 0 && !env.plan.hasControlFlow()) {
      if (auto solution = embedTrajectory(env, recorder, remaining)) {
        return solution;
      }
    }
    // The solver can also place a single odd cycle with one missing edge.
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
  FailureOr<InteractionGraph> prepareRouting(func::FuncOp func,
                                             const Computation& program,
                                             Environment& env,
                                             SmallVectorImpl<Trial>& trials) {
    const auto& wires = program.wires;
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
        .contacts{},
    };
    DenseMap<Value, QubitIndex> labels;
    for (auto [q, root] : llvm::enumerate(wires)) {
      labels[root] = q;
    }
    if (failed(recorder.record(func.front(), env.plan, std::move(labels), 1))) {
      return failure();
    }

    auto [primary, alternative, rankAdjacent, graph] =
        generateInitialLayouts(env, recorder);
    if (ntrials == 1 || (primary.adjacent && !rankAdjacent)) {
      trials.push_back(std::move(primary));
      return std::move(graph);
    }
    // Reserve trial storage before borrowing the layout permutations.
    trials.reserve(ntrials);
    DenseMap<ArrayRef<QubitIndex>, Trial*> starts;
    const auto addStart = [&](Trial start) {
      auto& trial = trials.emplace_back(std::move(start));
      const auto [it, inserted] = starts.try_emplace(env.sites(trial), &trial);
      if (!inserted) {
        // A planned route can improve an existing start.
        if (!trial.route.swaps.empty()) {
          it->second->route = std::move(trial.route);
        }
        trials.pop_back();
      }
    };
    addStart(std::move(primary));
    addStart({identityLayout(program, env, recorder.contacts)});
    if (alternative && ntrials >= 3) {
      addStart(std::move(*alternative));
    }
    auto rng = makeMt19937(env.seed);
    for (size_t i = std::max<size_t>(2, trials.size()); i < ntrials; ++i) {
      addStart({Layout<QubitIndex>::random(env.target.numSites(), rng())});
    }
    return std::move(graph);
  }

  /// Generate at most two structured starts for the routing trials.
  [[nodiscard]] InitialLayouts generateInitialLayouts(Environment& env,
                                                      Recorder& recorder) {
    const auto& weights = recorder.weights;
    bool rankAdjacent = env.canScoreNative() && !recorder.canSkipRanking;

    // Physical links need not support any two-qubit operation. In that
    // case even an adjacent layout needs to be checked by the embedding.
    const bool allLinks = env.target.interactionCouplings().size() ==
                          env.target.couplings().size();
    if (allLinks && llvm::all_of(weights, [&](const auto& interaction) {
          const auto [a, b] = interaction.first;
          return env.areAdjacent(a, b);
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
        env, neighbours, recorder, lightWeight <= maxOmitted ? minimum : 0,
        maxOmitted, partial, native ? &fan : nullptr);
    if (alternative && !fan.tree.empty()) {
      fan.rewrite();
      return {std::move(*alternative), std::nullopt, false, {}};
    }
    // A greedy start can beat a non-identity embedding on a native cost tie.
    rankAdjacent |= recorder.requiresIdentity;
    if (alternative && alternative->adjacent &&
        (!rankAdjacent || ntrials < 3)) {
      return {std::move(*alternative), std::nullopt, rankAdjacent, {}};
    }

    env.hops = env.target.distanceMatrix();
    const DistanceMatrix distances(env);
    SmallVector<std::pair<size_t, size_t>> siteRank;
    siteRank.reserve(nhardware);
    // Break ties within the smallest neighborhood that fits the program.
    // Repeated interactions can take the route farther from its start.
    const size_t extra = totalWeight / std::max(nhardware, nprogram * nprogram);
    const auto last = std::max<size_t>(1, nprogram) - 1;
    SmallVector<uint32_t> row;
    for (size_t hw = 0; hw < nhardware; ++hw) {
      row.assign(env.hops.slice(hw * nhardware, nhardware));
      std::ranges::nth_element(row, row.begin() + last);
      const size_t limit = row[last] + 1 + extra;
      size_t centrality = 0;
      for (const auto distance : row) {
        centrality += std::min<size_t>(distance, limit);
      }
      siteRank.emplace_back(centrality, nhardware - env.neighbors[hw].size());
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

    // Assign the remaining positions to ancillas.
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

  // Wires follow extraction order. A partially routed input may already
  // have placed neighbors next to one another in register order.
  static Layout<QubitIndex> identityLayout(const Computation& program,
                                           const Environment& env,
                                           ArrayRef<QubitIndexPair> contacts) {
    auto identity = Layout<QubitIndex>::identity(env.target.numSites());
    if (program.tensorAllocations.empty()) {
      return identity;
    }
    auto ordered = identity;
    size_t wire = program.scalarAllocations.size();
    size_t base = wire;
    for (const auto& tensor : program.tensorAllocations) {
      auto alloc = tensor.allocation;
      const auto size = getConstantIntValue(alloc.getSize());
      if (!size || *size < 0 ||
          std::cmp_greater(*size, ordered.size() - base)) {
        return identity;
      }
      for (auto* op : tensor.operations) {
        auto extract = dyn_cast<ExtractOp>(op);
        if (!extract) {
          break;
        }
        const auto index = getConstantIntValue(extract.getIndex());
        if (!index || *index < 0 || *index >= *size) {
          return identity;
        }
        const auto site = base + static_cast<size_t>(*index);
        if (ordered.getProgramIndex(site) < wire) {
          return identity;
        }
        ordered.swap(ordered.getHardwareIndex(wire++), site);
      }
      base += static_cast<size_t>(*size);
    }
    if (ordered == identity) {
      return identity;
    }
    int64_t gain = 0;
    for (const auto& [q, r] : contacts) {
      const auto [a, b] = ordered.getHardwareIndices(q, r);
      gain += static_cast<int>(env.areAdjacent(a, b)) -
              static_cast<int>(env.areAdjacent(q, r));
    }
    return gain > 0 ? std::move(ordered) : std::move(identity);
  }

  /// Refine greedy, identity, and random starts with forward/backward routing.
  ///
  /// Score each candidate with a forward traversal, preserving its start
  /// layout.
  FailureOr<Trial> generateLayout(func::FuncOp func, const Computation& program,
                                  Environment& env,
                                  SmallVectorImpl<Trial>& runners) {
    SmallVector<Trial, 0> trials;
    auto graph = prepareRouting(func, program, env, trials);
    if (failed(graph)) {
      return failure();
    }
    // A sole complete embedding needs neither ranking nor SWAP guidance.
    if (trials.size() == 1 && trials.front().adjacent) {
      return std::move(trials.front());
    }
    env.prepareNativeCosts(func, trials.size() > 1 || niterations != 0);
    const auto* planned = llvm::find_if(
        trials, [](const Trial& t) { return !t.route.swaps.empty(); });
    if (trials.size() == 1 && niterations == 0 && planned == trials.end()) {
      return std::move(trials.front());
    }

    if (env.hops.empty()) {
      env.hops = env.target.distanceMatrix();
    }

    const auto refine = [&, this](Trial& t, Focus focus, size_t rounds,
                                  bool extended = false) {
      Route path;
      Arena arena(path);
      RoutingState state({}, t.layout, env);
      state.focus = focus;
      state.extended = extended;
      SmallVector<QubitIndex> previousEnd;
      for (size_t i = 0;; ++i) {
        const auto start = state.layout;
        path.swaps.clear();
        path.ends.clear();

        // Earlier rounds need the final layout even when the score loses.
        if (i == rounds && t.score) {
          state.limit = t.score;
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
        path.swaps.clear();
        path.ends.clear();
        arena.swaps = 0;
        route<WireDirection::Backward>(env.plan, state, arena, env);
        // The backward pass can find a cheaper route to the same endpoint.
        // Forward traversal can release gates earlier. Rescore what we replay.
        if (!path.swaps.empty() && state.score(arena.swaps) < *t.score) {
          std::ranges::reverse(path.swaps);
          Trial reverse{
              state.layout,
              false,
              std::nullopt,
              std::exchange(path, {}),
          };
          scorePlan(reverse, env);
          if (reverse.score < t.score) {
            t = std::move(reverse);
          }
        }
        if (state.layout == start) {
          break;
        }
      }
    };
    const bool refineWinner =
        niterations != 0 && nlookahead != 0 && searchMemoryLimit != 0;
    const auto refineExtended = [&](Trial& trial) {
      const auto start = trial.layout;
      refine(trial, Focus::Pair, niterations, /*extended=*/true);
      if (refineWinner && trial.layout != start) {
        refine(trial, Focus::Window, niterations, /*extended=*/true);
      }
    };
    parallelForEach(&getContext(), trials, [&](Trial& trial) {
      // Give a placement inferred from the whole circuit the longer view.
      if (&trial == planned) {
        scorePlan(trial, env);
        refineExtended(trial);
      } else {
        refine(trial, Focus::Pair, niterations);
      }
    });

    // Prefer the primary layout on ties, then compare the refined placements.
    const auto rank = [&](const Trial& trial) {
      return std::tuple{trial.score, &trial != trials.begin(),
                        env.sites(trial)};
    };
    auto* winner = std::ranges::min_element(trials, {}, rank);
    if (winner->route.swaps.empty() || !refineWinner || trials.size() == 1) {
      return std::move(*winner);
    }

    // Different starts can converge on the same placement.
    Trial* runnerUp = nullptr;
    if (winner != trials.begin()) {
      for (auto& trial : trials) {
        if (env.sites(trial) != env.sites(*winner) &&
            (runnerUp == nullptr || rank(trial) < rank(*runnerUp))) {
          runnerUp = &trial;
        }
      }
    }
    auto best = std::move(*winner);

    const bool wide = env.numProgramQubits > nlookahead;
    const size_t count = (wide ? 4U : 3U) + (graph->empty() ? 0U : 1U);
    runners.assign(env.plan.hasControlFlow() ? 2 * count : count,
                   Trial{best.layout, false, best.score});
    auto windows = MutableArrayRef(runners).drop_front(count);
    std::optional<Trial> line;
    const size_t searches =
        count + 1 + static_cast<size_t>(runnerUp != nullptr);
    parallelFor(&getContext(), 0, searches, [&](size_t i) {
      if (i > count) {
        refine(*runnerUp, Focus::Layer, niterations, /*extended=*/true);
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
        if (winner == planned) {
          refine(trial, Focus::Pair, niterations);
        } else {
          refineExtended(trial);
        }
      } else if (i == 3 && wide) {
        refine(trial, Focus::Window, niterations, /*extended=*/true);
      } else {
        compactLayout(trial.layout, *graph, env.target);
        refine(trial, Focus::Pair, 0);
      }
      // Lookahead stops at region boundaries. Try the fixed window once
      // from each new layout and keep both routes for close native scores.
      if (!windows.empty() && trial.layout != best.layout) {
        windows[i].layout = trial.layout;
        refine(windows[i], Focus::Window, 0);
      }
    });
    if (runnerUp != nullptr) {
      runners.push_back(std::move(*runnerUp));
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
    for (auto [site, neighbors] : llvm::enumerate(env.neighbors)) {
      if (neighbors.size() == 1) {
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

    scorePlan(candidate, env);
    return candidate;
  }

  void scorePlan(Trial& candidate, const Environment& env) {
    // Score the planned transitions with the same traversal as replay.
    // If early adjacency releases the final gates, omit unused transitions.
    auto& path = candidate.route;
    // A plan without search boundaries can release gates after every SWAP.
    if (path.ends.empty()) {
      path.ends.resize_for_overwrite(path.swaps.size());
      std::iota(path.ends.begin(), path.ends.end(), size_t{1});
    }
    Arena arena(path);
    RoutingState state({}, candidate.layout, env);
    route<WireDirection::Forward>(env.plan, state, arena, env);
    if (arena.batch < arena.replayBatches) {
      path.ends.resize(arena.batch);
      path.swaps.resize(arena.swaps);
    }
    path.totalSwaps = arena.swaps;
    candidate.adjacent = arena.swaps == 0;
    candidate.score = state.score(arena.swaps);
  }

  /// Minimize weighted distance after a ready interaction over all shortest
  /// paths and all meeting edges on each path.
  [[nodiscard]] Window search(ArrayRef<QubitIndexPair> pairs, size_t ready,
                              RoutingState& state, Arena& arena,
                              const Environment& env, bool forward) const {
    const auto sites = [&](QubitIndexPair pair) {
      return state.layout.getHardwareIndices(pair.first, pair.second);
    };
    Window swaps;
    constexpr auto perSite = sizeof(Label) + sizeof(QubitIndex);
    const auto bytes = searchMemoryLimit.getValue();
    const auto size = state.layout.size();
    if (size > bytes / perSite ||
        pairs.size() > (bytes - size * perSite) / (2 * sizeof(Contact))) {
      const auto [s, t] = sites(pairs.front());
      const auto path = env.target.shortestPathBetween(s, t);
      for (size_t i = 0; i + 2 < path.size(); ++i) {
        swaps.push_back(std::minmax(path[i], path[i + 1]));
      }
      return swaps;
    }

    auto& labels = arena.labels;
    labels.assign(size, Label{});
    // Resize once so links into the window stay valid for the whole search.
    arena.contacts.resize_for_overwrite(pairs.size());
    const double decay = state.extended ? 0.8F : lambda.getValue();
    for (auto [pair, ends] : llvm::zip_equal(pairs, arena.contacts)) {
      const auto [u, v] = sites(pair);
      auto& a = labels[u];
      auto& b = labels[v];
      // Independent interactions on the same layer have equal weight.
      double weight = 1;
      if (state.focus == Focus::Pair) {
        weight = std::min(a.layer, b.layer);
        a.layer = b.layer = weight * decay;
      } else if (state.extended) {
        const auto layer = std::max(a.layer, b.layer);
        weight = 1 / layer;
        a.layer = b.layer = layer + 1;
      }
      ends[0] = {
          .partner = v,
          .weight = weight,
          .next = std::exchange(a.first, &ends[0]),
      };
      ends[1] = {
          .partner = u,
          .weight = weight,
          .next = std::exchange(b.first, &ends[1]),
      };
    }

    const DistanceMatrix distance(env);
    const auto price = env.nativeSwapCost.value_or(1);
    const auto scale = static_cast<double>(price);
    // The longer forward pair search gives double weight to fusion.
    const auto credit =
        static_cast<double>(alpha.getValue()) / scale *
        (state.extended && state.focus == Focus::Pair && forward ? 4. : 2.);
    auto& order = arena.order;
    std::pair<double, size_t> best{Label::INF, 0};
    for (const auto pair : pairs.take_front(ready)) {
      const auto [s, t] = sites(pair);
      const auto length = distance(s, t);
      const auto closer = [&](QubitIndex u, QubitIndex v) {
        return distance(v, t) < distance(u, t);
      };

      // Distances on a shortest path are differences of path indices.
      // Changes from the two ends of a contact add, except where a leader
      // crosses a spectator. That spectator moves one hop away from it.
      const auto step = [&](QubitIndex leader, QubitIndex from, QubitIndex to) {
        double cost = 0;
        const auto move = [&](QubitIndex token, QubitIndex a, QubitIndex b) {
          for (const auto* p = labels[token].first; p; p = p->next) {
            const auto r = p->partner;
            const auto delta = r == leader
                                   ? 1
                                   : static_cast<int>(distance(b, r)) -
                                         static_cast<int>(distance(a, r));
            cost += p->weight * delta;
          }
        };
        move(leader, from, to);
        move(to, to, from);
        if (from == leader && state.costs && env.nativeSwapCost) {
          const auto [a, b] = std::minmax(from, to);
          const auto adjustment = state.costs->swapCostAdjustment(a, b, price);
          cost += credit / static_cast<double>(length) *
                  static_cast<double>(adjustment);
        }
        return cost;
      };

      // Breadth-first order is topological on the shortest paths from s.
      order.clear();
      order.push_back(s);
      labels[s].left = 0;
      labels[t].right = 0;
      for (size_t i = 0; i < order.size(); ++i) {
        const auto u = order[i];
        for (const QubitIndex v : env.neighbors[u]) {
          if (v == t || !closer(u, v)) {
            continue;
          }
          auto& next = labels[v];
          if (next.left == Label::INF) {
            order.push_back(v);
          }
          const auto cost = labels[u].left + step(s, u, v);
          if (cost < next.left) {
            next.before = u;
            next.left = cost;
          }
        }
      }

      // A SWAP can save one hop on each of two ready interactions.
      const auto steps = static_cast<double>(length - 1);
      auto movement = 2 * steps * alpha.getValue();
      const auto left = state.costs ? state.costs->estimatedDepth(s) : 0;
      const auto right = state.costs ? state.costs->estimatedDepth(t) : 0;
      if (ready > 1 && state.costs) {
        const auto x = static_cast<double>(left) / scale;
        const auto y = static_cast<double>(right) / scale;
        movement += 0.25 * std::max({x, y, (x + y + steps) / 2});
      }
      std::optional<QubitIndexPair> meeting;
      for (const auto u : llvm::reverse(order)) {
        auto& current = labels[u];
        for (const QubitIndex v : env.neighbors[u]) {
          if (!closer(u, v)) {
            continue;
          }
          const auto& next = labels[v];
          // A single SWAP offers no parallelism. For longer routes, count
          // SWAP layers from when the first operand becomes available.
          const auto arrival = std::max(left + price * distance(s, u),
                                        right + price * distance(v, t));
          const auto layers =
              length == 2
                  ? 0
                  : llvm::divideCeil(arrival - std::min(left, right), price);
          const auto score =
              std::pair{current.left + next.right + movement, layers};
          if (score < best) {
            best = score;
            meeting.emplace(u, v);
          }
          if (u != s) {
            const auto cost = next.right + step(t, v, u);
            if (cost < current.right) {
              current.after = v;
              current.right = cost;
            }
          }
        }
      }
      if (meeting) {
        swaps.clear();
        for (auto q = meeting->first; q != s; q = labels[q].before) {
          swaps.push_back(std::minmax(q, labels[q].before));
        }
        std::ranges::reverse(swaps);
        const auto split = swaps.size();
        for (auto q = meeting->second; q != t; q = labels[q].after) {
          swaps.push_back(std::minmax(q, labels[q].after));
        }
        std::ranges::reverse(MutableArrayRef(swaps).drop_front(split));
        assert(swaps.size() + 1 == length);
      }
      if (ready > 1) {
        for (const auto q : order) {
          labels[q].left = labels[q].right = Label::INF;
        }
        labels[t].right = Label::INF;
      }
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
      op = extendControlFlow(op, addons, rewriter);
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
        size_t limit = nlookahead;
        if (state.focus == Focus::Layer) {
          const size_t extra = live.deferred.size() - 1;
          limit = extra + std::min<size_t>(limit, env.numProgramQubits - extra);
        } else if (state.focus == Focus::Window && state.extended) {
          limit = env.numProgramQubits;
        }
        ahead.preview<Direction>(live, state, env, limit);
        ArrayRef<QubitIndexPair> window = ahead.lookahead.window;
        // A later interaction can touch two different ready pairs. Limit
        // the candidates to that scale but still score the whole window.
        const auto count = std::min(window.size(), live.deferred.size());
        const auto extra = state.focus == Focus::Pair
                               ? 0
                               : std::min(count, nlookahead.getValue());
        const auto ready = std::min(count, 1 + 2 * extra);
        const auto swaps = search(window, ready, state, arena, env,
                                  Direction == WireDirection::Forward);
        insertSWAPs<Mode>(swaps, state, arena, rewriter);
        if constexpr (Mode == RoutingMode::Cold) {
          if constexpr (Direction == WireDirection::Forward) {
            llvm::append_range(path.swaps, swaps);
            path.ends.push_back(path.swaps.size());
          } else if (!env.plan.hasControlFlow()) {
            llvm::append_range(path.swaps, swaps);
          }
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
      state.costs->reset(Direction, Direction == WireDirection::Forward ||
                                        !env.plan.hasControlFlow());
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
