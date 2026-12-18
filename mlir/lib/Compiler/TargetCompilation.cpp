/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/TargetCompilation.h"

#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Conversion/QCOToQC/QCOToQC.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Mapping/Mapping.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QTensor/IR/QTensorOps.h"
#include "mqt/Dialect/QTensor/Transforms/Passes.h"
#include "mqt/Support/Passes.h"

#include "Export.h"
#include "ResonatorRouting.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Threading.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Inliner.h"
#include "mlir/Transforms/InliningUtils.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ThreadPool.h"

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace mlir {

static llvm::Expected<CompilerTarget>
projectPlacementTarget(const CompilerTarget& target,
                       ArrayRef<CompilerTarget::SiteId> computational,
                       ArrayRef<CompilerTarget::SiteId> placeable) {
  DenseSet<CompilerTarget::SiteId> selected(placeable.begin(), placeable.end());
  SmallVector<CompilerTarget::Coupling> edges;
  std::set<CompilerTarget::Coupling> virtualPairs;
  llvm::SmallDenseSet<CompilerTarget::SiteId> movable;
  llvm::SmallDenseSet<CompilerTarget::SiteId> stationary;
  forEachVirtualCZ(target, computational, [&](auto a, auto b, auto, bool) {
    if (!selected.contains(a) || !selected.contains(b)) {
      return;
    }
    movable.insert(a);
    stationary.insert(b);
    virtualPairs.emplace(a, b);
    virtualPairs.emplace(b, a);
  });
  if (target.connectivityKind() !=
      CompilerTarget::Connectivity::Kind::AllToAll) {
    llvm::append_range(edges, target.interactionCouplings());
    llvm::erase_if(edges, [&](const auto& edge) {
      return !selected.contains(edge.first) || !selected.contains(edge.second);
    });
    for (const auto& [a, b] : virtualPairs) {
      if (a < b) {
        edges.emplace_back(a, b);
      }
    }
    llvm::EquivalenceClasses<CompilerTarget::SiteId> components;
    for (const auto site : placeable) {
      components.insert(site);
    }
    for (const auto& [a, b] : edges) {
      components.unionSets(a, b);
    }
    llvm::SmallDenseSet<CompilerTarget::SiteId> visited;
    auto largest = placeable.front();
    size_t largestSize = 0;
    for (const auto site : placeable) {
      if (visited.insert(components.getLeaderValue(site)).second) {
        const auto size = llvm::range_size(components.members(site));
        if (size > largestSize) {
          largest = site;
          largestSize = size;
        }
      }
    }
    for (const auto site : placeable) {
      if (!components.isEquivalent(largest, site)) {
        selected.erase(site);
      }
    }
    llvm::erase_if(edges, [&](const auto& edge) {
      return !selected.contains(edge.first) || !selected.contains(edge.second);
    });
  }
  std::vector<CompilerTarget::Site> sites;
  for (const auto& site : target.sites()) {
    if (selected.contains(site.id())) {
      sites.push_back(site);
    }
  }
  // Prefer sites that can play either role in a virtual CZ. This allows
  // adjacent CZs to share MOVEs without excluding less flexible sites.
  if (!virtualPairs.empty()) {
    std::ranges::stable_partition(sites, [&](const auto& site) {
      return movable.contains(site.id()) && stationary.contains(site.id());
    });
  }
  using Capability = CompilerTarget::OperationCapability;
  std::vector<Capability> operations;
  for (const auto& op : target.operations()) {
    if (op.arity().value() > selected.size()) {
      continue;
    }
    if (op.siteTuples().empty()) {
      operations.push_back(op);
      continue;
    }
    std::vector<CompilerTarget::SiteTuple> tuples;
    for (const auto& tuple : op.siteTuples()) {
      if (llvm::all_of(tuple.sites(),
                       [&](auto site) { return selected.contains(site); })) {
        tuples.push_back(tuple);
      }
    }
    if (tuples.empty()) {
      continue;
    }
    operations.push_back(llvm::cantFail(Capability::create(
        op.name().str(), op.arity(), op.numParameters(), std::move(tuples),
        op.duration(), op.fidelity(),
        {op.fixedParameters().begin(), op.fixedParameters().end()},
        op.canonicalName().str(),
        {op.parameterBounds().begin(), op.parameterBounds().end()})));
  }
  std::vector<CompilerTarget::SiteTuple> virtualCZs;
  for (const auto& [a, b] : virtualPairs) {
    if (selected.contains(a) && selected.contains(b)) {
      virtualCZs.push_back(
          llvm::cantFail(CompilerTarget::SiteTuple::create({a, b})));
    }
  }
  if (!virtualCZs.empty()) {
    const auto* const nativeCZ =
        llvm::find_if(target.operations(), [](const auto& op) {
          return op.canonicalName() == "cz" &&
                 op.arity() == Capability::Arity::fixed(2) &&
                 op.numParameters() == 0;
        });
    const auto spelling =
        nativeCZ == target.operations().end() ? "cz" : nativeCZ->name();
    operations.push_back(llvm::cantFail(
        Capability::create(spelling.str(), 2, 0, std::move(virtualCZs),
                           std::nullopt, std::nullopt, {}, "cz")));
  }
  auto connectivity =
      target.connectivityKind() == CompilerTarget::Connectivity::Kind::AllToAll
          ? CompilerTarget::Connectivity::allToAll()
          : CompilerTarget::Connectivity::fromCouplings(edges);
  auto native = CompilerTarget::NativeOperations::fromOperations(operations);
  if (const auto name = target.name()) {
    return CompilerTarget::create(name->str(), std::move(sites),
                                  std::move(connectivity), std::move(native),
                                  target.durationUnit());
  }
  return CompilerTarget::create(std::move(sites), std::move(connectivity),
                                std::move(native), target.durationUnit());
}

static llvm::Expected<CompilerTarget>
placementTarget(const CompilerTarget& target,
                ArrayRef<CompilerTarget::SiteId> candidates) {
  if (candidates.empty()) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "no site supports the operations required for qubit placement");
  }
  auto projected = projectPlacementTarget(target, candidates, candidates);
  if (!projected || projected->synthesisBasis()) {
    return projected;
  }
  // Removing an incompletely calibrated site can split the routing graph.
  // Reconsider the original candidates before selecting a connected component.
  const auto calibrated = target.singleQubitSynthesisSites(candidates);
  if (calibrated.empty() || calibrated.size() == candidates.size()) {
    return projected;
  }
  return projectPlacementTarget(target, candidates, calibrated);
}

// Use the same live slots as register shrinking without rewriting the input
// before decomposition can borrow idle qubits.
static bool fitsPlacement(Block& block, size_t capacity, bool compact) {
  for (Operation& op : block) {
    if (auto alloc = dyn_cast<qco::AllocOp>(op)) {
      if (compact && alloc.getResult().hasOneUse() &&
          isa<qco::SinkOp>(*alloc.getResult().getUsers().begin())) {
        continue;
      }
      if (capacity == 0) {
        return false;
      }
      --capacity;
    } else if (auto tensor = dyn_cast<qtensor::AllocOp>(op)) {
      const auto size = compact ? qtensor::compactedSize(tensor)
                                : getConstantIntValue(tensor.getSize());
      if (!size || *size < 0 || std::cmp_greater(*size, capacity)) {
        return false;
      }
      capacity -= static_cast<size_t>(*size);
    }
  }
  return true;
}

static llvm::Expected<std::optional<CompilerTarget>>
createRoutingTarget(ModuleOp moduleOp, const CompilerTarget& physical) {
  if (!physical.hasDeviceConstraints()) {
    return std::nullopt;
  }
  const auto subset = physical.placeableSiteSubset();
  // A common entangler already covers every edge in at least one direction.
  const bool onlyLinks = !subset && physical.synthesisBasis();
  if ((!subset && physical.hasUniformOperationSupport()) ||
      (onlyLinks && (physical.couplings().empty() ||
                     !physical.synthesisEntanglers().empty()))) {
    return std::nullopt;
  }
  // Placement requires qubit roots in the entry block.
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || entry.isExternal() ||
      llvm::none_of(entry.front(), [](Operation& op) {
        return isa<qco::AllocOp, qtensor::AllocOp, qco::StaticOp>(op);
      })) {
    return std::nullopt;
  }
  const auto candidates =
      subset ? ArrayRef<CompilerTarget::SiteId>(*subset) : physical.siteIds();
  auto routing = placementTarget(physical, candidates);
  if (!routing) {
    return routing.takeError();
  }
  if (routing->numSites() == physical.numSites() &&
      routing->couplings() == physical.couplings()) {
    return std::nullopt;
  }
  // Check accesses only on overflow. A layout needs all declared inputs.
  const auto capacity = routing->numSites();
  if (onlyLinks && capacity < physical.numSites() &&
      !fitsPlacement(entry.front(), capacity, /*compact=*/false) &&
      (moduleOp->hasAttr(mqt::kLayoutAttr) ||
       !fitsPlacement(entry.front(), capacity, /*compact=*/true))) {
    return std::nullopt;
  }
  for (auto op : entry.front().getOps<qco::StaticOp>()) {
    const auto index = op.getIndex();
    const auto site = static_cast<CompilerTarget::SiteId>(index);
    if (physical.vertexForSite(site) && !routing->vertexForSite(site)) {
      if (onlyLinks) {
        return std::nullopt;
      }
      return llvm::createStringError(
          std::errc::invalid_argument,
          "static site %" PRIu64 " is unavailable for qubit placement", index);
    }
  }
  return *routing;
}

// Keep the physical target and payload on the module while passes route.
static FailureOr<TargetEnvironment>
attachRoutingTarget(ModuleOp moduleOp,
                    const TargetEnvironmentAnalysis& analysis,
                    mqt::TargetEnvAttr original) {
  if (!analysis) {
    return moduleOp.emitError()
           << "expected a valid mqt.target_env: " << analysis.error();
  }
  const auto& physical = analysis.environment();
  auto routing = createRoutingTarget(moduleOp, physical.target());
  if (!routing) {
    return moduleOp.emitError() << llvm::toString(routing.takeError());
  }
  if (!*routing) {
    return physical;
  }
  moduleOp->setAttr(mqt::TargetEnvAttr::name,
                    original.withRoutingTarget(
                        (*routing)->materialize(*moduleOp.getContext())));
  return TargetEnvironment(**routing, physical.payloadSpecification());
}

/// Retain source order before cleanup removes idle inputs or shrinks tensors.
static LogicalResult prepareLayout(ModuleOp moduleOp,
                                   const CompilerTarget& target,
                                   func::FuncOp entry,
                                   ArrayRef<Operation*> roots) {
  const auto skip = [&] {
    moduleOp->removeAttr(mqt::kSourceQubitCountAttr);
    return success();
  };
  if (!entry || !entry.getBody().hasOneBlock() ||
      llvm::any_of(entry.getArgumentTypes(), qco::isLinearQubitType)) {
    return skip();
  }
  SmallVector<size_t> sizes;
  size_t count = 0;
  for (auto* op : roots) {
    if (op->hasAttr(mqt::kSourceQubitIndicesAttr)) {
      return op->emitError(
          "layout preparation requires input without source tags");
    }
    if (op->getBlock() != &entry.front()) {
      return skip();
    }
    auto tensor = dyn_cast<qtensor::AllocOp>(op);
    const auto size = tensor ? getConstantIntValue(tensor.getSize()) : 1;
    if (!size || *size <= 0 ||
        std::cmp_greater(*size, target.numSites() - count)) {
      return skip();
    }
    sizes.push_back(static_cast<size_t>(*size));
    count += sizes.back();
  }
  if (count == 0) {
    return skip();
  }
  Builder builder(moduleOp.getContext());
  int64_t offset = 0;
  for (auto [op, size] : llvm::zip_equal(roots, sizes)) {
    SmallVector<int64_t> indices(size);
    std::iota(indices.begin(), indices.end(), offset);
    offset += static_cast<int64_t>(size);
    op->setAttr(mqt::kSourceQubitIndicesAttr,
                builder.getDenseI64ArrayAttr(indices));
  }
  moduleOp->setAttr(mqt::kSourceQubitCountAttr,
                    builder.getI64IntegerAttr(static_cast<int64_t>(count)));
  return success();
}

/// Accept only a circuit-wire layout that placement can compose.
static LogicalResult verifyInputLayout(ModuleOp moduleOp) {
  if (!moduleOp->hasAttr(mqt::kLayoutAttr)) {
    return success();
  }
  auto count = moduleOp->getAttrOfType<IntegerAttr>(mqt::kSourceQubitCountAttr);
  if (!count) {
    return moduleOp.emitError("only programs with allocated qubits can compose "
                              "an attached layout; discard it");
  }
  return mqt::getCircuitLayout(moduleOp, count.getInt());
}

static bool needsSitesForDecomposition(const CompilerTarget& target) {
  return target.connectivityKind() ==
             CompilerTarget::Connectivity::Kind::AllToAll &&
         llvm::any_of(target.operations(), [](const auto& capability) {
           return !capability.siteTuples().empty() &&
                  capability.arity().value() >= 3;
         });
}

// A virtual CZ may incur additional MOVEs after QCO lowering.
static bool canCompareNativeCircuits(const CompilerTarget& target,
                                     const CompilerTarget& physical) {
  const auto basis = target.synthesisBasis();
  return basis && basis->entangler && !needsSitesForDecomposition(target) &&
         llvm::none_of(physical.operations(), [](const auto& op) {
           return op.canonicalName() == "move";
         });
}

// A single call to a private gate needs no call graph. Move its body only
// when the call is the sole reference, including uses in symbol attributes.
static bool inlinePrivateGate(ModuleOp moduleOp, func::FuncOp entry,
                              CallOpInterface call) {
  if (!entry || call->getParentOp() != entry ||
      !isa<qco::CallOp>(call.getOperation()) ||
      !llvm::hasNItems(*moduleOp.getBody(), 2)) {
    return false;
  }
  auto callee = dyn_cast_or_null<func::FuncOp>(call.resolveCallable());
  if (!callee || callee == entry || !callee.isPrivate() ||
      !callee.getBody().hasOneBlock()) {
    return false;
  }
  auto uses = SymbolTable::getSymbolUses(callee, moduleOp);
  if (!uses || !llvm::hasSingleElement(*uses) ||
      uses->begin()->getUser() != call.getOperation()) {
    return false;
  }
  InlinerInterface interface(moduleOp.getContext());
  const InlinerConfig config;
  if (failed(inlineCall(interface, config.getCloneCallback(), call, callee,
                        &callee.getBody(),
                        /*shouldCloneInlinedRegion=*/false))) {
    return false;
  }
  call->erase();
  callee.erase();
  return true;
}

namespace {

enum class TargetPipeline : uint8_t { PrepareOnly, Compile, Synthesize };

// Inspect after inlining and refresh control flow after folding.
struct CircuitFeatures {
  bool simple = false;
  bool multiControlledX = false;
  bool phase = false;
  bool branches = false;
  bool loops = false;
  bool delay = false;
  bool tensor = false;
};

/// Prepare an explicit pipeline or compile for the attached environment.
class CompileForTargetPass final
    : public PassWrapper<CompileForTargetPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CompileForTargetPass)

  CompileForTargetPass(const CompileForTargetPass& other)
      : PassWrapper(other), environment_(other.environment_),
        pipeline_(other.pipeline_), prepared_(other.prepared_),
        cleanup_(other.cleanup_) {}

  explicit CompileForTargetPass(
      const MappingOptions& mapping = {},
      std::optional<TargetEnvironment> environment = std::nullopt,
      TargetPipeline pipeline = TargetPipeline::Compile,
      llvm::ThreadPoolTaskGroup* cleanup = nullptr)
      : environment_(std::move(environment)), pipeline_(pipeline),
        cleanup_(cleanup) {
    if (mapping.trials) {
      trials = *mapping.trials;
    }
    iterations = mapping.iterations;
    lookahead = mapping.lookahead;
    searchMemoryLimit = mapping.searchMemoryLimit;
  }

  [[nodiscard]] StringRef getArgument() const override {
    return environment_ ? StringRef{} : "mqt-compile-for-target";
  }
  [[nodiscard]] StringRef getDescription() const override {
    return "Compile QCO for the attached mqt.target_env and keep it as the "
           "execution target";
  }

  void getDependentDialects(DialectRegistry& registry) const override;

protected:
  void runOnOperation() override {
    if (prepared_ != nullptr) {
      // The alternative already has a layout and routing target.
      return runSearch(*prepared_, /*compare=*/true);
    }
    if (environment_) {
      return prepare(*environment_, pipeline_, /*compare=*/false);
    }
    auto moduleOp = getOperation();
    const auto& analysis = getAnalysis<TargetEnvironmentAnalysis>();
    const auto original =
        moduleOp->getAttrOfType<mqt::TargetEnvAttr>(mqt::TargetEnvAttr::name);
    auto working = attachRoutingTarget(moduleOp, analysis, original);
    if (failed(working)) {
      return signalPassFailure();
    }
    const auto& target = working->target();
    const auto pipeline = target.hasDeviceConstraints()
                              ? TargetPipeline::Compile
                              : TargetPipeline::Synthesize;
    const bool compare =
        canCompareNativeCircuits(target, analysis.environment().target());
    prepare(*working, pipeline, compare);
    moduleOp->setAttr(mqt::TargetEnvAttr::name, original);
  }

private:
  void prepare(const TargetEnvironment& environment, TargetPipeline pipeline,
               bool compare) {
    auto moduleOp = getOperation();
    if (trials == 0) {
      moduleOp.emitError("mapping trials must be greater than zero");
      return signalPassFailure();
    }
    const auto& target = environment.target();
    if (target.nativeOperationsKind() ==
            CompilerTarget::NativeOperations::Kind::Explicit &&
        !target.synthesisBasis()) {
      moduleOp.emitError(
          "target compilation requires a single-qubit synthesis basis");
      return signalPassFailure();
    }
    if (failed(mqt::verifyEntryBlockQuantumAllocations(moduleOp))) {
      return signalPassFailure();
    }
    const bool gateSet = !target.hasDeviceConstraints();
    auto entry = mqt::getEntryPoint(moduleOp);
    if (gateSet &&
        (!entry || !entry.getBody().hasOneBlock() ||
         llvm::any_of(entry.getArgumentTypes(), qco::isLinearQubitType))) {
      moduleOp.emitError(
          "gate-set synthesis requires fixed-width entry-block allocations");
      return signalPassFailure();
    }
    SmallVector<Operation*> roots;
    bool hasStatic = false;
    CallOpInterface call;
    bool severalCalls = false;
    const auto checked = moduleOp.walk([&](Operation* operation) {
      if (!severalCalls) {
        if (auto current = dyn_cast<CallOpInterface>(operation)) {
          severalCalls = static_cast<bool>(call);
          call = current;
        }
      }
      if (operation->getNumSuccessors()) {
        operation->emitError(
            "target compilation requires structured QCO/SCF input; normalize "
            "CFG branches before compilation");
        return WalkResult::interrupt();
      }
      const bool allocation = isa<qco::AllocOp, qtensor::AllocOp>(operation);
      if (!gateSet &&
          (allocation || operation->hasAttr(mqt::kSourceQubitIndicesAttr))) {
        roots.push_back(operation);
      }
      if (gateSet && allocation) {
        if (operation->getBlock() != &entry.getBody().front()) {
          operation->emitError(
              "gate-set synthesis requires entry-block allocations");
          return WalkResult::interrupt();
        }
        if (auto tensor = dyn_cast<qtensor::AllocOp>(operation)) {
          const auto extent = getConstantIntValue(tensor.getSize());
          if (!extent || *extent < 0) {
            tensor.emitError(
                "gate-set synthesis requires fixed-width allocations");
            return WalkResult::interrupt();
          }
        }
      }
      auto op = dyn_cast<qco::StaticOp>(operation);
      if (!op) {
        return WalkResult::advance();
      }
      hasStatic = true;
      const auto site = static_cast<CompilerTarget::SiteId>(op.getIndex());
      if (target.vertexForSite(site)) {
        return WalkResult::advance();
      }
      if (gateSet) {
        op.emitError("gate-set synthesis requires allocated program qubits");
      } else {
        op.emitError() << "target does not contain static site " << site;
      }
      return WalkResult::interrupt();
    });
    if (checked.wasInterrupted()) {
      return signalPassFailure();
    }
    if (pipeline == TargetPipeline::Synthesize &&
        target.connectivityKind() !=
            CompilerTarget::Connectivity::Kind::AllToAll &&
        !hasStatic) {
      moduleOp.emitError(
          "target synthesis requires all-to-all connectivity; use target "
          "compilation for routing");
      return signalPassFailure();
    }
    if (environment_ && pipeline != TargetPipeline::PrepareOnly) {
      getAnalysis<TargetEnvironmentAnalysis>().initialize(environment);
    }
    if (!gateSet) {
      if (hasStatic) {
        moduleOp->removeAttr(mqt::kSourceQubitCountAttr);
      } else if (failed(prepareLayout(moduleOp, target, entry, roots))) {
        return signalPassFailure();
      }
    }
    if (failed(verifyInputLayout(moduleOp))) {
      return signalPassFailure();
    }
    // Share before inlining so repeated calls copy the smaller circuit.
    // The new interactions can connect any pair of participating wires.
    if (const auto basis = target.synthesisBasis();
        pipeline != TargetPipeline::PrepareOnly && basis && basis->entangler &&
        target.connectivityKind() ==
            CompilerTarget::Connectivity::Kind::AllToAll) {
      qco::sharePauliRotations(moduleOp);
    }
    if (call && (severalCalls || !inlinePrivateGate(moduleOp, entry, call))) {
      OpPassManager inliner(ModuleOp::getOperationName());
      inliner.addPass(createInlinerPass({}, [](OpPassManager&) {}));
      if (failed(runPipeline(inliner, moduleOp))) {
        return signalPassFailure();
      }
    }

    if (!gateSet && !environment.supportsIndexedQubits() &&
        failed(resolveQubitRegisters(moduleOp, target.numSites()))) {
      return signalPassFailure();
    }
    optimize(target, pipeline, compare);
  }

  void optimize(const CompilerTarget& target, TargetPipeline pipeline,
                bool compare);
  struct Search {
    const CompilerTarget& target;
    TargetPipeline pipeline;
    CircuitFeatures features;
    qco::RoutingCandidates circuits;
    SmallVector<std::optional<qco::RouteEstimate>, 0> estimates;
    bool prioritizeRewrite = false;

    // Return the index before synthesis can discard or append candidates.
    [[nodiscard]] std::optional<size_t>
    dominantRoute(const Search& other) const;

    void populateOptimizations(OpPassManager& pm,
                               std::optional<qco::ControlGrouping> grouping,
                               bool collectRoutes = false);
  };
  void runSearch(Search& search, bool compare);
  void extendCandidates(Search& search);
  LogicalResult mapCandidates(Search& search, bool routed,
                              const MappingOptions& mapping);
  LogicalResult synthesizeCandidates(ModuleOp moduleOp, Search& search);
  LogicalResult lower(ModuleOp input, Search& search,
                      MutableArrayRef<OwningOpRef<ModuleOp>> discarded,
                      auto populate);

  // A pipeline that supplies an environment also schedules its own lowering.
  std::optional<TargetEnvironment> environment_;
  TargetPipeline pipeline_;
  Search* prepared_ = nullptr;
  llvm::ThreadPoolTaskGroup* cleanup_;
  Option<size_t> trials{*this, "trials",
                        llvm::cl::desc("Maximum number of starting layouts"),
                        llvm::cl::init(qco::MappingPassOptions{}.ntrials)};
  Option<size_t> iterations{
      *this, "iterations",
      llvm::cl::desc("Forward/backward layout refinement rounds"),
      llvm::cl::init(MappingOptions{}.iterations)};
  Option<size_t> lookahead{
      *this, "lookahead",
      llvm::cl::desc("Additional two-qubit gates considered during routing"),
      llvm::cl::init(MappingOptions{}.lookahead)};
  Option<size_t> searchMemoryLimit{
      *this, "search-memory-limit",
      llvm::cl::desc("Estimated node and layout bytes per routing search"),
      llvm::cl::init(MappingOptions{}.searchMemoryLimit)};
};

class PrepareStagedTargetCompilationPass final
    : public PassWrapper<PrepareStagedTargetCompilationPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      PrepareStagedTargetCompilationPass)

  [[nodiscard]] StringRef getArgument() const override {
    return "mqt-target-prepare";
  }
  [[nodiscard]] StringRef getDescription() const override {
    return "Prepare source wire order and the routing target for custom QCO "
           "compilation";
  }

  void getDependentDialects(DialectRegistry& registry) const override {
    registry.insert<mqt::MQTDialect>();
    OpPassManager pm(ModuleOp::getOperationName());
    pm.addPass(createInlinerPass({}, [](OpPassManager&) {}));
    populateQCOCleanupPipeline(pm, /*shrinkQubitTensors=*/false);
    pm.getDependentDialects(registry);
  }

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    const auto original =
        moduleOp->getAttrOfType<mqt::TargetEnvAttr>(mqt::TargetEnvAttr::name);
    if (original && original.getRoutingTarget()) {
      moduleOp.emitError("target compilation is already prepared");
      return signalPassFailure();
    }
    auto working = attachRoutingTarget(
        moduleOp, getAnalysis<TargetEnvironmentAnalysis>(), original);
    if (failed(working)) {
      return signalPassFailure();
    }
    OpPassManager pm(ModuleOp::getOperationName());
    pm.addPass(std::make_unique<CompileForTargetPass>(
        MappingOptions{}, *working, TargetPipeline::PrepareOnly));
    if (failed(runPipeline(pm, moduleOp))) {
      moduleOp->setAttr(mqt::TargetEnvAttr::name, original);
      signalPassFailure();
    }
  }
};

class FinalizeStagedTargetCompilationPass final
    : public PassWrapper<FinalizeStagedTargetCompilationPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      FinalizeStagedTargetCompilationPass)

  [[nodiscard]] StringRef getArgument() const override {
    return "mqt-target-finalize";
  }
  [[nodiscard]] StringRef getDescription() const override {
    return "Synthesize native QCO operations, verify conformance, and restore "
           "the execution target";
  }

  void getDependentDialects(DialectRegistry& registry) const override {
    OpPassManager pm(ModuleOp::getOperationName());
    qco::populateTargetNativeSynthesisPipeline(pm);
    pm.getDependentDialects(registry);
  }

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    const auto environment =
        moduleOp->getAttrOfType<mqt::TargetEnvAttr>(mqt::TargetEnvAttr::name);
    OpPassManager pm(ModuleOp::getOperationName());
    qco::populateTargetNativeSynthesisPipeline(pm);
    if (failed(runPipeline(pm, moduleOp))) {
      signalPassFailure();
      return;
    }
    if (environment && environment.getRoutingTarget()) {
      moduleOp->setAttr(mqt::TargetEnvAttr::name,
                        environment.withRoutingTarget({}));
    }
  }
};

} /* namespace */

// Only returned registers can skip classical memory promotion. Local registers
// and computed values need canonicalization before quantum simplification.
static CircuitFeatures inspectCircuit(ModuleOp moduleOp, bool allowReadout) {
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !entry.getBody().hasOneBlock() ||
      entry.getNumArguments() != 0 ||
      (!allowReadout && entry.getNumResults() != 0) ||
      !llvm::hasSingleElement(*moduleOp.getBody())) {
    return {};
  }
  CircuitFeatures features;
  auto result = entry.walk([&](Operation* op) {
    if (allowReadout && isa<qco::ResetOp, qco::DelayOp, qco::MeasureOp,
                            qco::BarrierOp, cbit::StoreOp>(op)) {
      features.delay |= isa<qco::DelayOp>(op);
      return WalkResult::advance();
    }
    // A controlled X on scalar wires needs decomposition, but introduces
    // neither classical memory nor control flow.
    if (auto ctrl = dyn_cast<qco::CtrlOp>(op); allowReadout && ctrl &&
                                               ctrl.getNumControls() >= 2 &&
                                               qco::isControlledX(ctrl)) {
      features.multiControlledX = true;
      return WalkResult::advance();
    }
    features.tensor |= isa<qtensor::AllocOp>(op);
    const bool simple =
        TypeSwitch<Operation*, bool>(op)
            .Case([](CallOpInterface) { return false; })
            .Case([&](qco::GPhaseOp) {
              features.phase = true;
              return true;
            })
            .Case([&](cbit::AllocOp alloc) {
              return allowReadout &&
                     llvm::is_contained(alloc->getUsers(),
                                        entry.front().getTerminator());
            })
            .Case<qco::UnitaryOpInterface, qc::UnitaryOpInterface>(
                [](auto gate) {
                  return gate.isSingleQubit() || gate.isTwoQubit();
                })
            .Case([](memref::AllocOp alloc) {
              return isa<qc::QubitType>(alloc.getType().getElementType());
            })
            .Default([](Operation* other) {
              return isa<func::FuncOp, func::ReturnOp, arith::ConstantOp,
                         memref::LoadOp, memref::DeallocOp, qc::YieldOp,
                         qco::YieldOp, qc::AllocOp, qc::DeallocOp, qco::AllocOp,
                         qco::SinkOp, qtensor::AllocOp, qtensor::DeallocOp,
                         qtensor::ExtractOp, qtensor::InsertOp>(other);
            });
    return simple ? WalkResult::advance() : WalkResult::interrupt();
  });
  features.simple = !result.wasInterrupted();
  return features;
}

bool isFlatDeviceCircuit(ModuleOp moduleOp, const CompilerTarget& target) {
  return target.hasDeviceConstraints() &&
         canCompareNativeCircuits(target, target) &&
         inspectCircuit(moduleOp, /*allowReadout=*/false).simple;
}

// A detached circuit is speculative. Keep its diagnostics and failures
// local, and verify linearity before it can replace the original.
static LogicalResult runAlternative(ModuleOp input, auto populate) {
  auto* context = input.getContext();
  const auto worker = std::this_thread::get_id();
  ScopedDiagnosticHandler discard(context, [worker](Diagnostic&) {
    return success(std::this_thread::get_id() == worker);
  });
  PassManager pm(context);
#ifdef NDEBUG
  pm.enableVerifier(false);
#endif
  populate(pm);
  if (failed(
          runWithCompilationOptions(pm, input, {}, /*preservesLayout=*/true))) {
    return failure();
  }
  return qco::verifyLinearity(input);
}

void CompileForTargetPass::optimize(const CompilerTarget& target,
                                    TargetPipeline pipeline, bool compare) {
  auto moduleOp = getOperation();
  Search search{target, pipeline, {}, {}, {}};
  auto& features = search.features;
  if (pipeline != TargetPipeline::PrepareOnly) {
    features = inspectCircuit(moduleOp, /*allowReadout=*/true);
  }
  if (!features.simple) {
    // Folding can eliminate the last branch or loop.
    OpPassManager cleanup(ModuleOp::getOperationName());
    populateQCOCleanupPipeline(cleanup, /*shrinkQubitTensors=*/false);
    if (failed(runPipeline(cleanup, moduleOp))) {
      return signalPassFailure();
    }
    if (pipeline == TargetPipeline::PrepareOnly) {
      return;
    }
    moduleOp.walk([&](Operation* op) {
      features.branches = features.branches ||
                          isa<CallOpInterface, RegionBranchOpInterface>(op);
      features.loops = features.loops || isa<LoopLikeOpInterface>(op);
      return features.branches && features.loops ? WalkResult::interrupt()
                                                 : WalkResult::advance();
    });
  }
  runSearch(search, compare);
}

// Route estimates precede native cleanup. Preserve unknown costs, near ties
// and depth tradeoffs because fusion can reverse the gate count comparison.
static bool dominates(const std::optional<qco::RouteEstimate>& a,
                      const std::optional<qco::RouteEstimate>& b) {
  return a && b && a->twoQubitGates + b->fusionMargin < b->twoQubitGates &&
         a->twoQubitDepth < b->twoQubitDepth;
}

std::optional<size_t>
CompileForTargetPass::Search::dominantRoute(const Search& other) const {
  // A single route must beat the entire competing plan. Keep the plan
  // if any replay lacks its own gate and depth estimates.
  for (const auto& [i, route] : llvm::enumerate(estimates)) {
    if (llvm::all_of(other.estimates, [&](const auto& rival) {
          return dominates(route, rival) && rival->alternatives.empty();
        })) {
      return i;
    }
  }
  return std::nullopt;
}

void CompileForTargetPass::runSearch(Search& search, bool compare) {
  auto moduleOp = getOperation();
  auto& circuits = search.circuits;
  const auto& target = search.target;
  const bool explicitGraph =
      target.connectivityKind() == CompilerTarget::Connectivity::Kind::Explicit;
  // Inlining exposes rotations in separate calls. Quantum simplification
  // can break up their CNOT trees.
  if (compare && circuits.diagonal.empty() && !circuits.pauli &&
      (explicitGraph || !target.supports(CompilerTarget::GateKind::RZZ))) {
    circuits =
        qco::prepareRotations(moduleOp, explicitGraph ? &target : nullptr);
    compare = !circuits.direct;
  }
  const bool routed = compare && explicitGraph;
  OpPassManager pm(ModuleOp::getOperationName());
  const qco::ControlGrouping grouping{
      .alternative = compare ? &circuits.regroup : nullptr,
  };
  search.populateOptimizations(
      pm, prepared_ != nullptr ? std::nullopt : std::optional(grouping),
      routed);
  if (failed(runPipeline(pm, moduleOp))) {
    return signalPassFailure();
  }
  if (environment_) {
    return;
  }
  if (compare) {
    extendCandidates(search);
  }
  const MappingOptions mapping{
      .trials = circuits.direct ? 1 : trials.getValue(),
      .iterations = iterations,
      .lookahead = lookahead,
      .searchMemoryLimit = searchMemoryLimit,
  };
  auto& alternative = circuits.regroup ? circuits.regroup : circuits.toffoli;
  auto* context = moduleOp.getContext();
  // Each grouping generates and maps its own candidates.
  Search other{target, search.pipeline, search.features, {}, {}};
  if (alternative) {
    other.circuits.diagonal =
        llvm::map_to_vector(circuits.diagonal, [](auto& route) {
          return OwningOpRef<ModuleOp>(route->clone());
        });
    if (circuits.pauli) {
      other.circuits.pauli = circuits.pauli->clone();
    }
  }
  const auto resume = [&](OpPassManager& nested) {
    if (circuits.regroup) {
      nested.addPass(qco::createCombineControlledGates(target));
    }
    auto pass = std::make_unique<CompileForTargetPass>(mapping, std::nullopt,
                                                       search.pipeline);
    pass->prepared_ = &other;
    nested.addPass(std::move(pass));
  };
  auto primary = failure();
  auto secondary = success();
  parallelFor(context, 0, alternative ? 2 : 1, [&](size_t i) {
    if (i == 0) {
      primary = mapCandidates(search, routed, mapping);
    } else {
      secondary = runAlternative(*alternative, resume);
    }
  });
  if (failed(primary)) {
    return signalPassFailure();
  }
  if (routed && prepared_ != nullptr) {
    // The outer search compares both sets of mapped routes.
    return;
  }
  auto& candidates = circuits.logical;
  if (routed) {
    const bool paired = succeeded(secondary) && !other.estimates.empty();
    const auto better = paired ? search.dominantRoute(other) : std::nullopt;
    const auto synthesizeAlternative = [&] {
      secondary = synthesizeCandidates(*alternative, other);
      if (succeeded(secondary)) {
        qco::selectCircuit(*alternative, other.circuits.logical,
                           /*preserveDepth=*/false);
      }
    };
    parallelFor(context, 0, paired && !better ? 2 : 1, [&](size_t i) {
      if (i == 0) {
        primary = synthesizeCandidates(moduleOp, search);
      } else {
        synthesizeAlternative();
      }
    });
    if (failed(primary)) {
      return signalPassFailure();
    }
    if (better) {
      // A detached route may fail to lower. In that case the estimate
      // that justified pruning no longer represents a usable circuit.
      if (*better != 0 && !candidates[*better - 1]) {
        synthesizeAlternative();
      } else {
        other.circuits.logical.push_back(std::exchange(alternative, {}));
      }
    }
  }
  if (alternative && succeeded(secondary)) {
    candidates.push_back(std::move(alternative));
  }
  qco::selectCircuit(moduleOp, candidates, /*preserveDepth=*/false);
  llvm::move(other.circuits.logical, std::back_inserter(candidates));
  // Only detached modules remain. Release them during export when the
  // caller can join the work before the compiler context is released.
  if (cleanup_ == nullptr) {
    parallelForEach(context, candidates,
                    [](auto& candidate) { candidate = {}; });
    return;
  }
  for (auto& candidate : candidates) {
    if (candidate) {
      cleanup_->async([discardedModule = std::move(candidate)]() mutable {
        discardedModule = {};
      });
    }
  }
}

void CompileForTargetPass::extendCandidates(Search& search) {
  auto moduleOp = getOperation();
  auto& circuits = search.circuits;
  // Clifford synthesis can expose or hide shared parities. Extend each
  // network once. Beyond one synthesis window, limit the extra work to
  // phase synthesis of the fully rewritten circuit.
  auto& candidates = circuits.logical;
  const auto networks = candidates.size();
  auto width = moduleOp->getAttrOfType<IntegerAttr>(mqt::kSourceQubitCountAttr);
  const bool expand =
      networks == 0 || !width ||
      width.getInt() <= qco::ResynthesizeCNOTPhaseOptions{}.maxQubits;
  // Generate each network's alternatives independently. Append them in
  // input order so the same candidate wins ties on every thread count.
  const size_t start = expand ? 0 : networks;
  SmallVector<SmallVector<OwningOpRef<ModuleOp>>, 1> variants(networks + 1 -
                                                              start);
  parallelFor(moduleOp.getContext(), 0, variants.size(), [&](size_t i) {
    const auto index = start + i;
    auto input = index == 0 ? moduleOp : *candidates[index - 1];
    variants[i] = qco::createCNOTPhaseCandidates(input, expand);
  });
  if (networks == 1 && expand && width && width.getInt() > 0 &&
      circuits.diagonal.empty() && !circuits.pauli && !circuits.connected &&
      !circuits.regroup && search.target.hasUniformOperationSupport() &&
      trials >= 2 && iterations != 0 &&
      qco::preferCliffordRewrite(moduleOp, *candidates.front(),
                                 variants.front(),
                                 static_cast<size_t>(width.getInt()))) {
    search.prioritizeRewrite = true;
    parallelForEach(moduleOp.getContext(), variants.front(),
                    [](auto& variant) { variant = {}; });
    variants.front().clear();
  }
  for (auto& group : variants) {
    for (auto& variant : group) {
      // Different rewrites can yield the same input to routing.
      if (llvm::none_of(candidates, [&](const auto& prior) {
            return OperationEquivalence::isEquivalentTo(
                *prior, *variant,
                OperationEquivalence::IgnoreLocations |
                    OperationEquivalence::IgnoreCommutativity);
          })) {
        candidates.push_back(std::move(variant));
      }
    }
  }
}

void CompileForTargetPass::Search::populateOptimizations(
    OpPassManager& pm, std::optional<qco::ControlGrouping> grouping,
    bool collectRoutes) {
  if (grouping) {
    if (features.simple && features.phase) {
      pm.addPass(mqt::createNormalizeGlobalPhases());
    }
    pm.addPass(qco::createCombineControlledGates(target, *grouping));
  }
  pm.addPass(mqt::createSimplifyQuantum());
  // Only calls and structured control flow can transfer constants across
  // blocks. Target preparation rejects unstructured branches.
  if (features.branches) {
    if (pipeline == TargetPipeline::Compile) {
      if (features.loops) {
        // Fold bounds and identity loops before applying the unroll budget.
        pm.addPass(createCanonicalizerPass(CanonicalizerPassOptions{
            .regionSimplifyLevel = GreedySimplifyRegionLevel::Disabled,
        }));
        pm.addPass(createSCCPPass());
        pm.addPass(qco::createUnrollLoopsForPayload());
      }
      pm.addPass(createSCCPPass());
      populateQCOCleanupPipeline(pm, /*shrinkQubitTensors=*/false);
    } else {
      pm.addPass(createCanonicalizerPass(CanonicalizerPassOptions{
          .regionSimplifyLevel = GreedySimplifyRegionLevel::Disabled,
      }));
    }
    pm.addPass(qco::createLegalizeControlFlow());
  }
  // Borrow before placement while allocations still prove clean states.
  if ((!features.simple || features.multiControlledX) &&
      !needsSitesForDecomposition(target)) {
    pm.addPass(
        grouping && collectRoutes
            ? qco::createDecomposeMultiControlledForRouting(target, circuits)
            : qco::createDecomposeMultiControlled(target));
  }
  if (target.hasDeviceConstraints()) {
    // Drop unused slots before placement checks target capacity.
    pm.addPass(mqt::createRemoveUnusedQubits());
    if (!features.simple || features.tensor) {
      pm.addPass(qtensor::createShrinkQTensorToFitPass());
    }
    // Keep intermediate SWAPs for routing unless the path is already fixed.
    pm.addPass(qco::createElidePermutations({
        .terminalOnly = !circuits.direct &&
                        target.connectivityKind() ==
                            CompilerTarget::Connectivity::Kind::Explicit,
    }));
  }
  pm.addPass(collectRoutes
                 ? qco::createResynthesizeCliffordForRouting(circuits)
                 : qco::createResynthesizeClifford({.useTarget = true}));
}

static void
populateTargetMapping(OpPassManager& pm, const CompilerTarget& target,
                      const MappingOptions& mapping, TargetPipeline pipeline,
                      std::optional<qco::RouteEstimate>* estimate = nullptr,
                      bool unroll = true) {
  if (target.hasDeviceConstraints() &&
      target.connectivityKind() ==
          CompilerTarget::Connectivity::Kind::AllToAll) {
    pm.addPass(qco::createPlacementPass());
    if (needsSitesForDecomposition(target)) {
      pm.addPass(qco::createDecomposeMultiControlled(target));
    }
  }
  pm.addPass(qco::createFuseTwoQubitGates(target));
  // U fusion shrinks runs before routing. Other bases can expand symbolic
  // runs, so emit them once during native synthesis, after cleanup.
  if (const auto basis = target.synthesisBasis();
      basis && basis->singleQubit == CompilerTarget::SingleQubitBasis::U) {
    pm.addPass(qco::createFuseSingleQubitUnitaryRuns(target));
  }
  // Keep native controlled U bodies; distribute other composites for lowering.
  if (unroll) {
    pm.addPass(mqt::createUnrollModifiers());
  }
  if (pipeline == TargetPipeline::Compile &&
      target.connectivityKind() ==
          CompilerTarget::Connectivity::Kind::Explicit) {
    qco::MappingPassOptions mappingOptions;
    mappingOptions.ntrials = mapping.trials.value_or(mappingOptions.ntrials);
    mappingOptions.niterations = mapping.iterations;
    mappingOptions.nlookahead = mapping.lookahead;
    mappingOptions.searchMemoryLimit = mapping.searchMemoryLimit;
    pm.addPass(estimate != nullptr
                   ? qco::createMappingPass(mappingOptions, *estimate)
                   : qco::createMappingPass(mappingOptions));
  }
}

void CompileForTargetPass::getDependentDialects(
    DialectRegistry& registry) const {
  OpPassManager pm(ModuleOp::getOperationName());
  pm.addPass(createInlinerPass({}, [](OpPassManager&) {}));
  populateQCOCleanupPipeline(pm, /*shrinkQubitTensors=*/false);
  // An attached device can schedule every target-dependent pass.
  const auto target =
      environment_
          ? environment_->target()
          : llvm::cantFail(CompilerTarget::create(
                2, CompilerTarget::Connectivity::fromCouplings({{0, 1}}),
                CompilerTarget::NativeOperations::unrestricted()));
  Search search{target, pipeline_, {.branches = true, .loops = true}, {}, {}};
  search.populateOptimizations(pm, qco::ControlGrouping{});
  if (!environment_) {
    populateTargetMapping(pm, target, {}, pipeline_);
    qco::populateTargetNativeSynthesisPipeline(pm);
  }
  pm.getDependentDialects(registry);
}

LogicalResult
CompileForTargetPass::lower(ModuleOp input, Search& search,
                            MutableArrayRef<OwningOpRef<ModuleOp>> discarded,
                            auto populate) {
  auto& candidates = search.circuits.logical;
  auto& estimates = search.estimates;
  auto* context = input.getContext();
  const bool primary = input == getOperation();
  const auto count = 1 + candidates.size();
  return failableParallelForEachN(context, 0, count, [&](size_t i) {
    const auto pipeline = [&](OpPassManager& pm) { populate(pm, i); };
    if (i == 0) {
      if (!primary) {
        return runAlternative(input, pipeline);
      }
      OpPassManager pm(ModuleOp::getOperationName());
      pipeline(pm);
      return runPipeline(pm, input);
    }
    auto& alternative = candidates[i - 1];
    if (!alternative) {
      if (i <= discarded.size()) {
        discarded[i - 1] = {};
      }
      return success();
    }
    if (failed(runAlternative(*alternative, pipeline))) {
      alternative = {};
      if (i < estimates.size()) {
        estimates[i].reset();
      }
    }
    return success();
  });
}

LogicalResult
CompileForTargetPass::mapCandidates(Search& search, bool routed,
                                    const MappingOptions& mapping) {
  auto& [target, pipeline, features, circuits, estimates, prioritizeRewrite] =
      search;
  auto& candidates = circuits.logical;
  auto moduleOp = getOperation();
  // CombineControlledGates can join modifier bodies. Inspect the result
  // once. Clifford, parity and permutation rewrites only add primitive gates.
  bool unroll = !features.simple || needsSitesForDecomposition(target);
  bool swaps = false;
  if (!unroll) {
    for (auto& op : mqt::getEntryPoint(moduleOp).front()) {
      swaps |= isa<qco::SWAPOp>(op);
      if (op.getNumRegions() != 0) {
        auto* gate = qco::getSingleTargetGate(dyn_cast<qco::CtrlOp>(op));
        unroll |= gate == nullptr || gate->getNumRegions() != 0;
      }
    }
  }
  // An explicit SWAP can help route the next gate. Also try carrying its
  // permutation in the layout when the target allows both choices.
  ModuleOp permuted;
  if (routed && swaps && !features.delay && target.hasUniformRoutingCosts()) {
    permuted = candidates.emplace_back(moduleOp.clone()).get();
  }
  auto shared = circuits.pauli.get();
  if (shared) {
    candidates.push_back(std::move(circuits.pauli));
  }
  auto originalMapping = mapping;
  if (prioritizeRewrite) {
    // Two starts score the placement and an independent alternative
    // without backward refinement. Keep unscored direct embeddings.
    originalMapping.trials = 2;
    originalMapping.iterations = 0;
  }
  const size_t originalCount = 1 + candidates.size();
  llvm::move(circuits.diagonal, std::back_inserter(candidates));
  const size_t diagonalEnd = 1 + candidates.size();
  if (circuits.connected) {
    candidates.push_back(std::move(circuits.connected));
  }
  // All routes in the original search must keep the same grouping.
  const bool compareGroups = static_cast<bool>(circuits.regroup);
  const size_t routeCount = 1 + candidates.size();
  // Give diagonal rewrites at most three starts. Keep ordinary trials intact.
  auto diagonalMapping = mapping;
  diagonalMapping.trials = std::min<size_t>(trials, 3);
  if (routed) {
    estimates.resize(routeCount);
  }
  const auto map = [&](OpPassManager& pm, size_t i) {
    auto input = i == 0 ? moduleOp : *candidates[i - 1];
    const bool diagonal = i >= originalCount && i < diagonalEnd;
    const bool optimize = diagonal || input == shared;
    if (optimize) {
      search.populateOptimizations(
          pm, qco::ControlGrouping{.preserveRuns = compareGroups});
    }
    if (input == permuted || (routed && !features.delay && diagonal)) {
      pm.addPass(qco::createElidePermutations());
    }
    populateTargetMapping(
        pm, target,
        i == 0 ? originalMapping : (diagonal ? diagonalMapping : mapping),
        pipeline, routed ? &estimates[i] : nullptr, unroll || optimize);
    if (!routed) {
      qco::populateTargetNativeSynthesisPipeline(pm);
    }
  };
  if (failed(lower(moduleOp, search, {}, map))) {
    return failure();
  }
  if (routed && prioritizeRewrite && dominates(estimates[1], estimates[0])) {
    qco::exchangeCircuits(moduleOp, *candidates.front());
    std::swap(estimates[0], estimates[1]);
  }
  return success();
}

LogicalResult CompileForTargetPass::synthesizeCandidates(ModuleOp moduleOp,
                                                         Search& search) {
  auto& estimates = search.estimates;
  auto& candidates = search.circuits.logical;
  // Let idle workers release discarded routes during native synthesis.
  SmallVector<OwningOpRef<ModuleOp>> discarded(candidates.size());
  for (auto [i, route] : llvm::enumerate(estimates)) {
    if (!route) {
      continue;
    }
    if (i != 0 && llvm::any_of(estimates, [&](const auto& other) {
          return dominates(other, route);
        })) {
      discarded[i - 1] = std::move(candidates[i - 1]);
      continue;
    }
    llvm::move(route->alternatives, std::back_inserter(candidates));
  }
  estimates.clear();
  return lower(moduleOp, search, discarded, [](OpPassManager& pm, size_t) {
    qco::populateTargetNativeSynthesisPipeline(pm);
  });
}

void populateTargetCompilationPipeline(OpPassManager& pm,
                                       const TargetEnvironment& environment,
                                       const MappingOptions& mapping) {
  pm.addPass(std::make_unique<CompileForTargetPass>(mapping, environment,
                                                    TargetPipeline::Compile));
  populateTargetMapping(pm, environment.target(), mapping,
                        TargetPipeline::Compile);
  pm.addPass(std::make_unique<FinalizeStagedTargetCompilationPass>());
}

void populateTargetSynthesisPipeline(OpPassManager& pm,
                                     const TargetEnvironment& environment,
                                     const MappingOptions& mapping) {
  pm.addPass(std::make_unique<CompileForTargetPass>(
      mapping, environment, TargetPipeline::Synthesize));
  populateTargetMapping(pm, environment.target(), mapping,
                        TargetPipeline::Synthesize);
  pm.addPass(std::make_unique<FinalizeStagedTargetCompilationPass>());
}

std::unique_ptr<Pass>
createCompileForTargetPass(const MappingOptions& mapping) {
  return std::make_unique<CompileForTargetPass>(mapping);
}

void addExportCompilation(OpPassManager& pm, const MappingOptions& mapping,
                          llvm::ThreadPoolTaskGroup* cleanup) {
  pm.addPass(std::make_unique<CompileForTargetPass>(
      mapping, std::nullopt, TargetPipeline::Compile, cleanup));
}

void registerTargetCompilationPasses() {
  static const auto REGISTERED = [] {
    PassRegistration<PrepareStagedTargetCompilationPass>();
    PassRegistration<FinalizeStagedTargetCompilationPass>();
    PassRegistration<CompileForTargetPass>();
    registerPass(createLowerResonatorCZPass);
    return true;
  }();
  static_cast<void>(REGISTERED);
}

llvm::Expected<CompilerTarget>
getPlacementTarget(const CompilerTarget& target) {
  return placementTarget(target, target.placeableSites());
}

} // namespace mlir
