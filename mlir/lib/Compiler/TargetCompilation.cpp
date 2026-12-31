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

#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/Target.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Conversion/QCOToQC/QCOToQC.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/LegalizePayloadControlFlow.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/MQT/Utils/Parameters.h"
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
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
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
  std::optional<std::string> name;
  if (const auto targetName = target.name()) {
    name = targetName->str();
  }
  return CompilerTarget::create(std::move(sites), std::move(connectivity),
                                std::move(native), target.durationUnit(),
                                std::move(name), target.dt());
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
static LogicalResult
prepareLayout(ModuleOp moduleOp, size_t maxQubits, func::FuncOp entry,
              ArrayRef<Operation*> roots,
              std::optional<size_t> firstAncilla = std::nullopt) {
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
    if (!size || *size <= 0 || std::cmp_greater(*size, maxQubits - count)) {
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
  for (auto [i, op, size] : llvm::enumerate(roots, sizes)) {
    if (i == firstAncilla) {
      auto layout =
          mqt::getCircuitLayout(moduleOp, static_cast<int64_t>(count));
      if (failed(layout)) {
        return failure();
      }
      layout->inputCount = offset;
      moduleOp->setAttr(mqt::kLayoutAttr,
                        layout->toAttr(moduleOp.getContext()));
    }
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

LogicalResult recordSourceQubitLayout(ModuleOp moduleOp, size_t maxQubits) {
  SmallVector<Operation*> roots;
  moduleOp.walk([&](Operation* op) {
    if (isa<qco::AllocOp, qtensor::AllocOp>(op) ||
        op->hasAttr(mqt::kSourceQubitIndicesAttr)) {
      roots.push_back(op);
    }
  });
  return prepareLayout(moduleOp, maxQubits, mqt::getEntryPoint(moduleOp),
                       roots);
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

enum class TargetPipeline : uint8_t { Auto, PrepareOnly, Compile, Synthesize };

// Inspect after inlining and refresh control flow after folding.
struct CircuitFeatures {
  bool simple = false;
  bool measurement = false;
  bool multiControlledX = false;
  bool phase = false;
  bool branches = false;
  bool loops = false;
  bool delay = false;
  bool tensor = false;
  bool freshInputs = false;
};

/// Prepare, synthesize or compile for the attached target environment.
class CompileForTargetPass final
    : public PassWrapper<CompileForTargetPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CompileForTargetPass)

  CompileForTargetPass(const CompileForTargetPass& other)
      : PassWrapper(other), pipeline_(other.pipeline_),
        cleanup_(other.cleanup_), output_(other.output_) {}

  explicit CompileForTargetPass(
      const MappingOptions& mapping = {}, bool preserve = false,
      TargetPipeline pipeline = TargetPipeline::Auto,
      llvm::ThreadPoolTaskGroup* cleanup = nullptr,
      std::optional<ProgramFormat> output = std::nullopt)
      : pipeline_(pipeline), cleanup_(cleanup), output_(output) {
    preserveUnitary = preserve;
    if (mapping.trials) {
      trials = *mapping.trials;
    }
    iterations = mapping.iterations;
    lookahead = mapping.lookahead;
  }

  [[nodiscard]] StringRef getArgument() const override {
    return pipeline_ == TargetPipeline::Auto ? "mqt-compile-for-target"
                                             : StringRef{};
  }
  [[nodiscard]] StringRef getDescription() const override {
    return "Compile QCO for the attached mqt.target_env and keep it as the "
           "execution target";
  }

  void getDependentDialects(DialectRegistry& registry) const override;

protected:
  void runOnOperation() override {
    auto moduleOp = getOperation();
    auto& analysis = getAnalysis<TargetEnvironmentAnalysis>();
    if (pipeline_ != TargetPipeline::Auto) {
      if (analysis.requireTarget() == nullptr) {
        return signalPassFailure();
      }
      const auto environment = analysis.environment();
      return prepare(environment, pipeline_, /*compare=*/false);
    }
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
    // The first nested pass must see the routing target, even on a flat
    // circuit.
    const bool routed = moduleOp->getAttr(mqt::TargetEnvAttr::name) != original;
    if (routed) {
      getAnalysisManager().invalidate({});
    }
    prepare(*working, pipeline, compare);
    if (routed) {
      moduleOp->setAttr(mqt::TargetEnvAttr::name, original);
    }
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
    bool hasScratch = false;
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
      if (allocation && !gateSet) {
        if (operation->hasAttr(mqt::kSourceQubitIndicesAttr)) {
          operation->emitError(
              "layout preparation requires input without source tags");
          return WalkResult::interrupt();
        }
        if (operation->getParentOp() == entry) {
          roots.push_back(operation);
        } else {
          hasScratch = true;
        }
      } else if (allocation) {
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
    if (!gateSet) {
      if (hasStatic || hasScratch) {
        moduleOp->removeAttr(mqt::kSourceQubitCountAttr);
      } else if (failed(prepareLayout(moduleOp, target.numSites(), entry,
                                      roots))) {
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
    if (hasScratch && entry && entry.getBody().hasOneBlock()) {
      const auto firstAncilla = roots.size();
      const auto format = environment.payloadSpecification().compilerOutput();
      qco::hoistScratchQubits(entry, roots,
                              format != ProgramFormat::QIRBase &&
                                  format != ProgramFormat::IQMJSON &&
                                  target.supportsOperation("reset", 1, 0));
      if (failed(prepareLayout(moduleOp, target.numSites(), entry, roots,
                               firstAncilla))) {
        return signalPassFailure();
      }
    }
    if (failed(mqt::verifyEntryBlockQuantumAllocations(moduleOp))) {
      return signalPassFailure();
    }
    if (!gateSet && !environment.supportsIndexedQubits() &&
        failed(resolveQubitRegisters(moduleOp, target.numSites()))) {
      return signalPassFailure();
    }
    optimize(target, pipeline, compare,
             output_ && !preserveUnitary && !hasStatic && entry &&
                 entry.getNumResults() != 0);
  }

  void optimize(const CompilerTarget& target, TargetPipeline pipeline,
                bool compare, bool freshInputs);
  struct Search {
    ModuleOp input;
    const CompilerTarget& target;
    TargetPipeline pipeline;
    CircuitFeatures features;
    qco::RoutingCandidates circuits;
    bool speculative = false;
    SmallVector<OwningOpRef<ModuleOp>> trees;

    void populateOptimizations(OpPassManager& pm,
                               OwningOpRef<ModuleOp>* grouping,
                               bool collectRoutes = false);
  };
  LogicalResult runCandidate(ModuleOp input, auto populate);
  bool placeIndexed(const Search& search);
  [[nodiscard]] bool canPrioritize(const Search& search) const {
    const auto& circuits = search.circuits;
    return trials >= 2 && iterations != 0 && !circuits.flips &&
           circuits.diagonal.empty() && !circuits.pauli &&
           !circuits.connected && search.target.hasUniformOperationSupport();
  }
  // Returns whether the Clifford rewrite merits priority during routing.
  bool extendCandidates(Search& search);
  LogicalResult lowerCandidates(Search& search, bool compare,
                                bool prioritizeRewrite);

  TargetPipeline pipeline_;
  llvm::ThreadPoolTaskGroup* cleanup_;
  // Set for a direct export without verification. Only such a program can
  // rely on fresh inputs.
  std::optional<ProgramFormat> output_;
  Option<bool> preserveUnitary{
      *this, "preserve-unitary",
      llvm::cl::desc("Keep relative phases before measurement and reset"),
      llvm::cl::init(false)};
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
    getAnalysisManager().invalidate({});
    OpPassManager pm(ModuleOp::getOperationName());
    pm.addPass(std::make_unique<CompileForTargetPass>(
        MappingOptions{}, /*preserve=*/true, TargetPipeline::PrepareOnly));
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
    qco::populateTargetNativeSynthesisPipeline(pm, /*preserveUnitary=*/false);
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

// Only compilation can skip memory promotion for scalar angles and
// returned registers. Direct device export needs a closed circuit.
static CircuitFeatures inspectCircuit(ModuleOp moduleOp, bool allowClassical,
                                      bool allowSites = false) {
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!entry || !entry.getBody().hasOneBlock() ||
      (!allowClassical &&
       (entry.getNumArguments() != 0 || entry.getNumResults() != 0)) ||
      llvm::any_of(entry.getArgumentTypes(),
                   [](Type type) { return !type.isF64(); }) ||
      !llvm::hasSingleElement(*moduleOp.getBody())) {
    return {};
  }
  CircuitFeatures features;
  auto result = entry.walk([&](Operation* op) {
    if (allowClassical && isa<qco::ResetOp, qco::DelayOp, qco::MeasureOp,
                              qco::BarrierOp, cbit::StoreOp>(op)) {
      features.measurement |= isa<qco::MeasureOp>(op);
      features.delay |= isa<qco::DelayOp>(op);
      return WalkResult::advance();
    }
    // A controlled X on scalar wires needs decomposition, but introduces
    // neither classical memory nor control flow.
    if (auto ctrl = dyn_cast<qco::CtrlOp>(op); allowClassical && ctrl &&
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
              return allowClassical &&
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
            .Default([&](Operation* other) {
              return (allowClassical && mqt::isScalarArithmetic(other)) ||
                     (allowSites && isa<qco::StaticOp>(other)) ||
                     isa<func::FuncOp, func::ReturnOp, arith::ConstantOp,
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
         inspectCircuit(moduleOp, /*allowClassical=*/false,
                        /*allowSites=*/true)
             .simple;
}

LogicalResult CompileForTargetPass::runCandidate(ModuleOp input,
                                                 auto populate) {
  if (input == getOperation()) {
    OpPassManager pm(ModuleOp::getOperationName());
    populate(pm);
    return runPipeline(pm, input);
  }
  // Speculative pipelines must not leak diagnostics or break linearity.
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

/// Track wires whose computational basis value alone affects the result.
static void removeReadoutPhases(Block& block, bool beforeSynthesis) {
  llvm::SmallDenseSet<Value, 8> measured;
  IRRewriter rewriter(block.getParentOp()->getContext());
  for (auto& op : llvm::make_early_inc_range(llvm::reverse(block))) {
    if (isa<qco::MeasureOp, qco::ResetOp>(op)) {
      measured.insert(op.getOperand(0));
      continue;
    }
    if (measured.empty() || op.getNumResults() == 0) {
      continue;
    }
    const auto count = llvm::count_if(op.getResults(), [&](Value v) {
      return measured.erase(v) && v.hasOneUse();
    });
    if (std::cmp_not_equal(count, op.getNumResults()) ||
        !op.getDiscardableAttrs().empty()) {
      continue;
    }
    auto ctrl = dyn_cast<qco::CtrlOp>(op);
    auto* body = qco::getSingleTargetGate(ctrl);
    if (body != nullptr && !body->getDiscardableAttrs().empty()) {
      continue;
    }
    const bool diagonal = qco::isDiagonalSingleQubitGate(&op) ||
                          isa<qco::RZZOp>(op) ||
                          qco::isDiagonalSingleQubitGate(body);
    if (!diagonal && !isa<qco::XOp, qco::YOp, qco::SWAPOp, qco::iSWAPOp>(op) &&
        !isa_and_present<qco::XOp, qco::YOp>(body)) {
      continue;
    }
    auto inputs = cast<qco::UnitaryOpInterface>(op).getInputQubits();
    measured.insert(inputs.begin(), inputs.end());
    if (diagonal) {
      // A phase on a control can still fuse across a controlled flip
      // unless the entire flip belongs to the readout permutation.
      if (beforeSynthesis && inputs.size() == 1) {
        auto producer = inputs.front().getDefiningOp<qco::CtrlOp>();
        if (producer &&
            llvm::is_contained(producer.getControlsOut(), inputs.front())) {
          continue;
        }
      }
      rewriter.replaceOp(&op, inputs);
    } else if (beforeSynthesis && ctrl) {
      for (Value control : ctrl.getControlsOut()) {
        auto* user = *control.user_begin();
        if (qco::isDiagonalSingleQubitGate(user)) {
          rewriter.replaceOp(user, control);
        }
      }
    }
  }
}

void CompileForTargetPass::optimize(const CompilerTarget& target,
                                    TargetPipeline pipeline, bool compare,
                                    bool freshInputs) {
  auto moduleOp = getOperation();
  Search search{moduleOp, target, pipeline, {}, {}, false, {}};
  auto& features = search.features;
  if (pipeline != TargetPipeline::PrepareOnly) {
    features = inspectCircuit(moduleOp, /*allowClassical=*/true);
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
  features.freshInputs = freshInputs;
  auto entry = mqt::getEntryPoint(moduleOp);
  if (entry &&
      (features.branches ||
       (freshInputs && !entry.front().getOps<qco::CtrlOp>().empty()))) {
    qco::simplifyKnownControls(entry.front(), freshInputs);
  }
  const bool readout =
      !preserveUnitary && features.simple && features.measurement;
  if (readout) {
    removeReadoutPhases(entry.front(), /*beforeSynthesis=*/true);
  }
  auto& circuits = search.circuits;
  const bool explicitGraph =
      target.connectivityKind() == CompilerTarget::Connectivity::Kind::Explicit;
  if (output_ == ProgramFormat::QIRAdaptive && features.loops &&
      explicitGraph && placeIndexed(search)) {
    return;
  }
  OwningOpRef<ModuleOp> reversed;
  if (compare && explicitGraph && features.simple &&
      features.multiControlledX) {
    reversed = qco::reverseControls(moduleOp);
  }
  // Inlining exposes rotations in separate calls. Quantum simplification
  // can break up their CNOT trees.
  const auto optimizeBranch = [&](Search& branch) {
    if (compare &&
        (explicitGraph || !target.supports(CompilerTarget::GateKind::RZZ))) {
      branch.circuits = qco::prepareRotations(
          branch.input, explicitGraph ? &target : nullptr);
    }
    const bool explore = compare && !branch.circuits.direct;
    return runCandidate(branch.input, [&](OpPassManager& pm) {
      auto* output = explore && branch.input == moduleOp
                         ? &branch.circuits.controls
                         : nullptr;
      branch.populateOptimizations(pm, output, explore && explicitGraph);
    });
  };
  if (failed(optimizeBranch(search))) {
    return signalPassFailure();
  }
  // Keep the existing grouping when the two transformations compete.
  const bool reordered = reversed && !circuits.controls;
  auto& alternative = reordered ? reversed : circuits.controls;
  auto* context = moduleOp.getContext();

  // Each grouping can expose different Clifford and phase rewrites.
  Search other{
      alternative.get(), target, pipeline, features, {}, reordered, {},
  };
  const auto extend = [&](Search& branch) {
    return compare && !branch.circuits.direct && extendCandidates(branch);
  };
  bool prioritizeRewrite = false;
  bool ready = false;
  parallelFor(context, 0, alternative ? 2 : 1, [&](size_t i) {
    if (i == 0) {
      prioritizeRewrite = extend(search);
    } else {
      ready = succeeded(optimizeBranch(other));
    }
  });

  // When the second grouping offers both a shorter network and a flip
  // tree, spend the full routing budget on those two choices. Keep a
  // speculative route for the original grouping in case it maps better.
  if (ready && other.circuits.flips && canPrioritize(search)) {
    auto width =
        moduleOp->getAttrOfType<IntegerAttr>(mqt::kSourceQubitCountAttr);
    search.speculative =
        width && width.getInt() > 0 &&
        qco::preferShorterNetwork(moduleOp, other.input, circuits.logical,
                                  static_cast<size_t>(width.getInt()));
  }
  auto primary = failure();
  auto secondary = failure();
  parallelFor(context, 0, ready ? 2 : 1, [&](size_t i) {
    if (i == 0) {
      primary = lowerCandidates(search, compare, prioritizeRewrite);
    } else {
      secondary = lowerCandidates(other, compare, extend(other));
    }
  });
  if (failed(primary)) {
    return signalPassFailure();
  }

  auto& candidates = circuits.logical;
  const auto ordinary = candidates.size();
  if (succeeded(secondary)) {
    candidates.push_back(std::move(alternative));
    llvm::move(other.circuits.logical, std::back_inserter(candidates));
    llvm::move(other.trees, std::back_inserter(search.trees));
  }
  // Score each reversal against the same native winner. The cheapest one
  // may increase depth while another improves every metric.
  auto choices = ArrayRef(candidates);
  const size_t count = reordered ? ordinary : choices.size();
  qco::selectCircuit(moduleOp, choices.take_front(count),
                     /*preserveDepth=*/false);
  // Bound flip-tree depth by the best ordinary route across both groupings.
  qco::selectCircuit(moduleOp, search.trees, /*preserveDepth=*/true);
  auto extra = choices.drop_front(count);
  if (readout) {
    const auto cleanup = [](ModuleOp circuit) {
      removeReadoutPhases(mqt::getEntryPoint(circuit).front(),
                          /*beforeSynthesis=*/false);
    };
    cleanup(moduleOp);
    for (const auto& candidate : extra) {
      cleanup(*candidate);
    }
  }
  qco::selectNativeImprovement(moduleOp, extra);
  if (pipeline == TargetPipeline::Compile && features.simple &&
      !features.delay && !mqt::usesVirtualCZ(moduleOp)) {
    qco::improveFidelity(moduleOp, target);
  }
  llvm::move(search.trees, std::back_inserter(candidates));
  if (reversed) {
    candidates.push_back(std::move(reversed));
  }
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

bool CompileForTargetPass::extendCandidates(Search& search) {
  auto moduleOp = search.input;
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
  const bool prioritizeRewrite =
      networks == 1 && expand && width && width.getInt() > 0 &&
      !circuits.controls && canPrioritize(search) &&
      qco::preferShorterNetwork(moduleOp, *candidates.front(), variants.front(),
                                static_cast<size_t>(width.getInt()));
  if (prioritizeRewrite) {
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
  return prioritizeRewrite;
}

void CompileForTargetPass::Search::populateOptimizations(
    OpPassManager& pm, OwningOpRef<ModuleOp>* grouping, bool collectRoutes) {
  if (features.simple && features.phase) {
    pm.addPass(mqt::createNormalizeGlobalPhases());
  }
  pm.addPass(grouping != nullptr
                 ? qco::createCombineControlledGatesForRouting(*grouping)
                 : qco::createCombineControlledGates({.useTarget = true}));
  // Combining native gates can produce angles outside a discrete gate set.
  if (target.synthesisBasis()) {
    pm.addPass(mqt::createSimplifyQuantum());
  }
  // Only calls and structured control flow can transfer constants across
  // blocks. Target preparation rejects unstructured branches.
  if (features.branches) {
    if (pipeline == TargetPipeline::Compile) {
      if (features.loops) {
        // Fold bounds and identity loops before applying the unroll budget.
        pm.addPass(mqt::createStructuredCanonicalizer());
        pm.addPass(createSCCPPass());
        pm.addPass(qco::createUnrollLoopsForPayload());
      }
      pm.addPass(createSCCPPass());
      populateQCOCleanupPipeline(pm, /*shrinkQubitTensors=*/false);
    } else {
      pm.addPass(mqt::createStructuredCanonicalizer());
    }
    pm.addPass(qco::createLegalizeControlFlow());
  }
  // Borrow before placement while allocations still prove clean states.
  if ((!features.simple || features.multiControlledX) &&
      !needsSitesForDecomposition(target)) {
    // Reversed controls receive only one routing attempt.
    pm.addPass(collectRoutes && !speculative
                   ? qco::createDecomposeMultiControlledForRouting(
                         grouping, &circuits.flips)
                   : qco::createDecomposeMultiControlled({.useTarget = true}));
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

static void populateTargetMapping(
    OpPassManager& pm, const CompilerTarget& target,
    const qco::MappingPassOptions& mapping, TargetPipeline pipeline,
    std::optional<qco::RouteEstimate>* estimate = nullptr, bool unroll = true) {
  if (target.hasDeviceConstraints() &&
      target.connectivityKind() ==
          CompilerTarget::Connectivity::Kind::AllToAll) {
    pm.addPass(qco::createPlacementPass());
    if (needsSitesForDecomposition(target)) {
      pm.addPass(qco::createDecomposeMultiControlled({.useTarget = true}));
    }
  }
  pm.addPass(qco::createFuseTwoQubitGates({.useTarget = true}));
  // U fusion shrinks runs before routing. Other bases can expand symbolic
  // runs, so emit them once during native synthesis, after cleanup.
  if (const auto basis = target.synthesisBasis();
      basis && basis->singleQubit == CompilerTarget::SingleQubitBasis::U) {
    pm.addPass(qco::createFuseSingleQubitUnitaryRuns({.useTarget = true}));
  }
  // Keep native controlled U bodies; distribute other composites for lowering.
  if (unroll) {
    pm.addPass(mqt::createUnrollModifiers());
  }
  if (pipeline == TargetPipeline::Compile &&
      target.connectivityKind() ==
          CompilerTarget::Connectivity::Kind::Explicit) {
    pm.addPass(estimate != nullptr ? qco::createMappingPass(mapping, *estimate)
                                   : qco::createMappingPass(mapping));
  }
}

// Try to keep counted loops over a register on an explicit coupling graph.
// Synthesize for a routing target that permits every site pair, then check
// each gate at the sites it reaches. The routing target stays attached so
// that export keeps the runtime indices.
bool CompileForTargetPass::placeIndexed(const Search& search) {
  auto moduleOp = search.input;
  auto env =
      moduleOp->getAttrOfType<mqt::TargetEnvAttr>(mqt::TargetEnvAttr::name);
  if (!moduleOp->hasAttr(mqt::kSourceQubitCountAttr) ||
      env.getRoutingTarget()) {
    return false;
  }
  // Unrolling a short loop costs less than indexing at runtime.
  const auto sweep = moduleOp.walk([](qtensor::ExtractOp extract) {
    auto loop = dyn_cast<scf::ForOp>(extract->getParentOp());
    if (!loop || getConstantIntValue(extract.getIndex())) {
      return WalkResult::advance();
    }
    auto trips = mqt::getExactConstantTripCount(loop);
    return trips && trips->uge(16) ? WalkResult::interrupt()
                                   : WalkResult::advance();
  });
  if (!sweep.wasInterrupted()) {
    return false;
  }
  const auto& payload = getAnalysis<TargetEnvironmentAnalysis>()
                            .environment()
                            .payloadSpecification();
  if (payload.compilerOutput() != ProgramFormat::QIRAdaptive ||
      !payload.versionRange()->contains(llvm::VersionTuple(2, 1)) ||
      !payload.supportsUnrestricted("qir.arrays") ||
      !payload.supportsUnrestricted("qir.int-computations") ||
      !payload.supportsUnrestricted(ProgramCapability::COUNTED_ITERATION) ||
      !payload.supportsUnrestricted(ProgramCapability::FORWARD_BRANCHING)) {
    return false;
  }
  const auto& target = search.target;
  using Capability = CompilerTarget::OperationCapability;
  SmallVector<Capability> basis;
  for (const auto& op : target.operations()) {
    if (op.arity().kind() != Capability::Arity::Kind::Fixed) {
      continue;
    }
    if (op.arity().value() < 2 && op.siteTuples().empty()) {
      basis.push_back(op);
    } else if (op.arity().value() == 2) {
      if (op.name() != op.canonicalName() || !op.fixedParameters().empty() ||
          !op.parameterBounds().empty()) {
        return false;
      }
      basis.push_back(llvm::cantFail(
          Capability::create(op.name().str(), 2, op.numParameters())));
    }
  }
  using Native = CompilerTarget::NativeOperations;
  const auto native =
      target.nativeOperationsKind() == Native::Kind::Unrestricted
          ? Native::unrestricted()
          : Native::fromOperations(basis);
  auto routing = CompilerTarget::create(
      {target.sites().begin(), target.sites().end()},
      CompilerTarget::Connectivity::allToAll(), native, target.durationUnit());
  if (!routing) {
    llvm::consumeError(routing.takeError());
    return false;
  }
  if (!routing->synthesisBasis() ||
      routing->supportsOperation("gphase", 0, 1) !=
          target.supportsOperation("gphase", 0, 1)) {
    return false;
  }
  OwningOpRef<ModuleOp> candidate(moduleOp.clone());
  (*candidate)
      ->setAttr(
          mqt::TargetEnvAttr::name,
          env.withRoutingTarget(routing->materialize(*moduleOp.getContext())));
  // The synthesis pipeline neither unrolls loops nor routes.
  Search indexed{
      *candidate, *routing, TargetPipeline::Synthesize, search.features, {},
      true,       {},
  };
  const auto populate = [&](OpPassManager& pm) {
    indexed.populateOptimizations(pm, nullptr);
    populateTargetMapping(pm, *routing, {}, indexed.pipeline);
    qco::populateTargetNativeSynthesisPipeline(pm, preserveUnitary,
                                               search.features.freshInputs);
  };
  if (failed(runCandidate(*candidate, populate)) ||
      failed(qco::orientIndexedGates(*candidate, target))) {
    return false;
  }
  qco::exchangeCircuits(moduleOp, *candidate);
  return true;
}

void CompileForTargetPass::getDependentDialects(
    DialectRegistry& registry) const {
  OpPassManager pm(ModuleOp::getOperationName());
  pm.addPass(createInlinerPass({}, [](OpPassManager&) {}));
  populateQCOCleanupPipeline(pm, /*shrinkQubitTensors=*/false);
  // An attached device can schedule every target-dependent pass.
  const auto target = llvm::cantFail(CompilerTarget::create(
      2, CompilerTarget::Connectivity::fromCouplings({{0, 1}}),
      CompilerTarget::NativeOperations::unrestricted()));
  const auto pipeline = TargetPipeline::Compile;
  Search search{
      {}, target, pipeline, {.branches = true, .loops = true}, {}, false, {},
  };
  search.populateOptimizations(pm, nullptr);
  if (pipeline_ != TargetPipeline::PrepareOnly) {
    populateTargetMapping(pm, target, {}, pipeline);
    qco::populateTargetNativeSynthesisPipeline(pm);
  }
  pm.getDependentDialects(registry);
}

LogicalResult CompileForTargetPass::lowerCandidates(Search& search,
                                                    bool compare,
                                                    bool prioritizeRewrite) {
  auto& [moduleOp, target, pipeline, features, circuits, speculative, flips] =
      search;
  compare = compare && !circuits.direct;
  const bool routed =
      compare &&
      target.connectivityKind() == CompilerTarget::Connectivity::Kind::Explicit;
  prioritizeRewrite &= !speculative;
  auto& candidates = circuits.logical;
  if (speculative) {
    // Spend the speculative trials on a single logical network.
    qco::selectCircuit(moduleOp, candidates, /*preserveDepth=*/false);
    candidates.clear();
  }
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
  enum class Plan : uint8_t {
    Input,
    Logical,
    Elide,
    Pauli,
    Flips,
    Diagonal,
    Drop,
  };
  struct Route {
    Plan plan = Plan::Input;
    OwningOpRef<ModuleOp> candidate;
    std::optional<qco::RouteEstimate> estimate;

    // Cleanup can reverse close estimates. Require a depth lead as well.
    [[nodiscard]] bool dominates(const Route& other) const {
      return estimate && other.estimate &&
             estimate->twoQubitGates + other.estimate->fusionMargin <
                 other.estimate->twoQubitGates &&
             estimate->twoQubitDepth < other.estimate->twoQubitDepth;
    }
  };
  SmallVector<Route, 4> routes(1);
  const auto enqueue = [&](Plan plan, auto& group) {
    for (auto& candidate : group) {
      routes.emplace_back(plan, std::move(candidate));
    }
    group.clear();
  };
  if (!speculative) {
    enqueue(Plan::Logical, candidates);
    // An explicit SWAP can help route the next gate. Also try carrying its
    // permutation in the layout when the target allows both choices.
    if (routed && swaps && !features.delay && target.hasUniformRoutingCosts()) {
      routes.emplace_back(Plan::Elide, OwningOpRef<ModuleOp>(moduleOp.clone()));
    }
    if (circuits.pauli) {
      routes.emplace_back(Plan::Pauli, std::move(circuits.pauli));
    }
    if (circuits.flips) {
      routes.emplace_back(Plan::Flips, std::move(circuits.flips));
    }
    enqueue(Plan::Diagonal, circuits.diagonal);
    if (circuits.connected) {
      routes.emplace_back(Plan::Logical, std::move(circuits.connected));
    }
  }
  auto* context = moduleOp.getContext();
  const auto lower = [&](auto populate) {
    return failableParallelForEach(context, routes, [&](Route& route) {
      const auto run = [&](OpPassManager& pm) { populate(pm, route); };
      if (route.plan == Plan::Input) {
        return runCandidate(moduleOp, run);
      }
      // Idle workers release discarded modules during native synthesis.
      if (route.plan == Plan::Drop ||
          failed(runCandidate(*route.candidate, run))) {
        route = {.plan = Plan::Drop};
      }
      return success();
    });
  };
  auto* grouping = circuits.controls ? &circuits.controls : nullptr;
  const auto synthesize = [&](OpPassManager& pm, Route&) {
    qco::populateTargetNativeSynthesisPipeline(pm, preserveUnitary,
                                               features.freshInputs);
  };
  const auto map = [&](OpPassManager& pm, Route& route) {
    const bool diagonal = route.plan == Plan::Diagonal;
    const bool optimize =
        diagonal || route.plan == Plan::Pauli || route.plan == Plan::Flips;
    if (optimize) {
      search.populateOptimizations(pm, grouping);
    }
    if (route.plan == Plan::Elide || (routed && !features.delay && diagonal)) {
      pm.addPass(qco::createElidePermutations());
    }
    qco::MappingPassOptions options;
    options.ntrials = circuits.direct ? 1 : trials.getValue();
    options.niterations = iterations;
    options.nlookahead = lookahead;
    if (route.plan == Plan::Input && prioritizeRewrite) {
      // Score two starts without backward refinement.
      options.ntrials = 2;
      options.niterations = 0;
    } else if (diagonal || speculative) {
      options.ntrials = std::min<size_t>(trials, 3);
    }
    populateTargetMapping(pm, target, options, pipeline,
                          routed ? &route.estimate : nullptr,
                          unroll || optimize);
    if (!routed) {
      synthesize(pm, route);
    }
  };
  if (failed(lower(map))) {
    return failure();
  }
  if (routed) {
    // The prioritized Clifford rewrite is the first logical alternative.
    if (prioritizeRewrite && routes[1].dominates(routes.front())) {
      qco::exchangeCircuits(moduleOp, *routes[1].candidate);
      std::swap(routes.front().estimate, routes[1].estimate);
    }
    for (auto& route : routes) {
      if (!route.estimate) {
        continue;
      }
      if (route.plan != Plan::Input &&
          llvm::any_of(routes, [&](const Route& other) {
            return other.plan != Plan::Flips && other.dominates(route);
          })) {
        route.plan = Plan::Drop;
        continue;
      }
      auto& group = route.plan == Plan::Flips ? flips : candidates;
      llvm::move(route.estimate->alternatives, std::back_inserter(group));
    }
    enqueue(Plan::Logical, candidates);
    enqueue(Plan::Flips, flips);
    if (failed(lower(synthesize))) {
      return failure();
    }
  }
  for (auto& route : routes) {
    if (route.candidate) {
      auto& group = route.plan == Plan::Flips ? flips : candidates;
      group.push_back(std::move(route.candidate));
    }
  }
  return success();
}

std::unique_ptr<Pass> createLowerForTargetPass(const MappingOptions& mapping,
                                               bool preserveUnitary) {
  return std::make_unique<CompileForTargetPass>(mapping, preserveUnitary,
                                                TargetPipeline::Compile);
}

std::unique_ptr<Pass>
createSynthesizeForTargetPass(const MappingOptions& mapping) {
  return std::make_unique<CompileForTargetPass>(mapping, /*preserve=*/true,
                                                TargetPipeline::Synthesize);
}

std::unique_ptr<Pass> createCompileForTargetPass(const MappingOptions& mapping,
                                                 bool preserveUnitary) {
  return std::make_unique<CompileForTargetPass>(mapping, preserveUnitary);
}

void addExportCompilation(OpPassManager& pm, const CompilationOptions& options,
                          llvm::ThreadPoolTaskGroup* cleanup,
                          ProgramFormat output) {
  // Verification compares arbitrary inputs even for programs with readout.
  pm.addPass(std::make_unique<CompileForTargetPass>(
      options.mapping, options.preserveUnitary, TargetPipeline::Auto, cleanup,
      options.verify ? std::nullopt : std::optional{output}));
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
