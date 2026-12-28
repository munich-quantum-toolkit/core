/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Support/Passes.h"

#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Conversion/CBitToMemRef/CBitToMemRef.h"
#include "mqt/Dialect/CBit/IR/CBitOps.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/PayloadVersion.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/Transforms/Passes.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/IR/QCOInterfaces.h"
#include "mqt/Dialect/QCO/QCOUtils.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/DirectCallUtils.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QIR/Transforms/Passes.h"
#include "mqt/Dialect/QTensor/Transforms/Passes.h"
#include "mqt/Support/RandomSeed.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Debug/ExecutionContext.h"
#include "mlir/Debug/Observers/ActionProfiler.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/AnalysisManager.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/Timing.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Inliner.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <system_error>

using namespace mlir;

LogicalResult inlineHelpers(ModuleOp moduleOp, Pass& pass,
                            AnalysisManager analyses,
                            function_ref<bool(func::FuncOp)> needsInlining) {
  if (llvm::none_of(moduleOp.getOps<func::FuncOp>(), needsInlining)) {
    return success();
  }
  const auto canInline = [&](const Inliner::ResolvedCall& call) {
    auto target = dyn_cast<func::FuncOp>(
        call.targetNode->getCallableRegion()->getParentOp());
    return target && needsInlining(target);
  };
  const InlinerConfig config;
  Inliner inliner(moduleOp, analyses.getAnalysis<CallGraph>(), pass, analyses,
                  /*runPipelineHelper=*/{}, config, canInline);
  return inliner.doInlining();
}

LogicalResult
runWithPassManager(ModuleOp mod,
                   const function_ref<void(OpPassManager&)> populatePasses,
                   const StringRef errorMessage,
                   const CompilationOptions& options, bool preservesLayout) {
  PassManager pm(mod.getContext());
#ifdef NDEBUG
  pm.enableVerifier(false);
#endif
  populatePasses(pm);
  if (failed(runWithCompilationOptions(pm, mod, options, preservesLayout)) ||
      failed(verify(mod))) {
    return mod.emitError(errorMessage);
  }
  return success();
}

namespace {
/// Leave reusable quantum bodies for the OpenQASM 3 exporter.
struct InlinerForOpenQASM3 final
    : PassWrapper<InlinerForOpenQASM3, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InlinerForOpenQASM3)
  [[nodiscard]] StringRef getArgument() const override {
    return "inline-openqasm3-calls";
  }

protected:
  void runOnOperation() override {
    const auto needsInlining = [&](func::FuncOp f) {
      if (!f.isPrivate()) {
        return false;
      }
      // A void quantum subroutine returns exactly its borrowed wires in QCO.
      if (f.getNumArguments() == 0 ||
          f.getArgumentTypes() != f.getResultTypes()) {
        return true;
      }
      bool hasRegister = false;
      for (Type type : f.getArgumentTypes()) {
        if (isa<qco::QubitType>(type)) {
          continue;
        }
        if (!qco::isQubitTensor(type, 1) ||
            cast<RankedTensorType>(type).getDimSize(0) <= 0) {
          return true;
        }
        hasRegister = true;
      }
      if (hasRegister || !f.getBody().hasOneBlock()) {
        return false;
      }
      const auto calls =
          getAnalysis<qco::DirectCallInventory>().getCalls(f).size();
      if (calls <= 1) {
        return true;
      }
      auto gates = llvm::make_filter_range(
          f.front().without_terminator(),
          [](Operation& op) { return !op.hasTrait<OpTrait::ConstantLike>(); });
      if (llvm::hasSingleElement(gates)) {
        // A loop can hide an arbitrarily large body behind one operation.
        return gates.begin()->getNumRegions() == 0;
      }
      // MLIR moves the last use in place. Compare cloned gates with the
      // total number of SSA inputs and outputs removed at the call sites.
      const auto callSize = f.getNumArguments() + f.getNumResults();
      const auto limit = static_cast<unsigned>(callSize * calls / (calls - 1));
      return llvm::hasNItemsOrLess(gates, limit) &&
             llvm::all_of(gates, [](Operation& op) {
               auto gate = dyn_cast<qco::UnitaryOpInterface>(op);
               return gate && gate.getNumQubits() <= 2;
             });
    };
    if (failed(inlineHelpers(getOperation(), *this, getAnalysisManager(),
                             needsInlining))) {
      signalPassFailure();
    }
  }
};

struct InlinerForAdaptiveQIR final
    : PassWrapper<InlinerForAdaptiveQIR, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(InlinerForAdaptiveQIR)
  [[nodiscard]] StringRef getArgument() const override {
    return "inline-adaptive-calls";
  }

protected:
  void runOnOperation() override {
    const auto needsInlining = [](func::FuncOp f) {
      const auto unsupported = [](Type type) {
        auto reg = dyn_cast<MemRefType>(type);
        return isa<cbit::RegisterType>(type) ||
               (reg && !isa<qc::QubitType>(reg.getElementType()));
      };
      return f.isPrivate() &&
             (mqt::isUnitaryFunction(f) ||
              llvm::any_of(f.getArgumentTypes(), unsupported) ||
              llvm::any_of(f.getResultTypes(), unsupported) ||
              f.walk([](cbit::AllocOp) {
                 return WalkResult::interrupt();
               }).wasInterrupted());
    };
    if (failed(inlineHelpers(getOperation(), *this, getAnalysisManager(),
                             needsInlining))) {
      signalPassFailure();
    }
  }
};

// SCCP revisits callers as facts about a callee change. On long chains of
// calls that carry only qubits there are no classical facts to propagate.
struct PropagateCallConstants final
    : PassWrapper<PropagateCallConstants, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PropagateCallConstants)

  [[nodiscard]] StringRef getArgument() const override {
    return "quantum-propagate-call-constants";
  }
  [[nodiscard]] StringRef getDescription() const override {
    return "Run SCCP when classical values or control flow can affect QCO "
           "calls";
  }

protected:
  void runOnOperation() override {
    auto needsPropagation = [](Operation* op) {
      if (isa<BranchOpInterface, RegionBranchOpInterface>(op)) {
        return WalkResult::interrupt();
      }
      if (op->hasTrait<OpTrait::ConstantLike>()) {
        return WalkResult::advance();
      }
      auto function = dyn_cast<FunctionOpInterface>(op);
      const bool quantumOnly =
          function ? llvm::all_of(function.getArgumentTypes(),
                                  qco::isLinearQubitType)
                   : llvm::all_of(op->getResultTypes(), qco::isLinearQubitType);
      return quantumOnly ? WalkResult::advance() : WalkResult::interrupt();
    };
    if (!getOperation()
             .walk<WalkOrder::PreOrder>(needsPropagation)
             .wasInterrupted()) {
      markAllAnalysesPreserved();
      return;
    }
    OpPassManager propagation(ModuleOp::getOperationName());
    propagation.addPass(createSCCPPass());
    if (failed(runPipeline(propagation, getOperation()))) {
      signalPassFailure();
    }
  }
};
} // namespace

void registerMQTCompilerPasses() {
  static const auto REGISTERED = [] {
    registerTransformsPasses();
    PassRegistration<PropagateCallConstants>();
    PassRegistration<InlinerForAdaptiveQIR>();
    PassRegistration<InlinerForOpenQASM3>();
    registerConvertCBitToMemRef();
    qco::registerQCOPasses();
    mqt::registerMQTPasses();
    qc::registerQCPasses();
    qtensor::registerQTensorPasses();
    qir::registerQIRPasses();
    PassPipelineRegistration<>("mqt-qco-default",
                               "Run the default MQT QCO optimization pipeline.",
                               populateDefaultQCOOptimizationPipeline);
    PassPipelineRegistration<>(
        "quantum-ipo", "Optimize direct QCO calls while retaining helpers.",
        [](OpPassManager& pm) {
          pm.addPass(std::make_unique<PropagateCallConstants>());
          pm.addPass(qco::createQuantumArgumentPromotion());
          // Fold register traffic exposed at scalar call boundaries.
          pm.addPass(createCanonicalizerPass(CanonicalizerPassOptions{
              .regionSimplifyLevel = GreedySimplifyRegionLevel::Disabled,
              .filterDialects = {"qtensor"},
          }));
          pm.addPass(qco::createContextSensitiveSpecialization());
          pm.addPass(createSymbolDCEPass());
          // Shorten scratch lifetimes before extending them across calls.
          pm.addPass(mqt::createRemoveUnusedQubits());
          pm.addPass(qco::createAuxiliaryQubitHoisting());
          // Newly exposed scratch arguments start in |0>.
          pm.addPass(qco::createContextSensitiveSpecialization());
          pm.addPass(createSymbolDCEPass());
          pm.addPass(qco::createQuantumFunctionBoundaryCommutation(
              {.allowGateGrowth = true}));
        });
    PassPipelineRegistration<>(
        "mqt-qubit-reuse",
        "Prepare a QCO program for qubit reuse and reuse eligible qubits.",
        populateQubitReusePipeline);
    return true;
  }();
  static_cast<void>(REGISTERED);
}

void populateDefaultQCOOptimizationPipeline(OpPassManager& pm) {
  // Expose modifier bodies before fusion; simplify generated gates afterwards.
  pm.addPass(mqt::createSimplifyQuantum());
  pm.addPass(qco::createResynthesizeClifford());
  pm.addPass(qco::createMergeSingleQubitRotationGates());
  pm.addPass(qco::createCombineControlledGates());
  pm.addPass(mqt::createSimplifyQuantum());
  pm.addPass(mqt::createStructuredCanonicalizer(/*cseBetweenIterations=*/true));
  pm.addPass(qco::createResynthesizeCNOTPhase({.preserveDepth = true}));
  pm.addPass(mqt::createRemoveUnusedQubits());
}

void addOpenQASM3Inliner(OpPassManager& pm) {
  pm.addPass(std::make_unique<InlinerForOpenQASM3>());
}

void addAdaptiveQIRInliner(OpPassManager& pm) {
  pm.addPass(std::make_unique<InlinerForAdaptiveQIR>());
}

void populateQIRPreparationPipeline(OpPassManager& pm,
                                    mqt::PayloadSpecAttr payload) {
  const bool base = payload.getFormat().getProfile() == mqt::QIR_BASE_PROFILE;
  if (base) {
    pm.addPass(createInlinerPass({}, [](OpPassManager&) {}));
  } else {
    addAdaptiveQIRInliner(pm);
  }
  // Compiled input has normalized phases; QCToQIR normalizes exposed ones.
  pm.addPass(mqt::createUnrollModifiers());
  if (base) {
    qco::UnrollLoopsForPayloadOptions options;
    llvm::raw_string_ostream stream(options.payloadSpec);
    stream << payload;
    pm.addPass(qco::createUnrollLoopsForPayload(options));
  }
}

void populateQubitReusePipeline(OpPassManager& pm) {
  pm.addPass(qco::createMeasurementLifting());
  pm.addPass(qco::createReplaceClassicalControls());
  pm.addPass(qco::createRemoveDeadGates());
  pm.addPass(qco::createReuseQubits());
}

llvm::Error parseModulePassPipeline(StringRef pipeline, OpPassManager& pm) {
  registerMQTCompilerPasses();
  auto passes = pipeline.trim();
  auto [anchor, body] = passes.split('(');
  if (anchor.rtrim() == ModuleOp::getOperationName()) {
    if (!body.consume_back(")")) {
      return llvm::createStringError(std::errc::invalid_argument,
                                     "unclosed builtin.module pass pipeline");
    }
    passes = body;
  }
  std::string diagnostics;
  llvm::raw_string_ostream errorStream(diagnostics);
  if (failed(parsePassPipeline(passes, pm, errorStream))) {
    return llvm::createStringError(
        std::make_error_code(std::errc::invalid_argument),
        "failed to parse pass pipeline '" + pipeline + "': " + diagnostics);
  }
  return llvm::Error::success();
}

LogicalResult runPassPipeline(ModuleOp mod, const StringRef pipeline,
                              const CompilationOptions& options,
                              const TargetEnvironment* environment,
                              bool preservesLayout) {
  PassManager pm(mod.getContext());
  if (auto error = parseModulePassPipeline(pipeline, pm)) {
    return mod.emitError(llvm::toString(std::move(error)));
  }
  if (environment != nullptr) {
    attachTargetEnvironment(mod, *environment);
  }
  return runWithCompilationOptions(pm, mod, options, preservesLayout);
}

namespace {

/// Forward output to a buffered stream and ignore flushes.
///
/// tracing::ActionProfiler flushes its stream after each event. With a file,
/// each flush is a system call. On large circuits, these calls make tracing
/// several times slower and add their cost to the traced durations. Remove this
/// class when the profiler no longer flushes after each event.
class FlushIgnoringStream final : public llvm::raw_ostream {
public:
  explicit FlushIgnoringStream(llvm::raw_ostream& os)
      : raw_ostream(/*unbuffered=*/true), os_(os) {}

private:
  void write_impl(const char* ptr, size_t size) override {
    os_.write(ptr, size);
  }
  [[nodiscard]] uint64_t current_pos() const override { return os_.tell(); }

  llvm::raw_ostream& os_;
};

} // namespace

llvm::Error
withActionTrace(MLIRContext& context, const CompilationOptions& options,
                function_ref<llvm::Error(const CompilationOptions&)> run) {
  if (!options.traceFile) {
    return run(options);
  }
  if (context.hasActionHandler()) {
    return llvm::createStringError(
        std::errc::invalid_argument,
        "tracing requires a context without an existing action handler");
  }
  const auto path = options.traceFile->string();
  std::error_code error;
  llvm::raw_fd_ostream stream(path, error);
  if (error) {
    return llvm::createStringError(error, "failed to open trace file '%s': %s",
                                   path.c_str(), error.message().c_str());
  }
  auto stepOptions = options;
  stepOptions.traceFile.reset();
  FlushIgnoringStream traceStream(stream);
  auto result = [&] {
    tracing::ActionProfiler profiler(traceStream);
    tracing::ExecutionContext executionContext;
    executionContext.registerObserver(&profiler);
    context.registerActionHandler(std::move(executionContext));
    const llvm::scope_exit clearHandler(
        [&] { context.registerActionHandler(nullptr); });
    return run(stepOptions);
  }();
  // raw_fd_ostream must not close stdout.
  if (path == "-") {
    stream.flush();
  } else {
    stream.close();
  }
  if (!stream.has_error()) {
    return result;
  }
  error = stream.error();
  stream.clear_error();
  return llvm::joinErrors(
      std::move(result),
      llvm::createStringError(error, "failed to write trace file '%s': %s",
                              path.c_str(), error.message().c_str()));
}

LogicalResult runWithCompilationOptions(PassManager& pm, ModuleOp moduleOp,
                                        const CompilationOptions& options,
                                        bool preservesLayout) {
  if (options.traceFile) {
    auto result = failure();
    if (auto error =
            withActionTrace(*moduleOp.getContext(), options,
                            [&](const CompilationOptions& passOptions) {
                              result = runWithCompilationOptions(
                                  pm, moduleOp, passOptions, preservesLayout);
                              return llvm::Error::success();
                            })) {
      moduleOp.emitError(llvm::toString(std::move(error)));
      return failure();
    }
    return result;
  }
  // Embedders need not register command-line options.
  if (llvm::cl::getRegisteredOptions().contains("mlir-print-ir-before-all") &&
      failed(applyPassManagerCLOptions(pm))) {
    return failure();
  }
  if (llvm::cl::getRegisteredOptions().contains("mlir-timing")) {
    applyDefaultTimingPassManagerCLOptions(pm);
  }
  if (!preservesLayout) {
    moduleOp->removeAttr(mqt::kLayoutAttr);
  }
  if (options.enableTiming) {
    pm.enableTiming();
  }
  if (options.enableStatistics) {
    pm.enableStatistics();
  }
  // Nested pipelines inherit the outer input contract. Restore the caller's
  // module even when a pass fails.
  const bool markInputs = !options.qubitsInitiallyZero &&
                          !moduleOp->hasAttr(mqt::ARBITRARY_QUBIT_INPUTS_ATTR);
  if (markInputs) {
    moduleOp->setAttr(mqt::ARBITRARY_QUBIT_INPUTS_ATTR,
                      UnitAttr::get(moduleOp.getContext()));
  }
  auto previous = moduleOp->getAttr(COMPILATION_SEED_ATTR);
  const auto restoreOptions = llvm::scope_exit([&] {
    if (markInputs) {
      moduleOp->removeAttr(mqt::ARBITRARY_QUBIT_INPUTS_ATTR);
    }
    if (previous) {
      moduleOp->setAttr(COMPILATION_SEED_ATTR, previous);
    } else {
      moduleOp->removeAttr(COMPILATION_SEED_ATTR);
    }
  });
  if (options.seed) {
    moduleOp->setAttr(
        COMPILATION_SEED_ATTR,
        Builder(moduleOp.getContext())
            .getI64IntegerAttr(std::bit_cast<int64_t>(*options.seed)));
  }
  return pm.run(moduleOp);
}

void populateQCStructuralCleanupPipeline(OpPassManager& pm) {
  pm.addPass(mqt::createStructuredCanonicalizer(/*cseBetweenIterations=*/true));
  pm.addPass(mqt::createRemoveUnusedQubits());
  pm.addPass(qc::createShrinkQubitRegistersPass());
  pm.addPass(createSymbolDCEPass());
}

void populateQCCleanupPipeline(OpPassManager& pm) {
  pm.addPass(mqt::createPromoteClassicalMemory({.deferOutputFolding = true}));
  pm.addPass(mqt::createNormalizeGlobalPhases());
  populateQCStructuralCleanupPipeline(pm);
}

void populateQCOCleanupPipeline(OpPassManager& pm, bool shrinkQubitTensors) {
  pm.addPass(mlir::mqt::createSimplifyClassicalControl());
  pm.addPass(mqt::createPromoteClassicalMemory({.deferOutputFolding = true}));
  pm.addPass(mqt::createNormalizeGlobalPhases());
  pm.addPass(mqt::createRemoveUnusedQubits({.canonicalize = true}));
  if (shrinkQubitTensors) {
    pm.addPass(qtensor::createShrinkQTensorToFitPass());
  }
  pm.addPass(createSymbolDCEPass());
}

void populateQIRCleanupPipeline(OpPassManager& pm, QIRProfile profile) {
  // Region simplification dominates large programs; qir-cleanup erases the
  // unreachable blocks that folded branches leave behind.
  pm.addPass(createCanonicalizerPass(mqt::localRewriteConfig()));
  pm.addPass(createCSEPass());
  pm.addPass(createMem2Reg());
  pm.addPass(qir::createQIRCleanupPass());
  pm.addPass(qir::createQIRSetAttributesAndMetadata({profile}));
}

void populateJeffCleanupPipeline(OpPassManager& pm) {
  pm.addPass(mqt::createStructuredCanonicalizer());
  pm.addPass(createCSEPass());
}

[[nodiscard]] LogicalResult runQCCleanupPipeline(ModuleOp mod) {
  return runWithPassManager(mod, populateQCCleanupPipeline,
                            "failed to run the QC cleanup pipeline");
}

[[nodiscard]] LogicalResult runQCOCleanupPipeline(ModuleOp mod) {
  if (failed(runWithPassManager(
          mod, [](OpPassManager& pm) { populateQCOCleanupPipeline(pm); },
          "failed to run the QCO cleanup pipeline"))) {
    return failure();
  }
  return qco::verifyLinearity(mod);
}

[[nodiscard]] LogicalResult runQIRCleanupPipeline(ModuleOp mod,
                                                  QIRProfile profile) {
  return runWithPassManager(
      mod, [&](OpPassManager& pm) { populateQIRCleanupPipeline(pm, profile); },
      "failed to run the QIR cleanup pipeline");
}

[[nodiscard]] LogicalResult runJeffCleanupPipeline(ModuleOp moduleOp) {
  return runWithPassManager(moduleOp, populateJeffCleanupPipeline,
                            "failed to run the jeff cleanup pipeline");
}
