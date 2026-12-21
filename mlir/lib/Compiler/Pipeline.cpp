/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/TargetCompilation.h"
#include "mqt/Compiler/TargetEnvironment.h"
#include "mqt/Compiler/Verification.h"
#include "mqt/Conversion/JeffToQCO/JeffToQCO.h"
#include "mqt/Conversion/QCOToJeff/QCOToJeff.h"
#include "mqt/Conversion/QCOToQC/QCOToQC.h"
#include "mqt/Conversion/QCToQCO/QCToQCO.h"
#include "mqt/Conversion/QCToQIR/QCToQIR.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/MQT/IR/QubitLayout.h"
#include "mqt/Dialect/MQT/Transforms/GlobalPhaseNormalization.h"
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Dialect/QCO/IR/QCOOps.h"
#include "mqt/Dialect/QCO/Transforms/Passes.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QCO/Utils/Verification.h"
#include "mqt/Dialect/QTensor/Transforms/Passes.h"
#include "mqt/Support/Passes.h"
#include "mqt/Target/OpenQASM/TranslateQCToOpenQASM.h"

#include "ActionTrace.h"
#include "Diagnostics.h"
#include "Export.h"
#include "ProgramAccess.h"
#include "ResonatorRouting.h"
#include "TerminalReadout.h"

#include "jeff/Translation/Serialize.hpp"
#include "kj/array.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

using llvm::createStringError;
using llvm::Expected;

namespace mlir {

[[nodiscard]] static LogicalResult runQCOTransformPasses(
    ModuleOp mod, llvm::function_ref<void(OpPassManager&)> populatePasses,
    StringRef failureMessage, const CompilationOptions& options = {},
    bool preservesLayout = false) {
  OwningOpRef<ModuleOp> reference(options.verify ? mod.clone() : ModuleOp{});
  if (failed(runWithPassManager(mod, populatePasses, failureMessage, options,
                                preservesLayout))) {
    return failure();
  }
  return reference
             ? verifyCompilation(*reference, mod, options.verificationTolerance)
             : qco::verifyLinearity(mod);
}

/// Lower quantum modifiers and convert QC to QIR.
static void populateQCToQIRPipeline(OpPassManager& pm, QIRProfile profile) {
  pm.addPass(mqt::createUnrollModifiers());
  pm.addPass(mqt::createLowerQuantumModifiers());
  if (profile == QIRProfile::Adaptive) {
    pm.addPass(mqt::createPromoteClassicalMemory());
  }
  pm.addPass(createQCToQIR(QCToQIROptions{.profile = profile}));
}

/// Convert QCO to QC and expand virtual resonator couplings.
static void
populateQCOToQCPipeline(OpPassManager& pm,
                        const TargetEnvironment* environment = nullptr,
                        bool scalarizeViews = false) {
  pm.addPass(createQCOToQC({.scalarizeViews = scalarizeViews}));
  if (environment == nullptr ||
      environment->target().supportsOperation("move", 2, 0)) {
    pm.addPass(createLowerResonatorCZPass());
  }
}

/// Expand unitary calls in modifiers and convert QCO to `jeff`.
static void populateQCOToJeffPipeline(OpPassManager& pm) {
  pm.addPass(mqt::createUnrollModifiers());
  pm.addPass(createQCOToJeff());
}

//===----------------------------------------------------------------------===//
// QCProgram
//===----------------------------------------------------------------------===//

LogicalResult QCProgram::cleanup() { return runQCCleanupPipeline(mod()); }

LogicalResult QCProgram::normalizeGlobalPhases() {
  return mqt::normalizeGlobalPhases(mod());
}

/// Export native QC as the program type of the selected output format.
template <typename T>
static FailureOr<T> exportAs(QCProgram qc, ProgramFormat output) {
  auto exported = exportQCProgram(std::move(qc), output);
  if (failed(exported)) {
    return failure();
  }
  return std::move(std::get<T>(*exported));
}

FailureOr<OpenQASMProgram> QCProgram::intoOpenQASM3() && {
  return exportAs<OpenQASMProgram>(std::move(*this), ProgramFormat::OpenQASM3);
}

FailureOr<IQMJSONProgram>
QCProgram::intoIQMJSON(const CompilerTarget& target) && {
  attachTargetEnvironment(
      mod(), TargetEnvironment(
                 target, llvm::cantFail(PayloadSpecification::forProgramFormat(
                             ProgramFormat::IQMJSON))));
  return exportAs<IQMJSONProgram>(std::move(*this), ProgramFormat::IQMJSON);
}

FailureOr<OpenQASMProgram> QCProgram::intoOpenQASM2() && {
  return exportAs<OpenQASMProgram>(std::move(*this), ProgramFormat::OpenQASM2);
}

FailureOr<QIRProgram> QCProgram::intoQIR(QIRProfile profile) && {
  auto storage = std::move(*this).releaseStorage();
  if (failed(runWithPassManager(
          *storage.mod,
          [profile](OpPassManager& pm) {
            populateQCToQIRPipeline(pm, profile);
          },
          "failed to convert QC to QIR"))) {
    return failure();
  }
  return QIRProgram(std::move(storage), profile);
}

//===----------------------------------------------------------------------===//
// QCOProgram
//===----------------------------------------------------------------------===//

LogicalResult QCOProgram::cleanup() { return runQCOCleanupPipeline(mod()); }

LogicalResult QCOProgram::normalizeGlobalPhases() {
  if (failed(mqt::normalizeGlobalPhases(mod()))) {
    return failure();
  }
  return qco::verifyLinearity(mod());
}

LogicalResult QCOProgram::runPassPipeline(std::string_view pipeline,
                                          const CompilationOptions& options,
                                          const TargetEnvironment* environment,
                                          bool preservesLayout) {
  if (options.verify) {
    return mod().emitError(
        "compilation verification requires a compilation pipeline");
  }
  registerTargetCompilationPasses();
  if (failed(::runPassPipeline(mod(), pipeline, options, environment,
                               preservesLayout))) {
    return failure();
  }
  return qco::verifyLinearity(mod());
}

LogicalResult QCOProgram::mergeSingleQubitRotationGates() {
  return runQCOTransformPasses(
      mod(),
      [](OpPassManager& pm) {
        pm.addPass(qco::createMergeSingleQubitRotationGates());
      },
      "failed to merge single-qubit rotation gates");
}

LogicalResult QCOProgram::fuseSingleQubitUnitaryRuns(std::string_view basis) {
  qco::FuseSingleQubitUnitaryRunsOptions options;
  options.basis = basis;
  return runQCOTransformPasses(
      mod(),
      [&options](OpPassManager& pm) {
        pm.addPass(qco::createFuseSingleQubitUnitaryRuns(options));
      },
      "failed to fuse single-qubit unitary runs");
}

LogicalResult QCOProgram::unrollQuantumLoops(int64_t factor) {
  qco::QuantumLoopUnrollOptions options;
  options.unrollFactor = factor;
  return runQCOTransformPasses(
      mod(),
      [&options](OpPassManager& pm) {
        pm.addNestedPass<func::FuncOp>(qco::createQuantumLoopUnroll(options));
      },
      "failed to unroll quantum loops");
}

LogicalResult QCOProgram::liftHadamards() {
  return runQCOTransformPasses(
      mod(),
      [](OpPassManager& pm) { pm.addPass(qco::createHadamardLifting()); },
      "failed to lift Hadamard gates");
}

LogicalResult QCOProgram::reuseQubits() {
  return runQCOTransformPasses(
      mod(), [](OpPassManager& pm) { pm.addPass(qco::createReuseQubits()); },
      "failed to reuse qubits");
}

LogicalResult QCOProgram::runQubitReusePipeline() {
  return runQCOTransformPasses(mod(), populateQubitReusePipeline,
                               "failed to run the qubit reuse pipeline");
}

LogicalResult QCOProgram::decomposeMultiControlled(uint64_t minQubits) {
  return runQCOTransformPasses(
      mod(),
      [minQubits](OpPassManager& pm) {
        // Keep unused qubits available as ancillas.
        populateQCOCleanupPipeline(pm, /*shrinkQubitTensors=*/false);
        populateDecomposeMultiControlledPipeline(pm, minQubits);
      },
      "failed to decompose multi-controlled gates");
}

LogicalResult QCOProgram::compileForTarget(const TargetEnvironment& environment,
                                           const CompilationOptions& options) {
  return runQCOTransformPasses(
      mod(),
      [&](OpPassManager& pm) {
        attachTargetEnvironment(mod(), environment);
        pm.addPass(createCompileForTargetPass(options.mapping,
                                              options.preserveUnitary));
      },
      "failed to compile the QCO program for the target", options,
      /*preservesLayout=*/true);
}

LogicalResult
QCOProgram::synthesizeForTarget(const TargetEnvironment& environment,
                                const CompilationOptions& options) {
  return runQCOTransformPasses(
      mod(),
      [&](OpPassManager& pm) {
        attachTargetEnvironment(mod(), environment);
        pm.addPass(createSynthesizeForTargetPass(options.mapping));
      },
      "failed to synthesize the QCO program for the target", options, true);
}

FailureOr<QCProgram> QCOProgram::intoQC() && {
  auto storage = std::move(*this).releaseStorage();
  if (failed(runWithPassManager(
          *storage.mod, [](OpPassManager& pm) { populateQCOToQCPipeline(pm); },
          "failed to convert QCO to QC", {},
          /*preservesLayout=*/true))) {
    return failure();
  }
  return QCProgram(std::move(storage));
}

FailureOr<JeffProgram> QCOProgram::intoJeff() && {
  auto storage = std::move(*this).releaseStorage();
  if (failed(runWithPassManager(*storage.mod, populateQCOToJeffPipeline,
                                "failed to convert QCO to jeff", {},
                                /*preservesLayout=*/true))) {
    return failure();
  }
  return JeffProgram(std::move(storage));
}

//===----------------------------------------------------------------------===//
// JeffProgram
//===----------------------------------------------------------------------===//

JeffProgram JeffProgram::copy() const { return JeffProgram(cloneStorage()); }

LogicalResult JeffProgram::cleanup() { return runJeffCleanupPipeline(mod()); }

LogicalResult JeffProgram::toMessage(capnp::MessageBuilder& message) const {
  return serialize(mod(), message);
}

std::vector<std::byte> JeffProgram::toBytes() const {
  const auto serialized = serialize(mod());
  const auto bytes = serialized.asBytes();
  std::vector<std::byte> result(bytes.size());
  std::memcpy(result.data(), bytes.begin(), bytes.size());
  return result;
}

LogicalResult JeffProgram::write(const std::filesystem::path& path) const {
  if (failed(serializeToFile(mod(), path.string()))) {
    mod().emitError() << "failed to write jeff file '" << path.string() << "'";
    return failure();
  }
  return success();
}

FailureOr<QCOProgram> JeffProgram::intoQCO() && {
  auto storage = std::move(*this).releaseStorage();
  auto moduleOp = *storage.mod;
  if (failed(runWithPassManager(
          moduleOp, [](OpPassManager& pm) { pm.addPass(createJeffToQCO()); },
          "failed to convert jeff to QCO"))) {
    return failure();
  }
  if (failed(qco::verifyLinearity(moduleOp))) {
    return failure();
  }
  return QCOProgram(std::move(storage));
}

//===----------------------------------------------------------------------===//
// QIRProgram
//===----------------------------------------------------------------------===//

QIRProgram::QIRProgram(Storage storage, QIRProfile profile)
    : Program(std::move(storage)), profile_(profile) {}

QIRProgram QIRProgram::copy() const { return {cloneStorage(), profile_}; }

LogicalResult QIRProgram::cleanup() {
  return runQIRCleanupPipeline(mod(), profile_);
}

QIRProfile QIRProgram::profile() const noexcept { return profile_; }

//===----------------------------------------------------------------------===//
// Pipeline
//===----------------------------------------------------------------------===//

/// Return the QIR profile of a QIR-based output format.
static QIRProfile qirProfile(ProgramFormat output) {
  return output == ProgramFormat::QIRAdaptive ? QIRProfile::Adaptive
                                              : QIRProfile::Base;
}

void populateExportPreparationPipeline(OpPassManager& pm, ProgramFormat output,
                                       bool dropEntryPhase,
                                       MLIRContext& context) {
  switch (output) {
  case ProgramFormat::OpenQASM3:
    pm.addPass(mqt::createPromoteClassicalMemory());
    pm.addPass(qc::createPrepareOpenQASMExport());
    break;
  case ProgramFormat::OpenQASM2: {
    // Constant call arguments can supply loop bounds. OpenQASM 2 has no loops
    // or modifiers.
    pm.addPass(qc::createPrepareOpenQASMExport({.openqasm2 = true}));
    qco::UnrollLoopsForPayloadOptions options;
    llvm::raw_string_ostream(options.payloadSpec)
        << llvm::cantFail(PayloadSpecification::forProgramFormat(output))
               .materialize(context);
    pm.addPass(qco::createUnrollLoopsForPayload(options));
    pm.addPass(mqt::createUnrollModifiers());
    pm.addPass(mqt::createLowerQuantumModifiers());
    break;
  }
  case ProgramFormat::QIRBase:
  case ProgramFormat::QIRAdaptive:
  case ProgramFormat::IQMJSON:
    populateQIRPreparationPipeline(
        pm, llvm::cantFail(PayloadSpecification::forProgramFormat(
                               output == ProgramFormat::QIRAdaptive
                                   ? ProgramFormat::QIRAdaptive
                                   : ProgramFormat::QIRBase))
                .materialize(context));
    break;
  default:
    return;
  }
  if (output == ProgramFormat::OpenQASM2 || output == ProgramFormat::IQMJSON ||
      dropEntryPhase) {
    pm.addPass(mqt::createNormalizeGlobalPhases({.dropEntryPhase = true}));
  }
}

/// Return whether prepared QC lowers to QIR for the output format.
static bool lowersToQIR(ProgramFormat output) {
  return output == ProgramFormat::QIRBase ||
         output == ProgramFormat::QIRAdaptive ||
         output == ProgramFormat::IQMJSON;
}

/// Prepare QC for direct export. QIR lowering handles target phase policy.
static void populateExportPipeline(OpPassManager& pm, ProgramFormat output,
                                   const TargetEnvironment* environment,
                                   MLIRContext& context) {
  const bool dropEntryPhase = output == ProgramFormat::OpenQASM3 &&
                              environment != nullptr &&
                              environment->dropsGlobalPhases();
  populateExportPreparationPipeline(pm, output, dropEntryPhase, context);
  if (lowersToQIR(output)) {
    populateQCToQIRPipeline(pm, qirProfile(output));
  }
}

/// Wrap or translate an exported module as the selected output program.
static FailureOr<CompilerProgram>
finishExport(ProgramAccess::Storage storage, ProgramFormat output,
             const TargetEnvironment* environment,
             size_t* extraBits = nullptr) {
  switch (output) {
  case ProgramFormat::Jeff:
    return CompilerProgram(JeffProgram(std::move(storage)));
  case ProgramFormat::QC:
    // Keep verified independent gates ahead of readout before native frontends
    // replace them with opaque calls. Preserve resources and routing metadata.
    scheduleTerminalReadout(*storage.mod);
    return CompilerProgram(QCProgram(std::move(storage)));
  case ProgramFormat::OpenQASM2:
  case ProgramFormat::OpenQASM3: {
    auto source = qc::emitOpenQASM(*storage.mod, output, extraBits);
    if (failed(source)) {
      return failure();
    }
    return CompilerProgram(OpenQASMProgram(std::move(*source)));
  }
  default:
    break;
  }
  QIRProgram qir(std::move(storage), qirProfile(output));
  if (output != ProgramFormat::IQMJSON) {
    return CompilerProgram(std::move(qir));
  }
  if (environment == nullptr) {
    return qir.module().emitError("IQM JSON requires a target environment");
  }
  auto source = exportIQMJSON(qir.module(), environment->target());
  if (failed(source)) {
    return failure();
  }
  return CompilerProgram(std::move(*source));
}

FailureOr<CompilerProgram> finishQCExport(QCProgram qc, ProgramFormat output,
                                          const TargetEnvironment& environment,
                                          const CompilationOptions& options,
                                          size_t* extraBits) {
  const auto lower = [&](OpPassManager& pm) {
    populateQCToQIRPipeline(pm, qirProfile(output));
  };
  if (lowersToQIR(output) &&
      failed(runWithPassManager(qc.module(), lower,
                                "failed to export compiled QC", options))) {
    return failure();
  }
  return finishExport(ProgramAccess::release(std::move(qc)), output,
                      &environment, extraBits);
}

FailureOr<CompilerProgram> exportQCProgram(QCProgram qc, ProgramFormat output,
                                           const CompilationOptions& options) {
  auto moduleOp = qc.module();
  const TargetEnvironmentAnalysis attached(moduleOp);
  const TargetEnvironment* environment = nullptr;
  if (moduleOp->hasAttr(mqt::TargetEnvAttr::name)) {
    if (!attached) {
      return moduleOp.emitError(attached.error());
    }
    environment = &attached.environment();
  }
  if (failed(runWithPassManager(
          moduleOp,
          [&](OpPassManager& pm) {
            populateExportPipeline(pm, output, environment,
                                   *moduleOp.getContext());
          },
          "failed to export compiled QC", options))) {
    return failure();
  }
  return finishExport(ProgramAccess::release(std::move(qc)), output,
                      environment);
}

static void populateImport(OpPassManager& pm, const CompilerInput& program,
                           bool discardLayout) {
  if (std::holds_alternative<QCProgram>(program)) {
    pm.addPass(createQCToQCO());
  } else if (std::holds_alternative<JeffProgram>(program)) {
    // External `jeff` input need not be linear.
    pm.addPass(createJeffToQCO({.discardLayout = discardLayout}));
    pm.addPass(qco::createVerifyQCOProgram());
  }
}

/// Parse custom passes into the pipeline that will run, before opening a trace.
static llvm::Error
populateOptimizations(OpPassManager& pm, ProgramFormat output,
                      std::optional<std::string_view> custom) {
  if (output == ProgramFormat::QIRAdaptive) {
    addAdaptiveQIRInliner(pm);
  } else if (output == ProgramFormat::QIRBase ||
             output == ProgramFormat::OpenQASM2 ||
             output == ProgramFormat::OpenQASM3) {
    pm.addPass(createInlinerPass({}, [](OpPassManager&) {}));
  }
  // Optimizations need promoted classical values, not compact storage.
  populateQCOCleanupPipeline(pm, /*shrinkQubitTensors=*/false);
  if (!custom) {
    // The default optimizations end canonicalized; only compact storage.
    populateDefaultQCOOptimizationPipeline(pm);
    pm.addPass(qtensor::createShrinkQTensorToFitPass());
    pm.addPass(createSymbolDCEPass());
  } else {
    registerTargetCompilationPasses();
    if (auto error = parseModulePassPipeline(*custom, pm)) {
      return error;
    }
    pm.addPass(qco::createVerifyQCOProgram());
    populateQCOCleanupPipeline(pm);
  }
  return llvm::Error::success();
}

// A positional export can replace the QCO checkpoint only if no source
// wire was dropped or reordered during optimization.
static bool preservesSourceOrder(ModuleOp moduleOp) {
  auto count = moduleOp->getAttrOfType<IntegerAttr>(mqt::kSourceQubitCountAttr);
  auto entry = mqt::getEntryPoint(moduleOp);
  if (!count || !entry || !entry.getBody().hasOneBlock()) {
    return false;
  }
  int64_t next = 0;
  for (auto& op : entry.front()) {
    if (auto slots =
            op.getAttrOfType<DenseI64ArrayAttr>(mqt::kSourceQubitIndicesAttr)) {
      for (const auto slot : slots.asArrayRef()) {
        if (slot != next++) {
          return false;
        }
      }
    }
  }
  return next == count.getInt();
}

static FailureOr<QCOProgram> reimport(ModuleOp source,
                                      const CompilerProgram& output) {
  if (const auto* qc = std::get_if<QCProgram>(&output)) {
    return qc->copy().intoQCO();
  }
  auto parsed =
      QCProgram::fromOpenQASMString(std::get<OpenQASMProgram>(output).source());
  if (!parsed) {
    return emitError(source.getLoc(), "failed to re-import compiled OpenQASM: ")
           << llvm::toString(parsed.takeError());
  }
  return std::move(*parsed).intoQCO();
}

/// Compile in one pass manager unless verification needs the QCO boundaries.
///
/// The pass manager verifies the result, and after each pass when assertions
/// are enabled. QCO results are also checked for linearity.
[[nodiscard]] static FailureOr<CompilerProgram>
runDefaultPipelineImpl(CompilerInput program, ProgramFormat output,
                       const TargetEnvironment* environment,
                       OpPassManager& pipeline, bool recordLayout,
                       const CompilationOptions& options) {
  if (output == ProgramFormat::QCImport) {
    return CompilerProgram(std::move(std::get<QCProgram>(program)));
  }
  const bool openQASMOutput =
      output == ProgramFormat::OpenQASM2 || output == ProgramFormat::OpenQASM3;
  auto moduleOp = std::visit(&Program::module, program);
  std::optional<llvm::ThreadPoolTaskGroup> cleanup;
  // Target compilation composes input layouts. Untargeted optimization
  // invalidates them.
  const bool preservesLayout =
      environment != nullptr || output == ProgramFormat::QCO;
  // Target compilation inlines and flattens many structured inputs, so decide
  // the device export after it.
  const bool deferExport =
      output == ProgramFormat::OpenQASM3 && environment != nullptr;
  bool flatDeviceExport = false;
  OwningOpRef<ModuleOp> reference;
  bool tagged = false;
  if (options.verify) {
    if (!std::holds_alternative<QCOProgram>(program) &&
        failed(runWithPassManager(
            moduleOp,
            [&](OpPassManager& pm) {
              populateImport(pm, program, /*discardLayout=*/false);
            },
            "failed to prepare verification input", options,
            /*preservesLayout=*/true))) {
      return failure();
    }
    reference = moduleOp.clone();
    // Placement records its own layout. Untargeted cleanup can also remove
    // an idle wire between active wires, so label the slots before cleanup.
    if (recordLayout && !moduleOp->hasAttr(mqt::kLayoutAttr) &&
        !moduleOp->hasAttr(mqt::kSourceQubitCountAttr)) {
      if (failed(recordSourceQubitLayout(
              moduleOp, qco::VerificationOptions{}.limits.maxQubits))) {
        return failure();
      }
      tagged = moduleOp->hasAttr(mqt::kSourceQubitCountAttr);
    }
  }
  if (environment != nullptr) {
    attachTargetEnvironment(moduleOp, *environment);
  }
  const auto populateExport = [&](OpPassManager& pm) {
    if (output == ProgramFormat::QCOOptimized) {
      return;
    }
    if (output == ProgramFormat::Jeff) {
      populateQCOToJeffPipeline(pm);
      populateJeffCleanupPipeline(pm);
      return;
    }
    // Native synthesis already applied the phase policy. These circuits
    // have no functions to inline, classical storage or resonators to lower.
    if (flatDeviceExport) {
      pm.addPass(createQCOToQC());
      return;
    }
    populateQCOToQCPipeline(pm, environment,
                            openQASMOutput && environment == nullptr);
    populateExportPipeline(pm, output, environment, *moduleOp.getContext());
    if (openQASMOutput) {
      populateQCStructuralCleanupPipeline(pm);
    }
  };
  const auto populate = [&](OpPassManager& pm) {
    pm = std::move(pipeline);
    if (output == ProgramFormat::QCO) {
      return;
    }
    if (environment != nullptr) {
      if (moduleOp.getContext()->isMultithreadingEnabled()) {
        cleanup.emplace(moduleOp.getContext()->getThreadPool());
      }
      addExportCompilation(pm, options, cleanup ? &*cleanup : nullptr);
    }
    if (!options.verify && !deferExport) {
      populateExport(pm);
    }
  };
  if (failed(runWithPassManager(moduleOp, populate,
                                "failed to compile the program", options,
                                preservesLayout))) {
    return failure();
  }
  cleanup.reset();
  flatDeviceExport =
      deferExport && isFlatDeviceCircuit(moduleOp, environment->target());
  if (deferExport && !reference &&
      failed(runWithPassManager(moduleOp, populateExport,
                                "failed to export the program", options,
                                /*preservesLayout=*/true))) {
    return failure();
  }
  if (reference) {
    const bool checkExport = tagged &&
                             (output == ProgramFormat::QC || openQASMOutput) &&
                             preservesSourceOrder(moduleOp);
    if (!checkExport) {
      if (failed(verifyCompilation(*reference, moduleOp,
                                   options.verificationTolerance))) {
        return failure();
      }
      reference = {};
    }
    if (tagged) {
      moduleOp->removeAttr(mqt::kSourceQubitCountAttr);
      moduleOp.walk(
          [](Operation* op) { op->removeAttr(mqt::kSourceQubitIndicesAttr); });
    }
    if (output != ProgramFormat::QCOOptimized &&
        failed(runWithPassManager(moduleOp, populateExport,
                                  "failed to export the verified program",
                                  options,
                                  /*preservesLayout=*/true))) {
      return failure();
    }
  }
  auto storage = std::visit(ProgramAccess::release, std::move(program));
  if (output == ProgramFormat::QCO || output == ProgramFormat::QCOOptimized) {
    if (!options.verify && failed(qco::verifyLinearity(moduleOp))) {
      return failure();
    }
    return CompilerProgram(ProgramAccess::makeQCO(std::move(storage)));
  }
  auto exported = finishExport(std::move(storage), output, environment);
  if (reference && succeeded(exported)) {
    auto imported = reimport(*reference, *exported);
    if (failed(imported) ||
        failed(verifyCompilation(*reference, imported->module(),
                                 options.verificationTolerance))) {
      return failure();
    }
  }
  return exported;
}

static Expected<CompilerProgram>
runNativePipeline(CompilerInput program, ProgramFormat output,
                  const TargetEnvironment* environment,
                  std::optional<std::string_view> custom,
                  const CompilationOptions& options) {
  if (output == ProgramFormat::IQMJSON &&
      (environment == nullptr ||
       !environment->target().hasDeviceConstraints() ||
       environment->target().nativeOperationsKind() ==
           CompilerTarget::NativeOperations::Kind::Unrestricted)) {
    return createStringError(std::errc::invalid_argument,
                             "IQM JSON requires a physical target with "
                             "explicit native IQM operations");
  }
  if (output == ProgramFormat::QCImport &&
      !std::holds_alternative<QCProgram>(program)) {
    return createStringError(
        std::errc::invalid_argument,
        "QCImport output is only available for QC or OpenQASM input");
  }
  const bool optimize =
      output != ProgramFormat::QCImport && output != ProgramFormat::QCO;
  if (!optimize) {
    if (options.verify) {
      return createStringError(
          std::errc::invalid_argument,
          "compilation verification requires an output after QCO optimization");
    }
    if (custom) {
      return createStringError(
          std::errc::invalid_argument,
          "a custom QCO pass pipeline cannot be used with an output that stops "
          "before QCO optimization");
    }
  }
  OpPassManager pipeline(ModuleOp::getOperationName());
  const bool untargeted = optimize && environment == nullptr;
  if (!options.verify && output != ProgramFormat::QCImport) {
    populateImport(pipeline, program, /*discardLayout=*/untargeted);
  }
  if (untargeted) {
    if (auto error = populateOptimizations(pipeline, output, custom)) {
      return std::move(error);
    }
  }
  const auto context = std::visit(&Program::context, program);
  return withActionTrace<CompilerProgram>(
      *context, options,
      [&](const CompilationOptions& pipelineOptions)
          -> Expected<CompilerProgram> {
        CompilerDiagnostics diagnostics(context.get());
        auto result = runDefaultPipelineImpl(
            std::move(program), output, environment, pipeline,
            /*recordLayout=*/untargeted && !custom, pipelineOptions);
        if (failed(result)) {
          return diagnostics.takeError(
              std::make_error_code(std::errc::invalid_argument));
        }
        return std::move(*result);
      });
}

Expected<CompilerProgram>
runDefaultPipeline(CompilerInput program, ProgramFormat output,
                   std::string_view qcoPipeline,
                   const CompilationOptions& options) {
  return runNativePipeline(std::move(program), output, nullptr,
                           qcoPipeline == "mqt-qco-default"
                               ? std::nullopt
                               : std::optional{qcoPipeline},
                           options);
}

Expected<CompilerProgram>
runDefaultPipeline(CompilerInput program, ProgramFormat output,
                   const TargetEnvironment& environment,
                   const CompilationOptions& options) {
  if (output == ProgramFormat::QCImport || output == ProgramFormat::QCO) {
    return createStringError(
        std::errc::invalid_argument,
        "QCImport and raw QCO output stop before target compilation");
  }
  return runNativePipeline(std::move(program), output, &environment,
                           std::nullopt, options);
}

Expected<CompilerProgram>
runDefaultPipeline(CompilerInput program, const TargetEnvironment& environment,
                   const CompilationOptions& options) {
  const auto output = environment.payloadSpecification().compilerOutput();
  if (!output) {
    return createStringError(
        std::errc::invalid_argument,
        "MQT Core cannot emit the selected payload format");
  }
  return runDefaultPipeline(std::move(program), *output, environment, options);
}

} // namespace mlir
