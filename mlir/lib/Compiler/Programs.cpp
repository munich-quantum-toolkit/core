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

#include "mqt/Conversion/QCToQCO/QCToQCO.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QCO/Utils/LinearityUtils.h"
#include "mqt/Dialect/QIR/Utils/QIRProfile.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/Dialect/ZX/IR/ZXDialect.h"
#include "mqt/Support/Passes.h"
#include "mqt/Target/OpenQASM/TranslateOpenQASMToQC.h"
#include "mqt/Target/QIR/TranslateQIRToQC.h"
#include "mqt/Target/Quake/TranslateQuakeToQC.h"

#include "Diagnostics.h"
#include "ProgramAccess.h"

#include "capnp/common.h"
#include "capnp/message.h"
#include "capnp/serialize.h"
#include "jeff.capnp.h"
#include "jeff/IR/JeffDialect.h"
#include "jeff/Translation/Deserialize.hpp"
#include "jeff/Translation/Serialize.hpp"
#include "kj/array.h"
#include "kj/exception.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

using llvm::Error;
using llvm::Expected;

namespace mlir {

static void ensureInlinerExtensions(MLIRContext* context) {
  static const auto EXTENSIONS = [] {
    DialectRegistry registry;
    func::registerInlinerExtension(registry);
    LLVM::registerInlinerInterface(registry);
    return registry;
  }();
  context->appendDialectRegistry(EXTENSIONS);
}

std::shared_ptr<MLIRContext> createCompilerContext() {
  static const auto REGISTRY = [] {
    DialectRegistry dialects;
    dialects.insert<cbit::CBitDialect, mqt::MQTDialect, qc::QCDialect,
                    qco::QCODialect, qtensor::QTensorDialect, zx::ZXDialect,
                    arith::ArithDialect, cf::ControlFlowDialect,
                    func::FuncDialect, math::MathDialect, scf::SCFDialect,
                    memref::MemRefDialect, tensor::TensorDialect,
                    jeff::JeffDialect, bufferization::BufferizationDialect>();
    registerBuiltinDialectTranslation(dialects);
    registerTargetAttributeCache(dialects);
    return dialects;
  }();

  // Retained programs share workers instead of keeping one pool each.
  static llvm::DefaultThreadPool threadPool;
  auto context =
      std::make_shared<MLIRContext>(REGISTRY, MLIRContext::Threading::DISABLED);
  context->setThreadPool(threadPool);
  context->loadAllAvailableDialects();
  // Register LLVM after eager loading so parsers and passes can load it.
  registerLLVMDialectTranslation(*context);
  ensureInlinerExtensions(context.get());
  return context;
}

thread_local ImportCache ImportCache::current;

ImportContext ImportContext::acquire() {
  auto& contexts = ImportCache::current.contexts;
  auto* const idle = llvm::find_if(contexts, [](const auto& entry) {
    return entry.context.use_count() == 1;
  });
  if (idle == contexts.end()) {
    return {createCompilerContext()};
  }
  auto slot = std::move(*idle);
  contexts.erase(idle);
  return slot;
}

void ImportContext::retain(const QCProgram& program, size_t inputSize) {
  // MLIR interns attributes. Bound both the number and size of imports.
  constexpr size_t maxImports = 32;
  if (inputSize > remaining || ++uses >= maxImports) {
    return;
  }
  // A single dense unitary can intern an entire matrix.
  const auto counted = program.module().walk([&](Operation* op) {
    return --remaining == 0 || isa<qc::UnitaryOp>(op) ? WalkResult::interrupt()
                                                      : WalkResult::advance();
  });
  if (counted.wasInterrupted()) {
    return;
  }
  // Retained program copies must not occupy cache slots indefinitely.
  auto& cache = ImportCache::current;
  const auto capacity =
      cache.batch ? ImportCache::batchCapacity(context->getNumThreads())
                  : ImportCache::IDLE_CAPACITY;
  if (cache.contexts.size() >= capacity) {
    cache.contexts.erase(cache.contexts.begin());
  }
  cache.contexts.push_back(std::move(*this));
}

// Program construction verifies the module after parsing.
[[nodiscard]] static ParserConfig parserConfig(MLIRContext* context) {
  return {context, /*verifyAfterParse=*/false};
}

namespace {
enum class ProgramDialect : uint8_t { QC, QCO, Infer };
} // namespace

/// Validate or infer the dialect from operations, SSA values and signatures.
/// Purely classical inputs default to QC.
[[nodiscard]] static FailureOr<ProgramDialect>
verifyProgramModule(const std::shared_ptr<MLIRContext>& context,
                    ModuleOp moduleOp, const ProgramDialect dialect) {
  const StringRef name = dialect == ProgramDialect::QC ? "QC" : "QCO";
  if (!moduleOp) {
    if (context) {
      emitError(UnknownLoc::get(context.get()))
          << "cannot construct a " << name << " program from a null module";
    }
    return failure();
  }
  if (!context) {
    return moduleOp->emitError() << "cannot construct a " << name
                                 << " program without its owning context";
  }
  if (moduleOp->getContext() != context.get()) {
    return moduleOp->emitError() << "cannot construct a " << name
                                 << " program with a different MLIR context";
  }
  context->getOrLoadDialect<mqt::MQTDialect>();
  if (failed(verify(moduleOp))) {
    return failure();
  }
  if (!mqt::getEntryPoint(moduleOp)) {
    return moduleOp.emitError("expected an 'mqt.entry_point' function");
  }
  bool needsQC = dialect == ProgramDialect::QC;
  bool needsQCO = dialect == ProgramDialect::QCO;
  // Consecutive gates commonly share a dialect and result type.
  Dialect* lastDialect = nullptr;
  Type lastType;
  const auto checkType = [&](Type type) {
    if (std::exchange(lastType, type) == type ||
        isa<IntegerType, IndexType, FloatType>(type)) {
      return;
    }
    auto element = getElementTypeOrSelf(type);
    needsQC |= isa<qc::QubitType>(element);
    needsQCO |= isa<qco::QubitType>(element);
  };
  moduleOp.walk<WalkOrder::PreOrder>([&](Operation* op) {
    if (auto* owner = op->getDialect();
        !owner || std::exchange(lastDialect, owner) != owner) {
      const auto ns = op->getName().getDialectNamespace();
      needsQC |= ns == qc::QCDialect::getDialectNamespace();
      needsQCO |= ns == qco::QCODialect::getDialectNamespace() ||
                  ns == qtensor::QTensorDialect::getDialectNamespace();
    }
    for (auto result : op->getResults()) {
      checkType(result.getType());
    }
    if (op->getNumRegions() != 0) {
      for (auto& region : op->getRegions()) {
        for (auto& block : region) {
          llvm::for_each(block.getArgumentTypes(), checkType);
        }
      }
      if (auto function = dyn_cast<func::FuncOp>(op)) {
        if (function.isExternal()) {
          llvm::for_each(function.getArgumentTypes(), checkType);
        }
        llvm::for_each(function.getResultTypes(), checkType);
      }
    }
    return needsQC && needsQCO ? WalkResult::interrupt()
                               : WalkResult::advance();
  });
  if (needsQC && needsQCO) {
    return moduleOp.emitError(
        dialect == ProgramDialect::QC
            ? "QC programs must not contain QCO or QTensor operations or "
              "!qco.qubit in SSA values or function signatures"
            : "QCO programs must not contain QC operations or !qc.qubit in "
              "SSA values or function signatures");
  }
  if (failed(needsQCO ? qco::verifyLinearity(moduleOp)
                      : qc::verifyQuantumReleaseOrder(moduleOp))) {
    return failure();
  }
  return needsQCO ? ProgramDialect::QCO : ProgramDialect::QC;
}

template <class ProgramType, class Source>
[[nodiscard]] static Expected<ProgramType>
parseTypedProgram(const Source& source) {
  auto context = createCompilerContext();
  CompilerDiagnostics diagnostics(context.get());
  auto config = parserConfig(context.get());
  OwningOpRef<ModuleOp> mod;
  if constexpr (std::is_same_v<Source, std::string_view>) {
    mod = parseSourceString<ModuleOp>(source, config);
  } else {
    mod = parseSourceFile<ModuleOp>(source.string(), config);
  }
  if (!mod) {
    return diagnostics.takeError();
  }
  auto program = ProgramType::fromModule(context, std::move(mod));
  if (failed(program)) {
    return diagnostics.takeError();
  }
  return std::move(*program);
}

//===----------------------------------------------------------------------===//
// Program
//===----------------------------------------------------------------------===//

Program::Program(Storage storage) : storage_(std::move(storage)) {
  if (storage_.context) {
    ensureInlinerExtensions(storage_.context.get());
  }
}

Program& Program::operator=(Program&& other) noexcept {
  if (this != &other) {
    // Destroy the old module while its context is still alive.
    storage_.mod = std::move(other.storage_.mod);
    storage_.context = std::move(other.storage_.context);
  }
  return *this;
}

bool Program::isValid() const noexcept {
  return static_cast<bool>(storage_.mod);
}

ModuleOp Program::module() const {
  assert(storage_.mod && "cannot use a consumed compiler program");
  return *storage_.mod;
}

std::shared_ptr<MLIRContext> Program::context() const noexcept {
  return storage_.context;
}

std::string Program::str() const {
  std::string result;
  llvm::raw_string_ostream stream(result);
  module().print(stream);
  return result;
}

Program::Storage Program::cloneStorage() const {
  auto cloned = cast<ModuleOp>(module()->clone());
  return {.context = storage_.context, .mod = OwningOpRef<ModuleOp>(cloned)};
}

Program::Storage Program::releaseStorage() && {
  assert(storage_.mod && "compiler program was already consumed");
  return std::move(storage_);
}

static Error writeTextProgram(StringRef source,
                              const std::filesystem::path& path,
                              StringRef format) {
  std::error_code error;
  llvm::raw_fd_ostream stream(path.string(), error, llvm::sys::fs::OF_Text);
  if (error) {
    return llvm::createStringError(error, "failed to open " + format +
                                              " output file '" + path.string() +
                                              "': " + error.message());
  }
  stream << source;
  stream.flush();
  if (stream.has_error()) {
    auto writeError = stream.error();
    stream.clear_error();
    return llvm::createStringError(
        writeError, "failed to write " + format + " file '" + path.string() +
                        "': " + writeError.message());
  }
  return Error::success();
}

Error OpenQASMProgram::write(const std::filesystem::path& path) const {
  return writeTextProgram(source, path, "OpenQASM");
}

Error IQMJSONProgram::write(const std::filesystem::path& path) const {
  return writeTextProgram(source, path, "IQM JSON");
}

//===----------------------------------------------------------------------===//
// QCProgram
//===----------------------------------------------------------------------===//

Expected<QCProgram> QCProgram::fromMLIRString(const std::string_view source) {
  return parseTypedProgram<QCProgram>(source);
}

Expected<QCProgram> QCProgram::fromMLIRFile(const std::filesystem::path& path) {
  return parseTypedProgram<QCProgram>(path);
}

Expected<CompilerInput>
importCompilerBuffer(std::unique_ptr<llvm::MemoryBuffer> buffer,
                     InputFormat format, QIRProfile* profile,
                     std::shared_ptr<MLIRContext> context) {
  const bool reuse =
      !context && ImportCache::current.batch &&
      (format == InputFormat::OpenQASM || format == InputFormat::Quake ||
       format == InputFormat::QIR);
  auto slot =
      reuse ? ImportContext::acquire() : ImportContext{std::move(context)};
  if (!slot.context) {
    slot.context = createCompilerContext();
  }
  CompilerDiagnostics diagnostics(slot.context.get());
  llvm::SourceMgr source;
  source.AddNewSourceBuffer(std::move(buffer), SMLoc());
  auto input = parseCompilerInput(source, slot.context, format, profile);
  if (failed(input)) {
    return diagnostics.takeError();
  }
  if (reuse) {
    slot.retain(std::get<QCProgram>(*input));
  }
  return std::move(*input);
}

static Expected<QCProgram>
importQCSource(std::string_view source, InputFormat format,
               std::shared_ptr<MLIRContext> context = {}) {
  // OpenQASM can borrow a string view without a trailing null byte.
  auto buffer = format == InputFormat::OpenQASM
                    ? llvm::MemoryBuffer::getMemBuffer(source, "<input>", false)
                    : llvm::MemoryBuffer::getMemBufferCopy(source);
  auto input = importCompilerBuffer(std::move(buffer), format, nullptr,
                                    std::move(context));
  if (!input) {
    return input.takeError();
  }
  return std::get<QCProgram>(std::move(*input));
}

Expected<QCProgram>
QCProgram::fromQuakeString(std::string_view source,
                           std::shared_ptr<MLIRContext> context) {
  return importQCSource(source, InputFormat::Quake, std::move(context));
}

Expected<QCProgram> QCProgram::fromQIRString(const std::string_view source) {
  return importQCSource(source, InputFormat::QIR);
}

Expected<QCProgram>
QCProgram::fromOpenQASMString(const std::string_view source) {
  return importQCSource(source, InputFormat::OpenQASM);
}

Expected<QCProgram>
QCProgram::fromOpenQASMFile(const std::filesystem::path& path) {
  auto input = loadCompilerInput(path, InputFormat::OpenQASM);
  if (!input) {
    return input.takeError();
  }
  return std::get<QCProgram>(std::move(*input));
}

FailureOr<QCProgram> QCProgram::fromModule(std::shared_ptr<MLIRContext> context,
                                           OwningOpRef<ModuleOp> moduleOp) {
  if (failed(
          verifyProgramModule(context, moduleOp.get(), ProgramDialect::QC))) {
    return failure();
  }
  return QCProgram({.context = std::move(context), .mod = std::move(moduleOp)});
}

QCProgram QCProgram::fromBuiltModule(std::shared_ptr<MLIRContext> context,
                                     OwningOpRef<ModuleOp> moduleOp) {
  assert(succeeded(verifyProgramModule(context, moduleOp.get(),
                                       ProgramDialect::QC)) &&
         "frontend built an invalid QC program");
  return QCProgram({.context = std::move(context), .mod = std::move(moduleOp)});
}

QCProgram QCProgram::copy() const { return QCProgram(cloneStorage()); }

FailureOr<QCOProgram> QCProgram::intoQCO() && {
  auto storage = std::move(*this).releaseStorage();
  auto moduleOp = *storage.mod;
  if (failed(runWithPassManager(
          moduleOp, [](OpPassManager& pm) { pm.addPass(createQCToQCO()); },
          "failed to convert QC to QCO", {}, /*preservesLayout=*/true))) {
    return failure();
  }
  if (failed(qco::verifyLinearity(moduleOp))) {
    return failure();
  }
  return QCOProgram(std::move(storage));
}

//===----------------------------------------------------------------------===//
// QCOProgram
//===----------------------------------------------------------------------===//

Expected<QCOProgram> QCOProgram::fromMLIRString(const std::string_view source) {
  return parseTypedProgram<QCOProgram>(source);
}

Expected<QCOProgram>
QCOProgram::fromMLIRFile(const std::filesystem::path& path) {
  return parseTypedProgram<QCOProgram>(path);
}

FailureOr<QCOProgram>
QCOProgram::fromModule(std::shared_ptr<MLIRContext> context,
                       OwningOpRef<ModuleOp> moduleOp) {
  if (failed(
          verifyProgramModule(context, moduleOp.get(), ProgramDialect::QCO))) {
    return failure();
  }
  return QCOProgram(
      {.context = std::move(context), .mod = std::move(moduleOp)});
}

QCOProgram QCOProgram::copy() const { return QCOProgram(cloneStorage()); }

//===----------------------------------------------------------------------===//
// JeffProgram
//===----------------------------------------------------------------------===//

/// Check the wire version before jeff-mlir reads the function bodies.
static OwningOpRef<ModuleOp> deserializeJeff(MLIRContext* context,
                                             ::jeff::Module::Reader module) {
  if (module.getVersion() != ::jeff::SCHEMA_VERSION_MAJOR ||
      module.getVersionMinor() != ::jeff::SCHEMA_VERSION_MINOR) {
    emitError(UnknownLoc::get(context))
        << "unsupported jeff version " << module.getVersion() << "."
        << module.getVersionMinor() << "." << module.getVersionPatch()
        << ", expected " << ::jeff::SCHEMA_VERSION_MAJOR << "."
        << ::jeff::SCHEMA_VERSION_MINOR << ".x";
    return {};
  }
  return deserialize(context, module);
}

/// Deserialize a binary `jeff` module, reporting failures as diagnostics.
[[nodiscard]] static OwningOpRef<ModuleOp>
deserializeJeff(MLIRContext* context, std::span<const std::byte> bytes) {
  if (bytes.size() % sizeof(capnp::word) != 0U) {
    emitError(UnknownLoc::get(context),
              "jeff data size must be a multiple of the Cap'n Proto word size");
    return {};
  }
  // Cap'n Proto reads word-aligned data.
  auto words = kj::heapArray<capnp::word>(bytes.size() / sizeof(capnp::word));
  std::memcpy(words.begin(), bytes.data(), bytes.size());
  OwningOpRef<ModuleOp> mod;
  auto exception = kj::runCatchingExceptions([&] {
    capnp::FlatArrayMessageReader reader(words);
    mod = deserializeJeff(context, reader.getRoot<::jeff::Module>());
  });
  KJ_IF_MAYBE (error, exception) {
    emitError(UnknownLoc::get(context)) << "failed to deserialize jeff bytes: "
                                        << error->getDescription().cStr();
  }
  return mod;
}

LogicalResult JeffProgram::toMessage(capnp::MessageBuilder& message) const {
  return serialize(module(), message);
}

std::vector<std::byte> JeffProgram::toBytes() const {
  const auto serialized = serialize(module());
  const auto bytes = serialized.asBytes();
  std::vector<std::byte> result(bytes.size());
  if (!result.empty()) {
    std::memcpy(result.data(), bytes.begin(), bytes.size());
  }
  return result;
}

LogicalResult JeffProgram::write(const std::filesystem::path& path) const {
  if (path == "-") {
    // serializeToFile treats "-" as a literal filename.
    capnp::MallocMessageBuilder message;
    if (failed(toMessage(message))) {
      return failure();
    }
    if (const auto error = llvm::sys::ChangeStdoutToBinary()) {
      return emitError(module().getLoc(), error.message());
    }
    auto exception = kj::runCatchingExceptions(
        [&] { capnp::writeMessageToFd(/*fd=*/1, message); });
    KJ_IF_MAYBE (error, exception) {
      return emitError(module().getLoc(), "failed to write jeff to stdout: ")
             << error->getDescription().cStr();
    }
    return success();
  }
  if (failed(serializeToFile(module(), path.string()))) {
    return emitError(module().getLoc())
           << "failed to write jeff file '" << path.string() << "'";
  }
  return success();
}

Expected<JeffProgram> JeffProgram::fromMessage(::jeff::Module::Reader module) {
  auto context = createCompilerContext();
  CompilerDiagnostics diagnostics(context.get());
  auto mod = deserializeJeff(context.get(), module);
  if (!mod) {
    return diagnostics.takeError();
  }
  return JeffProgram({.context = context, .mod = std::move(mod)});
}

Expected<JeffProgram> JeffProgram::fromBytes(std::span<const std::byte> bytes) {
  auto context = createCompilerContext();
  CompilerDiagnostics diagnostics(context.get());
  auto mod = deserializeJeff(context.get(), bytes);
  if (!mod) {
    return diagnostics.takeError();
  }
  return JeffProgram({.context = context, .mod = std::move(mod)});
}

Expected<JeffProgram> JeffProgram::fromFile(const std::filesystem::path& path) {
  auto input = loadCompilerInput(path, InputFormat::Jeff);
  if (!input) {
    return input.takeError();
  }
  return std::get<JeffProgram>(std::move(*input));
}

//===----------------------------------------------------------------------===//
// Compiler input
//===----------------------------------------------------------------------===//

std::optional<InputFormat> inputFormatForPath(const StringRef path) {
  return llvm::StringSwitch<std::optional<InputFormat>>(
             llvm::sys::path::extension(path))
      .Case(".mlir", InputFormat::MLIR)
      .Case(".qasm", InputFormat::OpenQASM)
      .Case(".jeff", InputFormat::Jeff)
      .Case(".qke", InputFormat::Quake)
      .Cases({".ll", ".bc"}, InputFormat::QIR)
      .Default(std::nullopt);
}

FailureOr<CompilerInput>
parseCompilerInput(llvm::SourceMgr& sourceMgr,
                   std::shared_ptr<MLIRContext> context,
                   const InputFormat format, QIRProfile* profile) {
  if (!context) {
    return failure();
  }
  if (sourceMgr.getNumBuffers() == 0) {
    return emitError(UnknownLoc::get(context.get()),
                     "compiler input has no source buffer");
  }
  switch (format) {
  case InputFormat::OpenQASM: {
    auto mod = qc::translateOpenQASMToQC(sourceMgr, context.get());
    if (!mod) {
      return emitError(UnknownLoc::get(context.get()),
                       "failed to translate OpenQASM source to QC");
    }
    return CompilerInput(
        QCProgram({.context = std::move(context), .mod = std::move(mod)}));
  }
  case InputFormat::Quake:
  case InputFormat::QIR: {
    auto mod = format == InputFormat::Quake
                   ? qc::translateQuakeToQC(sourceMgr, context.get())
                   : qc::translateQIRToQC(sourceMgr, context.get(), profile);
    if (!mod) {
      return failure();
    }
    auto program = QCProgram::fromModule(std::move(context), std::move(mod));
    if (failed(program)) {
      return failure();
    }
    return CompilerInput(std::move(*program));
  }
  case InputFormat::Jeff: {
    const auto bytes =
        sourceMgr.getMemoryBuffer(sourceMgr.getMainFileID())->getBuffer();
    auto mod = deserializeJeff(
        context.get(), std::as_bytes(std::span(bytes.data(), bytes.size())));
    if (!mod) {
      return failure();
    }
    return CompilerInput(
        JeffProgram({.context = std::move(context), .mod = std::move(mod)}));
  }
  case InputFormat::MLIR:
    break;
  }
  auto mod = parseSourceFile<ModuleOp>(sourceMgr, parserConfig(context.get()));
  if (!mod) {
    return failure();
  }
  auto dialect = verifyProgramModule(context, *mod, ProgramDialect::Infer);
  if (failed(dialect)) {
    return failure();
  }
  ProgramAccess::Storage storage{
      .context = std::move(context),
      .mod = std::move(mod),
  };
  if (*dialect == ProgramDialect::QCO) {
    return CompilerInput(ProgramAccess::makeQCO(std::move(storage)));
  }
  return CompilerInput(QCProgram(std::move(storage)));
}

Expected<CompilerInput> loadCompilerInput(const std::filesystem::path& path,
                                          std::optional<InputFormat> format,
                                          QIRProfile* profile) {
  if (!format) {
    format = inputFormatForPath(path.string());
  }
  if (!format) {
    return llvm::createStringError(
        "input file '" + path.string() +
        "' has an unsupported extension; use .mlir, .qasm, .jeff, .qke, "
        ".ll, or .bc");
  }
  std::string errorMessage;
  auto file = openInputFile(path.string(), &errorMessage);
  if (!file) {
    return llvm::createStringError("failed to load file '" + path.string() +
                                   "': " + errorMessage);
  }
  return importCompilerBuffer(std::move(file), *format, profile);
}

} // namespace mlir
