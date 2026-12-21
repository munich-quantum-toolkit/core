/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/ProgramFormat.h"
#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTAttributes.h"
#include "mqt/Dialect/QIR/Utils/QIRUtils.h"
#include "mqt/Target/IQM/Export.h"
#include "mqt/Target/QIR/TranslateQIRToQC.h"

#include "Export.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"

#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

namespace mlir::qir {

static LogicalResult declareNativeQIS(SymbolTable& symbols, LLVM::CallOp call,
                                      StringAttr name) {
  auto source = symbols.lookup<LLVM::LLVMFuncOp>(*call.getCallee());
  if (!source || !source.isExternal()) {
    return call.emitError()
           << "native QIR requires an external declaration for "
           << *call.getCallee();
  }
  auto* nativeSymbol = symbols.lookup(name);
  if (nativeSymbol == source.getOperation()) {
    return success();
  }
  OwningOpRef<LLVM::LLVMFuncOp> declaration(
      cast<LLVM::LLVMFuncOp>(source->clone()));
  declaration->setName(name.getValue());
  if (nativeSymbol == nullptr) {
    symbols.insert(declaration.release());
  } else if (!OperationEquivalence::isEquivalentTo(
                 *declaration, nativeSymbol,
                 OperationEquivalence::IgnoreLocations)) {
    return call.emitError()
           << "native QIR operations require conflicting signatures "
              "or declarations for "
           << name.getValue();
  }
  return success();
}

static LogicalResult materializeNativeQISNames(ModuleOp moduleOp) {
  SymbolTable symbols(moduleOp);
  llvm::SmallDenseSet<std::pair<FlatSymbolRefAttr, StringAttr>, 8> checked;
  const auto result = moduleOp.walk([&](LLVM::CallOp call) {
    auto name = call->getAttrOfType<StringAttr>(qir::QIR_NATIVE_NAME_ATTR);
    if (!name) {
      if (call.getCallee() && call.getCallee()->starts_with(QIR_QIS_PREFIX)) {
        call.emitError("target QIR contains an unchecked quantum instruction");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    }
    if (!call.getCallee()) {
      call.emitError("native QIR requires direct quantum instruction calls");
      return WalkResult::interrupt();
    }
    if (checked.insert({call.getCalleeAttr(), name}).second &&
        failed(declareNativeQIS(symbols, call, name))) {
      return WalkResult::interrupt();
    }
    call.setCalleeAttr(FlatSymbolRefAttr::get(name));
    call->removeAttr(qir::QIR_NATIVE_NAME_ATTR);
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) {
    return failure();
  }
  removeUnusedDeclarations(moduleOp, QIR_QIS_PREFIX);
  return success();
}

static std::unique_ptr<llvm::Module>
translateQIRToLLVM(ModuleOp mod, llvm::LLVMContext& context) {
  // The verification below also covers the normalized module flags.
  auto llvmModule = translateModuleToLLVMIR(mod, context, "LLVMDialectModule",
                                            /*disableVerification=*/true);
  if (!llvmModule) {
    mod.emitError("failed to translate QIR MLIR to LLVM IR");
    return nullptr;
  }
  qir::normalizeQIRModuleFlags(*llvmModule);
  if (llvm::verifyModule(*llvmModule, &llvm::errs())) {
    mod.emitError("exported QIR failed LLVM IR verification");
    return nullptr;
  }
  return llvmModule;
}

[[nodiscard]] static std::unique_ptr<llvm::Module>
translateToLLVM(ModuleOp mod, llvm::LLVMContext& context) {
  auto environment =
      mod->getAttrOfType<mqt::TargetEnvAttr>(mqt::TargetEnvAttr::name);
  if (environment && environment.getCompilationTarget().getNativeOperations() ==
                         mqt::NativeOperationsKind::Explicit) {
    if (failed(materializeNativeQISNames(mod))) {
      return nullptr;
    }
  }
  return translateQIRToLLVM(mod, context);
}

} // namespace mlir::qir

namespace mlir {

FailureOr<IQMJSONProgram> exportIQMJSON(ModuleOp moduleOp,
                                        const CompilerTarget& target) {
  llvm::LLVMContext context;
  auto llvmModule = qir::translateQIRToLLVM(moduleOp, context);
  if (!llvmModule) {
    return failure();
  }
  auto source = qir::exportIQMJSON(*llvmModule, target);
  if (!source) {
    moduleOp.emitError() << llvm::toString(source.takeError());
    return failure();
  }
  return IQMJSONProgram{.source = std::move(*source)};
}

FailureOr<QCProgram> QIRProgram::intoQC() && {
  auto storage = std::move(*this).releaseStorage();
  llvm::LLVMContext context;
  auto llvmModule = qir::translateToLLVM(*storage.mod, context);
  if (!llvmModule) {
    return failure();
  }
  auto converted = qc::translateQIRToQC(*llvmModule, storage.context.get());
  if (!converted) {
    return failure();
  }
  return QCProgram::fromModule(std::move(storage.context),
                               std::move(converted));
}

FailureOr<std::string>
QIRProgram::intoLLVMIR(const PayloadEncoding encoding) && {
  auto storage = std::move(*this).releaseStorage();
  llvm::LLVMContext context;
  auto llvmModule = qir::translateToLLVM(*storage.mod, context);
  if (!llvmModule) {
    return failure();
  }
  std::string result;
  llvm::raw_string_ostream output(result);
  if (encoding == PayloadEncoding::Binary) {
    llvm::WriteBitcodeToFile(*llvmModule, output);
  } else {
    llvmModule->print(output, nullptr);
  }
  return result;
}

LogicalResult QIRProgram::writeBitcode(const std::filesystem::path& path) && {
  auto storage = std::move(*this).releaseStorage();
  const auto filename = path.string();
  llvm::LLVMContext context;
  auto llvmModule = qir::translateToLLVM(*storage.mod, context);
  if (!llvmModule) {
    return failure();
  }

  std::error_code error;
  llvm::raw_fd_ostream stream(filename, error, llvm::sys::fs::OF_None);
  if (error) {
    storage.mod->emitError() << "failed to open bitcode output file '"
                             << filename << "': " << error.message();
    return failure();
  }
  llvm::WriteBitcodeToFile(*llvmModule, stream);
  stream.flush();
  if (stream.has_error()) {
    stream.clear_error();
    storage.mod->emitError()
        << "failed to write bitcode file '" << filename << "'";
    return failure();
  }
  return success();
}

} // namespace mlir
