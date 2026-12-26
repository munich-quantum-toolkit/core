/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Value.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <string>
#include <system_error>

namespace mlir::qir {

/// Validate LLVM IR and the version flags shared by import and execution.
[[nodiscard]] inline llvm::Error verifyQIRModule(const llvm::Module& module) {
  const auto invalid = std::make_error_code(std::errc::invalid_argument);
  std::string diagnostics;
  llvm::raw_string_ostream stream(diagnostics);
  if (llvm::verifyModule(module, &stream)) {
    return llvm::createStringError(invalid,
                                   "Invalid QIR module: " + diagnostics);
  }

  // Older modules may omit the flags. Later minor versions are compatible.
  for (llvm::StringRef key : {"qir_major_version", "qir_minor_version"}) {
    const auto* metadata = module.getModuleFlag(key);
    if (!metadata) {
      continue;
    }
    const auto* value = llvm::mdconst::dyn_extract<llvm::ConstantInt>(metadata);
    if (value == nullptr || value->isNegative()) {
      return llvm::createStringError(invalid,
                                     "QIR requires nonnegative numeric version "
                                     "flags and major version 1 or 2");
    }
    if (key == "qir_major_version" && !value->equalsInt(1) &&
        !value->equalsInt(2)) {
      return llvm::createStringError(
          invalid, "unsupported QIR major version " +
                       llvm::toString(value->getValue(), 10, false) +
                       " (expected major version 1 or 2)");
    }
  }
  return llvm::Error::success();
}

/// Decode a static handle without imposing a consumer's index width.
[[nodiscard]] inline std::optional<llvm::APInt>
staticResource(const llvm::Value* value) {
  if (llvm::isa_and_present<llvm::ConstantPointerNull>(value)) {
    return llvm::APInt(1, 0);
  }
  const auto* cast = llvm::dyn_cast_if_present<llvm::ConstantExpr>(value);
  if (cast == nullptr || cast->getOpcode() != llvm::Instruction::IntToPtr) {
    return std::nullopt;
  }
  const auto* id = llvm::dyn_cast<llvm::ConstantInt>(cast->getOperand(0));
  return id ? std::optional(id->getValue()) : std::nullopt;
}

/// Read a constant C string, including a label within a larger string table.
[[nodiscard]] inline std::optional<llvm::StringRef>
outputLabel(const llvm::Value* value) {
  llvm::StringRef bytes;
  if (!llvm::getConstantStringInfo(value, bytes, /*TrimAtNul=*/false) ||
      !bytes.contains('\0')) {
    return std::nullopt;
  }
  return bytes.split('\0').first;
}

/// Only a direct call to a declaration can stand for a native QIR operation.
[[nodiscard]] inline const llvm::CallInst*
nativeCall(const llvm::Value& value) {
  const auto* call = llvm::dyn_cast<llvm::CallInst>(&value);
  const auto* callee = call == nullptr ? nullptr : call->getCalledFunction();
  return callee != nullptr && callee->isDeclaration() &&
                 !call->hasOperandBundles()
             ? call
             : nullptr;
}

[[nodiscard]] inline llvm::StringRef nativeCallName(const llvm::Value& value) {
  const auto* call = nativeCall(value);
  return call != nullptr ? call->getCalledFunction()->getName()
                         : llvm::StringRef{};
}

} // namespace mlir::qir
