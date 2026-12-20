/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Compiler/Verification.h"

#include "mqt/Compiler/Programs.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QCO/Utils/Verification.h"

#include "Diagnostics.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"

#include <optional>
#include <system_error>
#include <utility>

namespace mlir {
llvm::Expected<qco::VerificationResult>
verify(const QCOProgram& left, const QCOProgram& right,
       const qco::VerificationOptions& options) {
  if (!left.isValid() || !right.isValid()) {
    return llvm::createStringError(std::errc::invalid_argument,
                                   "consumed verification input");
  }
  CompilerDiagnostics diagnostics(left.module().getContext(),
                                  right.module().getContext(),
                                  CompilerDiagnostics::Capture::Summary);
  auto result = qco::verify(mqt::getEntryPoint(left.module()),
                            mqt::getEntryPoint(right.module()), options);
  auto message = diagnostics.takeMessage();
  if (failed(result)) {
    return llvm::createStringError(
        message.empty() ? "invalid verification inputs or options"
                        : std::move(message),
        std::make_error_code(std::errc::invalid_argument));
  }
  if ((result->verdict == qco::VerificationVerdict::Unsupported ||
       result->verdict == qco::VerificationVerdict::Inconclusive) &&
      !message.empty()) {
    result->diagnostic = std::move(message);
  }
  return std::move(*result);
}

LogicalResult verifyCompilation(ModuleOp source, ModuleOp result,
                                std::optional<double> tolerance) {
  auto input = mqt::getEntryPoint(source);
  auto output = mqt::getEntryPoint(result);
  if (!input || !output) {
    return emitError(
        source.getLoc(),
        "compilation verification requires marked entry functions");
  }
  qco::VerificationOptions options;
  if (tolerance) {
    options.tolerance = *tolerance;
  }
  if (input.getNumResults() != 0) {
    options.relation = qco::VerificationRelation::TerminalProbabilities;
  }
  auto comparison = qco::verify(input, output, options);
  if (failed(comparison)) {
    return emitError(
        source.getLoc(),
        "compilation verification failed: invalid program or options");
  }
  using Verdict = qco::VerificationVerdict;
  switch (comparison->verdict) {
  case Verdict::Equivalent:
  case Verdict::EquivalentUpToGlobalPhase:
    return success();
  case Verdict::NotEquivalent:
    return emitError(input.getLoc(),
                     "compilation verification failed: not equivalent");
  case Verdict::Unsupported:
  case Verdict::Inconclusive: {
    auto error = emitError(input.getLoc(), "compilation verification failed: ");
    error << (comparison->verdict == Verdict::Unsupported
                  ? "unsupported program"
                  : "inconclusive");
    if (comparison->diagnostic) {
      error.attachNote() << *comparison->diagnostic;
    }
    return failure();
  }
  }
  llvm_unreachable("unknown verification verdict");
}
} // namespace mlir
