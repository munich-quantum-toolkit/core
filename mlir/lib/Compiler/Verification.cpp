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

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/Support/ErrorHandling.h"

#include <optional>

namespace mlir {
FailureOr<qco::VerificationResult>
verify(const QCOProgram& left, const QCOProgram& right,
       const qco::VerificationOptions& options) {
  if (!left.isValid() || !right.isValid()) {
    return failure();
  }
  return qco::verify(mqt::getEntryPoint(left.module()),
                     mqt::getEntryPoint(right.module()), options);
}

static FailureOr<QCOProgram> lower(const QCProgram& program) {
  if (!program.isValid()) {
    return failure();
  }
  return program.copy().intoQCO();
}

FailureOr<qco::VerificationResult>
verify(const QCProgram& left, const QCOProgram& right,
       const qco::VerificationOptions& options) {
  auto converted = lower(left);
  if (failed(converted)) {
    return failure();
  }
  return verify(*converted, right, options);
}

FailureOr<qco::VerificationResult>
verify(const QCOProgram& left, const QCProgram& right,
       const qco::VerificationOptions& options) {
  auto converted = lower(right);
  if (failed(converted)) {
    return failure();
  }
  return verify(left, *converted, options);
}

FailureOr<qco::VerificationResult>
verify(const QCProgram& left, const QCProgram& right,
       const qco::VerificationOptions& options) {
  auto converted = lower(left);
  if (failed(converted)) {
    return failure();
  }
  return verify(*converted, right, options);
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
    return emitError(input.getLoc(),
                     "compilation verification failed: unsupported program");
  case Verdict::Inconclusive:
    return emitError(input.getLoc(),
                     "compilation verification failed: inconclusive");
  }
  llvm_unreachable("unknown verification verdict");
}
} // namespace mlir
