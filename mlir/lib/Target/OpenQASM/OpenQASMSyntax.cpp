/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Target/OpenQASM/Detail/OpenQASMSyntax.h"

#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/SMLoc.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace mlir::openqasm::frontend::detail {

LogicalResult SyntaxBuilder::error(SMLoc location, const Twine& message) {
  diagnostics.push_back({.location = location, .message = message.str()});
  return failure();
}

LogicalResult SyntaxBuilder::version(SMLoc location, const Version value) {
  if (program.version || sawConstruct) {
    return error(location,
                 "version declaration must be the first source construct");
  }
  program.version = value;
  program.versionLocation = location;
  sawConstruct = true;
  return success();
}

LogicalResult SyntaxBuilder::include(SMLoc location, StringRef filename) {
  if (filename == "stdgates.inc" || filename == "qelib1.inc") {
    const auto kind = filename == "stdgates.inc" ? StandardLibraryKind::StdGates
                                                 : StandardLibraryKind::QELib1;
    addStatement(location, SyntaxStandardLibraryInclude{kind});
  } else {
    program.includes.push_back({
        .location = location,
        .filename = filename,
        .bodyOffset = program.body.size(),
    });
    sawConstruct = true;
  }
  return success();
}

void SyntaxBuilder::replaceBody(
    std::vector<SyntaxStatementId> body,
    std::vector<std::optional<SyntaxIncludeContextId>> includeContexts,
    std::vector<SyntaxIncludeContext> contexts) {
  program.body = std::move(body);
  program.bodyIncludeContexts = std::move(includeContexts);
  program.includeContexts = std::move(contexts);
}

void SyntaxBuilder::addStatement(SMLoc location, SyntaxStatementData data) {
  sawConstruct = true;
  bodyStack.back()->push_back(
      static_cast<SyntaxStatementId>(program.statements.size()));
  program.statements.push_back({.location = location, .data = std::move(data)});
}

void SyntaxBuilder::reserveFor(const StringRef source) {
  // Simple statements end in a semicolon. Gate-heavy sources hold about one
  // expression per eight bytes; untouched reserved pages are not committed.
  const auto statements = static_cast<size_t>(llvm::count(source, ';'));
  program.statements.reserve(statements);
  program.body.reserve(statements);
  program.expressions.reserve(source.size() / 8);
}

SyntaxExpressionId SyntaxBuilder::addExpression(SyntaxExpression expression) {
  const auto id = static_cast<SyntaxExpressionId>(program.expressions.size());
  program.expressions.push_back(std::move(expression));
  return id;
}

LogicalResult SyntaxBuilder::subroutineDefinition(
    SMLoc location, SyntaxSubroutineDefinition definition,
    function_ref<LogicalResult()> continuation) {
  const auto first = program.statements.size();
  const auto firstExpression =
      static_cast<SyntaxExpressionId>(program.expressions.size());
  auto body = parseNestedBody(continuation);
  if (failed(body)) {
    return failure();
  }
  // The parser appends every nested statement to the same arena. Check even
  // unreachable statements here, before control-flow analysis skips them.
  for (const auto& statement : ArrayRef(program.statements).drop_front(first)) {
    const auto& data = statement.data;
    if (std::holds_alternative<SyntaxBreak>(data) ||
        std::holds_alternative<SyntaxContinue>(data)) {
      definition.firstExpression = firstExpression;
      definition.expressionCount =
          static_cast<uint32_t>(program.expressions.size() - firstExpression);
    }
    if (std::holds_alternative<SyntaxReturn>(data) &&
        &statement != &program.statements[body->back()]) {
      return error(statement.location,
                   "only a final top-level subroutine return is supported");
    }
    if (std::holds_alternative<SyntaxQubitDeclaration>(data)) {
      return error(statement.location,
                   "qubits must be declared at global scope");
    }
    if (!definition.isQuantum() &&
        (std::holds_alternative<SyntaxGateCall>(data) ||
         std::holds_alternative<SyntaxMeasurement>(data) ||
         std::holds_alternative<SyntaxReset>(data) ||
         std::holds_alternative<SyntaxDelay>(data) ||
         std::holds_alternative<SyntaxBarrier>(data))) {
      return error(
          statement.location,
          "quantum statements are not supported in classical subroutines");
    }
    if (std::holds_alternative<SyntaxArrayDeclaration>(data)) {
      return error(statement.location,
                   "local arrays are not supported in subroutines");
    }
    if (std::holds_alternative<SyntaxSubroutineDefinition>(data) ||
        std::holds_alternative<SyntaxGateDefinition>(data)) {
      return error(statement.location,
                   "function definitions are only allowed at global scope");
    }
  }
  definition.body = std::move(*body);
  addStatement(location, std::move(definition));
  return success();
}

LogicalResult SyntaxBuilder::gateDefinition(
    SMLoc location, StringRef identifier, ArrayRef<StringRef> parameters,
    ArrayRef<StringRef> qubits, function_ref<LogicalResult()> continuation,
    bool opaque) {
  SyntaxGateDefinition definition{
      .opaque = opaque,
      .identifier = identifier,
      .parameters = parameters.vec(),
      .qubits = qubits.vec(),
      .body = {},
  };
  auto body = parseNestedBody(continuation);
  if (failed(body)) {
    return failure();
  }
  definition.body = std::move(*body);
  addStatement(location, std::move(definition));
  return success();
}

FailureOr<std::vector<SyntaxStatementId>>
SyntaxBuilder::parseNestedBody(function_ref<LogicalResult()> continuation) {
  std::vector<SyntaxStatementId> body;
  bodyStack.push_back(&body);
  const auto result = continuation();
  bodyStack.pop_back();
  if (failed(result)) {
    return failure();
  }
  return body;
}

LogicalResult SyntaxBuilder::scope(SMLoc location,
                                   function_ref<LogicalResult()> continuation) {
  auto body = parseNestedBody(continuation);
  if (failed(body)) {
    return failure();
  }
  addStatement(location, SyntaxScope{std::move(*body)});
  return success();
}

LogicalResult
SyntaxBuilder::ifStmt(SMLoc location, SyntaxExpressionId condition,
                      function_ref<LogicalResult()> thenContinuation,
                      function_ref<LogicalResult()> elseContinuation) {
  auto thenStatements = parseNestedBody(thenContinuation);
  if (failed(thenStatements)) {
    return failure();
  }
  auto elseStatements = parseNestedBody(elseContinuation);
  if (failed(elseStatements)) {
    return failure();
  }
  addStatement(location, SyntaxIf{
                             .condition = condition,
                             .thenStatements = std::move(*thenStatements),
                             .elseStatements = std::move(*elseStatements),
                         });
  return success();
}

LogicalResult
SyntaxBuilder::forStmt(SMLoc location, SyntaxFor loop,
                       function_ref<LogicalResult()> continuation) {
  auto body = parseNestedBody(continuation);
  if (failed(body)) {
    return failure();
  }
  loop.body = std::move(*body);
  addStatement(location, std::move(loop));
  return success();
}

LogicalResult
SyntaxBuilder::whileStmt(SMLoc location, SyntaxExpressionId condition,
                         function_ref<LogicalResult()> continuation) {
  auto body = parseNestedBody(continuation);
  if (failed(body)) {
    return failure();
  }
  addStatement(location, SyntaxWhile{
                             .condition = condition,
                             .body = std::move(*body),
                         });
  return success();
}

LogicalResult
SyntaxBuilder::switchStmt(SMLoc location, SyntaxExpressionId control,
                          function_ref<LogicalResult()> continuation) {
  SyntaxSwitch statement{
      .control = control,
      .cases = {},
      .defaultStatements = {},
  };
  switchStack.push_back(&statement);
  const auto result = continuation();
  switchStack.pop_back();
  if (failed(result)) {
    return failure();
  }
  addStatement(location, std::move(statement));
  return success();
}

LogicalResult
SyntaxBuilder::switchCase(SMLoc /*location*/,
                          const ArrayRef<SyntaxExpressionId> labels,
                          function_ref<LogicalResult()> continuation) {
  SyntaxSwitchCase switchCase;
  switchCase.labels = labels.vec();
  auto body = parseNestedBody(continuation);
  if (failed(body)) {
    return failure();
  }
  switchCase.body = std::move(*body);
  switchStack.back()->cases.push_back(std::move(switchCase));
  return success();
}

LogicalResult
SyntaxBuilder::switchDefault(SMLoc /*location*/,
                             function_ref<LogicalResult()> continuation) {
  auto body = parseNestedBody(continuation);
  if (failed(body)) {
    return failure();
  }
  switchStack.back()->defaultStatements = std::move(*body);
  return success();
}

} // namespace mlir::openqasm::frontend::detail
