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

#include "mqt/Target/OpenQASM/Detail/Frontend.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMLexer.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMSyntax.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/SMLoc.h"
#include "llvm/Support/SaveAndRestore.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace mlir::openqasm::frontend::detail {

/// A single-pass recursive-descent parser for OpenQASM.
///
/// The parser is target-independent. Its builder materializes a persistent
/// syntax program and stores expressions directly in its ID arena.
class Parser {
public:
  Parser(Lexer& lexer, SyntaxBuilder& sink) : lexer(lexer), sink(sink) {
    currentToken = lexer.next();
    nextToken = lexer.next();
  }

  [[nodiscard]] LogicalResult parseProgram() {
    bool hadError = false;
    while (!atEnd()) {
      if (failed(parseStatement())) {
        hadError = true;
        synchronizeAfterError();
      }
    }
    return success(!hadError);
  }

private:
  static constexpr size_t BLOCK_DEPTH_LIMIT = 64;
  static constexpr size_t RECURSIVE_EXPRESSION_DEPTH_LIMIT = 256;
  static constexpr size_t MODIFIER_DEPTH_LIMIT = 64;
  static constexpr size_t ARRAY_RANK_LIMIT = 7;

  //===--- Token scaffolding --------------------------------------------===//

  void advance() {
    currentToken = nextToken;
    nextToken = lexer.next();
  }

  void synchronizeAfterError() {
    while (!atEnd() && current().kind != TokenKind::Semicolon &&
           current().kind != TokenKind::RBrace) {
      advance();
    }
    if (!atEnd()) {
      advance();
    }
  }

  [[nodiscard]] const Token& current() const { return currentToken; }
  [[nodiscard]] const Token& peek() const { return nextToken; }
  [[nodiscard]] bool atEnd() const {
    return currentToken.kind == TokenKind::Eof;
  }

  [[nodiscard]] LogicalResult expect(const TokenKind kind) {
    if (current().kind != kind) {
      if (current().kind == TokenKind::UnsupportedKeyword) {
        return unsupportedKeyword();
      }
      return sink.error(current().loc, Twine("expected ") + describe(kind) +
                                           ", got " + describe(current().kind));
    }
    advance();
    return success();
  }

  [[nodiscard]] LogicalResult unsupportedKeyword() {
    return sink.error(current().loc, Twine("reserved keyword '") +
                                         current().spelling +
                                         "' is not supported");
  }

  /// The scalar type that a type keyword names, if any.
  [[nodiscard]] static std::optional<ScalarType> scalarType(TokenKind kind) {
    switch (kind) {
    case TokenKind::Bool:
      return ScalarType::Bool;
    case TokenKind::Int:
      return ScalarType::Int;
    case TokenKind::Uint:
      return ScalarType::Uint;
    case TokenKind::Float:
      return ScalarType::Float;
    case TokenKind::Angle:
      return ScalarType::Angle;
    default:
      return std::nullopt;
    }
  }

  [[nodiscard]] static std::optional<ModifierKind>
  modifierKind(TokenKind kind) {
    switch (kind) {
    case TokenKind::Inv:
      return ModifierKind::Inv;
    case TokenKind::Pow:
      return ModifierKind::Pow;
    case TokenKind::Ctrl:
      return ModifierKind::Ctrl;
    case TokenKind::NegCtrl:
      return ModifierKind::NegCtrl;
    default:
      return std::nullopt;
    }
  }

  [[nodiscard]] LogicalResult expectedIdentifier(const StringRef message) {
    if (current().kind == TokenKind::UnsupportedKeyword) {
      return unsupportedKeyword();
    }
    return sink.error(current().loc, message);
  }

  //===--- Program and statements ---------------------------------------===//

  [[nodiscard]] LogicalResult parseStatement() {
    switch (current().kind) {
    case TokenKind::OpenQASM:
      return parseVersion();
    case TokenKind::Include:
      return parseInclude();
    case TokenKind::Array:
      return parseArrayDeclaration();
    case TokenKind::Const:
    case TokenKind::Bool:
    case TokenKind::Int:
    case TokenKind::Uint:
    case TokenKind::Float:
    case TokenKind::Angle:
    case TokenKind::Duration:
      return parseScalarDeclaration(IOQualifier::None);
    case TokenKind::Let: {
      const auto loc = current().loc;
      advance();
      if (current().kind != TokenKind::Identifier) {
        return expectedIdentifier("expected an alias name");
      }
      SyntaxAlias alias{.identifier = current().identifier};
      advance();
      if (failed(expect(TokenKind::Equals))) {
        return failure();
      }
      while (true) {
        auto operand = parseGateOperand();
        if (failed(operand)) {
          return failure();
        }
        alias.operands.push_back(*operand);
        if (current().kind != TokenKind::DoublePlus) {
          break;
        }
        advance();
      }
      if (failed(expect(TokenKind::Semicolon))) {
        return failure();
      }
      sink.addStatement(loc, std::move(alias));
      return success();
    }
    case TokenKind::Qubit:
      return parseQuantumDecl(/*legacy=*/false);
    case TokenKind::Qreg:
      return parseQuantumDecl(/*legacy=*/true);
    case TokenKind::Bit:
      return parseClassicalDecl(/*isOutput=*/false);
    case TokenKind::CReg:
      return parseClassicalDecl(/*isOutput=*/false, /*legacy=*/true);
    case TokenKind::Output:
      return parseOutputDecl();
    case TokenKind::Input:
      return parseInputDecl();
    case TokenKind::Gate:
      return parseGateStatement();
    case TokenKind::Def:
      return parseSubroutineDefinition();
    case TokenKind::Return: {
      const auto location = current().loc;
      advance();
      std::optional<SyntaxExpressionId> value;
      if (current().kind != TokenKind::Semicolon) {
        auto expression = parseExpression();
        if (failed(expression)) {
          return failure();
        }
        value = *expression;
      }
      if (failed(expect(TokenKind::Semicolon))) {
        return failure();
      }
      sink.addStatement(location, SyntaxReturn{value});
      return success();
    }
    case TokenKind::Opaque:
      return parseGateStatement(/*opaque=*/true);
    case TokenKind::Barrier:
      return parseBarrier();
    case TokenKind::Reset:
      return parseReset();
    case TokenKind::Delay:
      return parseDelay();
    case TokenKind::Measure:
      return parseMeasure();
    case TokenKind::If:
      return parseIf();
    case TokenKind::For:
      return parseFor();
    case TokenKind::While:
      return parseWhile();
    case TokenKind::Break:
    case TokenKind::Continue: {
      const bool continuing = current().kind == TokenKind::Continue;
      const auto loc = current().loc;
      advance();
      if (failed(expect(TokenKind::Semicolon))) {
        return failure();
      }
      if (continuing) {
        sink.addStatement(loc, SyntaxContinue{});
      } else {
        sink.addStatement(loc, SyntaxBreak{});
      }
      return success();
    }
    case TokenKind::Switch:
      return parseSwitch();
    case TokenKind::Inv:
    case TokenKind::Pow:
    case TokenKind::Ctrl:
    case TokenKind::NegCtrl:
    case TokenKind::Gphase:
      return parseGateCallStatement();
    case TokenKind::Identifier:
      switch (peek().kind) {
      case TokenKind::LBracket:
      case TokenKind::Equals:
      case TokenKind::CompoundAssign:
        return parseAssignment();
      default:
        return parseGateCallStatement();
      }
    case TokenKind::UnterminatedComment:
      return sink.error(current().loc, "unterminated block comment");
    case TokenKind::UnsupportedKeyword:
      return unsupportedKeyword();
    default:
      return sink.error(current().loc, "unexpected token");
    }
  }

  /// Parse a `{ ... }` block or a single statement.
  [[nodiscard]] LogicalResult parseBlock() {
    if (blockDepth >= BLOCK_DEPTH_LIMIT) {
      return sink.error(current().loc,
                        Twine("block depth exceeds the limit of ") +
                            Twine(static_cast<unsigned>(BLOCK_DEPTH_LIMIT)));
    }
    const llvm::SaveAndRestore depthGuard(blockDepth, blockDepth + 1);
    if (current().kind == TokenKind::LBrace) {
      advance();
      while (!atEnd() && current().kind != TokenKind::RBrace) {
        if (failed(parseStatement())) {
          return failure();
        }
      }
      return expect(TokenKind::RBrace);
    }
    return parseStatement();
  }

  /// Parse a block and return its statements instead of adding them.
  [[nodiscard]] FailureOr<std::vector<SyntaxStatementId>> parseNestedBlock() {
    return sink.parseNestedBody([this] { return parseBlock(); });
  }

  //===--- Helpers ------------------------------------------------------===//

  [[nodiscard]] FailureOr<SyntaxExpressionId>
  parseEnclosedExpression(TokenKind open, TokenKind close) {
    if (failed(expect(open))) {
      return failure();
    }
    auto expr = parseExpression();
    if (failed(expr) || failed(expect(close))) {
      return failure();
    }
    return *expr;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseDesignator() {
    return parseEnclosedExpression(TokenKind::LBracket, TokenKind::RBracket);
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseParenthesizedExpression() {
    return parseEnclosedExpression(TokenKind::LParen, TokenKind::RParen);
  }

  [[nodiscard]] LogicalResult
  parseSubscript(std::optional<SyntaxExpressionId>& index,
                 std::optional<Slice>& slice,
                 std::vector<SyntaxExpressionId>* additional = nullptr) {
    if (failed(expect(TokenKind::LBracket))) {
      return failure();
    }
    auto first = parseArrayIndex(&slice);
    if (failed(first)) {
      return failure();
    }
    if (!slice || additional != nullptr) {
      index = *first;
    }
    while (additional != nullptr && current().kind == TokenKind::Comma) {
      advance();
      if (current().kind == TokenKind::RBracket) {
        break;
      }
      if (additional->size() + 1 >= ARRAY_RANK_LIMIT) {
        return sink.error(current().loc, "arrays support at most 7 indices");
      }
      auto next = parseArrayIndex();
      if (failed(next)) {
        return failure();
      }
      additional->push_back(*next);
    }
    return expect(TokenKind::RBracket);
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId>
  parseArrayIndex(std::optional<Slice>* slice = nullptr) {
    SyntaxExpression range;
    range.kind = Expr::Kind::Range;
    range.location = current().loc;
    if (current().kind != TokenKind::Colon) {
      auto first = parseExpression();
      if (failed(first)) {
        return failure();
      }
      if (current().kind != TokenKind::Colon) {
        return *first;
      }
      range.lhs = *first;
    }
    advance();
    if (current().kind != TokenKind::Colon &&
        current().kind != TokenKind::Comma &&
        current().kind != TokenKind::RBracket) {
      auto stop = parseExpression();
      if (failed(stop)) {
        return failure();
      }
      range.rhs = *stop;
    }
    if (current().kind == TokenKind::Colon) {
      range.step = range.rhs;
      range.rhs.reset();
      advance();
      if (current().kind != TokenKind::Comma &&
          current().kind != TokenKind::RBracket) {
        auto stop = parseExpression();
        if (failed(stop)) {
          return failure();
        }
        range.rhs = *stop;
      }
    }
    if (slice != nullptr) {
      *slice = Slice{.start = range.lhs, .step = range.step, .stop = range.rhs};
    }
    return sink.addExpression(std::move(range));
  }

  //===--- Version ------------------------------------------------------===//

  [[nodiscard]] LogicalResult parseVersion() {
    const auto loc = current().loc;
    advance(); // OPENQASM
    if (current().kind != TokenKind::FloatLiteral &&
        current().kind != TokenKind::IntegerLiteral) {
      return sink.error(current().loc,
                        "version must be a float or integer literal");
    }
    auto majorText = current().spelling;
    StringRef minorText;
    bool hasMinor = false;
    if (const auto separator = majorText.find('.');
        separator != StringRef::npos) {
      hasMinor = true;
      minorText = majorText.drop_front(separator + 1);
      majorText = majorText.take_front(separator);
    }
    const auto decimalDigits = [](const StringRef text) {
      return !text.empty() && llvm::all_of(text, [](const char value) {
        return value >= '0' && value <= '9';
      });
    };
    uint64_t major = 0;
    uint64_t minor = 0;
    if (!decimalDigits(majorText) || (hasMinor && !decimalDigits(minorText)) ||
        majorText.getAsInteger(10, major) ||
        (!minorText.empty() && minorText.getAsInteger(10, minor)) ||
        major > std::numeric_limits<uint32_t>::max() ||
        minor > std::numeric_limits<uint32_t>::max()) {
      return sink.error(current().loc, "invalid OpenQASM version string");
    }
    const Version version{
        .major = static_cast<uint32_t>(major),
        .minor = static_cast<uint32_t>(minor),
    };
    advance();
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    return sink.version(loc, version);
  }

  //===--- Include ------------------------------------------------------===//

  [[nodiscard]] LogicalResult parseInclude() {
    const auto loc = current().loc;
    if (blockDepth != 0) {
      return sink.error(loc, "include directives are only allowed globally");
    }
    advance(); // include
    if (current().kind != TokenKind::StringLiteral) {
      return sink.error(current().loc, "expected a string literal");
    }
    const auto filename = current().stringValue;
    advance();
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    return sink.include(loc, filename);
  }

  //===--- Declarations -------------------------------------------------===//

  [[nodiscard]] LogicalResult parseArrayDeclaration(bool output = false) {
    const auto loc = current().loc;
    advance(); // array
    if (failed(expect(TokenKind::LBracket))) {
      return failure();
    }
    SyntaxArrayDeclaration declaration;
    declaration.output = output;
    const auto elementKind = scalarType(current().kind);
    if (!elementKind) {
      return sink.error(current().loc, "unsupported array element type");
    }
    declaration.kind = *elementKind;
    advance();
    if (current().kind == TokenKind::LBracket) {
      auto width = parseDesignator();
      if (failed(width)) {
        return failure();
      }
      declaration.elementWidth.emplace(*width);
    }
    if (failed(expect(TokenKind::Comma))) {
      return failure();
    }
    while (true) {
      if (declaration.dimensions.size() >= ARRAY_RANK_LIMIT) {
        return sink.error(current().loc, "arrays support at most 7 dimensions");
      }
      auto length = parseExpression();
      if (failed(length)) {
        return failure();
      }
      declaration.dimensions.push_back(*length);
      if (current().kind != TokenKind::Comma) {
        break;
      }
      advance();
      if (current().kind == TokenKind::RBracket) {
        break;
      }
    }
    if (failed(expect(TokenKind::RBracket))) {
      return failure();
    }
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected array identifier");
    }
    declaration.identifier = current().identifier;
    advance();
    if (current().kind == TokenKind::Equals) {
      if (output) {
        return sink.error(current().loc,
                          "output declarations cannot have an initializer");
      }
      advance();
      auto initializer = parseArrayInitializer(0);
      if (failed(initializer)) {
        return failure();
      }
      declaration.initializer.emplace(std::move(*initializer));
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    sink.addStatement(loc, std::move(declaration));
    return success();
  }

  [[nodiscard]] FailureOr<SyntaxArrayInitializer>
  parseArrayInitializer(size_t depth) {
    const auto location = current().loc;
    if (current().kind != TokenKind::LBrace) {
      auto value = parseExpression();
      if (failed(value)) {
        return failure();
      }
      return SyntaxArrayInitializer{.location = location, .value = *value};
    }
    if (depth >= ARRAY_RANK_LIMIT) {
      return sink.error(location,
                        "array initializer nesting exceeds 7 dimensions");
    }
    advance();
    std::vector<SyntaxArrayInitializer> elements;
    while (current().kind != TokenKind::RBrace) {
      auto element = parseArrayInitializer(depth + 1);
      if (failed(element)) {
        return failure();
      }
      elements.push_back(std::move(*element));
      if (current().kind != TokenKind::Comma) {
        break;
      }
      advance();
    }
    if (failed(expect(TokenKind::RBrace))) {
      return failure();
    }
    return SyntaxArrayInitializer{
        .location = location,
        .value = std::move(elements),
    };
  }

  /// Parse a scalar declaration with an optional input/output qualifier.
  [[nodiscard]] LogicalResult parseScalarDeclaration(const IOQualifier io) {
    const auto loc = current().loc;

    bool isConst = false;
    if (io == IOQualifier::None && current().kind == TokenKind::Const) {
      isConst = true;
      advance(); // const
    }

    const auto kind = current().kind;
    switch (kind) {
    case TokenKind::Bool:
    case TokenKind::Int:
    case TokenKind::Uint:
    case TokenKind::Float:
    case TokenKind::Angle:
    case TokenKind::Duration:
      break;
    case TokenKind::UnsupportedKeyword:
      return unsupportedKeyword();
    default:
      return sink.error(current().loc, "expected a scalar type");
    }
    advance(); // type

    std::optional<SyntaxExpressionId> size;
    if ((kind == TokenKind::Angle || kind == TokenKind::Int ||
         kind == TokenKind::Uint || kind == TokenKind::Float) &&
        current().kind == TokenKind::LBracket) {
      auto designator = parseDesignator();
      if (failed(designator)) {
        return failure();
      }
      size = *designator;
    }
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected identifier");
    }
    const auto id = current().identifier;
    advance();

    const bool hasInitializer = current().kind == TokenKind::Equals;
    if (io != IOQualifier::None && hasInitializer) {
      return sink.error(current().loc,
                        io == IOQualifier::Input
                            ? "input declarations cannot have an initializer"
                            : "output declarations cannot have an initializer; "
                              "assign the output in a separate statement");
    }
    if (hasInitializer) {
      advance();
    }
    if (kind == TokenKind::Duration) {
      if (!hasInitializer) {
        return sink.error(loc, "duration declarations require an initializer");
      }
      auto duration = parseDuration(TokenKind::Semicolon);
      if (failed(duration)) {
        return failure();
      }
      sink.addStatement(loc, SyntaxDurationDeclaration{
                                 .identifier = id,
                                 .initializer = *duration,
                                 .isConst = isConst,
                             });
      return success();
    }
    if (isConst && !hasInitializer) {
      return sink.error(loc, Twine("'const' declaration of '") + id +
                                 "' requires an initializer");
    }

    Initializer initializer;
    if (hasInitializer) {
      auto parsed = parseInitializer();
      if (failed(parsed)) {
        return failure();
      }
      initializer = *parsed;
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    sink.addStatement(loc, SyntaxScalarDeclaration{
                               .kind = *scalarType(kind),
                               .identifier = id,
                               .size = size,
                               .initializer = initializer.value,
                               .isConst = isConst,
                               .io = io,
                           });
    return measureInto(loc, id, initializer.measureSource);
  }

  struct Initializer {
    std::optional<SyntaxExpressionId> value;
    std::optional<Operand> measureSource;
  };

  /// Parse the value after `=`: an expression or `measure <operand>`.
  [[nodiscard]] FailureOr<Initializer> parseInitializer() {
    Initializer initializer;
    if (current().kind == TokenKind::Measure) {
      advance();
      auto operand = parseGateOperand();
      if (failed(operand)) {
        return failure();
      }
      initializer.measureSource = *operand;
    } else {
      auto value = parseExpression();
      if (failed(value)) {
        return failure();
      }
      initializer.value = *value;
    }
    return initializer;
  }

  /// Emit the measurement that initializes the declared `id`, if any.
  [[nodiscard]] LogicalResult
  measureInto(SMLoc loc, StringRef id, const std::optional<Operand>& source) {
    if (!source) {
      return success();
    }
    BitReference target{
        .location = loc,
        .identifier = id,
        .index = std::nullopt,
    };
    sink.addStatement(loc, SyntaxMeasurement{
                               .target = std::move(target),
                               .source = *source,
                           });
    return success();
  }

  /// Parse `[<n>] <id>`, or `<id>[<n>]` after the OpenQASM 2 keywords.
  [[nodiscard]] LogicalResult
  parseRegisterName(bool legacy, StringRef& id,
                    std::optional<SyntaxExpressionId>& size) {
    const auto parseSize = [&]() -> LogicalResult {
      if (current().kind != TokenKind::LBracket) {
        return success();
      }
      auto designator = parseDesignator();
      if (failed(designator)) {
        return failure();
      }
      size = *designator;
      return success();
    };
    if (!legacy && failed(parseSize())) {
      return failure();
    }
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected identifier");
    }
    id = current().identifier;
    advance();
    return legacy ? parseSize() : success();
  }

  /// Parse `qubit[<n>] <id>;` or the legacy `qreg <id>[<n>];`.
  [[nodiscard]] LogicalResult parseQuantumDecl(bool legacy) {
    const auto loc = current().loc;
    advance(); // qubit or qreg
    StringRef id;
    std::optional<SyntaxExpressionId> size;
    if (failed(parseRegisterName(legacy, id, size)) ||
        failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    sink.addStatement(loc,
                      SyntaxQubitDeclaration{.identifier = id, .size = size});
    return success();
  }

  /// Parse `input float <id>;`.
  [[nodiscard]] LogicalResult parseInputDecl() {
    advance();
    if (current().kind != TokenKind::Float) {
      return sink.error(current().loc,
                        "only float input declarations are supported");
    }
    return parseScalarDeclaration(IOQualifier::Input);
  }

  /// Parse `output <classical-type> <id>;`.
  [[nodiscard]] LogicalResult parseOutputDecl() {
    advance(); // output
    if (current().kind == TokenKind::Array) {
      return parseArrayDeclaration(/*output=*/true);
    }
    if (current().kind == TokenKind::UnsupportedKeyword) {
      return unsupportedKeyword();
    }
    if (current().kind == TokenKind::Bit) {
      return parseClassicalDecl(/*isOutput=*/true);
    }
    if (current().kind == TokenKind::Bool || current().kind == TokenKind::Int ||
        current().kind == TokenKind::Uint ||
        current().kind == TokenKind::Float) {
      return parseScalarDeclaration(IOQualifier::Output);
    }
    if (current().kind == TokenKind::Angle ||
        current().kind == TokenKind::Duration) {
      return sink.error(current().loc,
                        "angle and duration outputs are not supported");
    }
    return sink.error(current().loc, "expected a classical output type");
  }

  /// Parse `bit[<n>] <id> (= <measurement>);` or the legacy `creg <id>[<n>];`.
  [[nodiscard]] LogicalResult parseClassicalDecl(bool isOutput,
                                                 bool legacy = false) {
    const auto loc = current().loc;
    advance(); // bit or creg
    StringRef id;
    std::optional<SyntaxExpressionId> size;
    if (failed(parseRegisterName(legacy, id, size))) {
      return failure();
    }

    if (isOutput && current().kind == TokenKind::Equals) {
      return sink.error(
          current().loc,
          "output declarations cannot have an initializer; assign the output "
          "in a separate statement");
    }
    Initializer initializer;
    if (!legacy && current().kind == TokenKind::Equals) {
      advance();
      auto parsed = parseInitializer();
      if (failed(parsed)) {
        return failure();
      }
      initializer = *parsed;
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    sink.addStatement(loc, SyntaxBitDeclaration{
                               .identifier = id,
                               .size = size,
                               .initializer = initializer.value,
                               .output = isOutput,
                           });
    return measureInto(loc, id, initializer.measureSource);
  }

  //===--- Assignment ---------------------------------------------------===//

  /// Parse an assignment.
  [[nodiscard]] LogicalResult parseAssignment() {
    const auto loc = current().loc;
    auto target = parseBitReference();
    if (failed(target)) {
      return failure();
    }

    const bool compound = current().kind == TokenKind::CompoundAssign;
    const auto compoundLocation = current().loc;
    const auto compoundSpelling = current().spelling;
    if (compound) {
      if (target->slice) {
        return sink.error(current().loc,
                          "indexed compound assignments are not supported");
      }
      advance();
    } else if (failed(expect(TokenKind::Equals))) {
      return failure();
    }

    if (!compound && current().kind == TokenKind::Measure) {
      advance();
      auto operand = parseGateOperand();
      if (failed(operand)) {
        return failure();
      }
      if (failed(expect(TokenKind::Semicolon))) {
        return failure();
      }
      sink.addStatement(loc, SyntaxMeasurement{
                                 .target = std::move(*target),
                                 .source = *operand,
                             });
      return success();
    }

    auto value = parseExpression();
    if (failed(value)) {
      return failure();
    }
    SyntaxExpressionId assignedValue = *value;
    std::optional<SyntaxExpressionId> compoundLhs;
    if (compound) {
      const auto kind = llvm::StringSwitch<std::optional<Expr::Kind>>(
                            compoundSpelling.drop_back())
                            .Case("+", Expr::Kind::Add)
                            .Case("-", Expr::Kind::Sub)
                            .Case("*", Expr::Kind::Mul)
                            .Case("/", Expr::Kind::Div)
                            .Case("%", Expr::Kind::Mod)
                            .Case("**", Expr::Kind::Pow)
                            .Case("&", Expr::Kind::BitAnd)
                            .Case("|", Expr::Kind::BitOr)
                            .Case("^", Expr::Kind::BitXor)
                            .Case("<<", Expr::Kind::ShiftLeft)
                            .Case(">>", Expr::Kind::ShiftRight)
                            .Default(std::nullopt);
      if (!kind) {
        return sink.error(compoundLocation,
                          "unsupported compound assignment operator");
      }
      SyntaxExpression previous;
      previous.location = loc;
      previous.kind =
          target->index ? Expr::Kind::Index : Expr::Kind::Identifier;
      previous.identifier = target->identifier;
      previous.lhs = target->index;
      previous.operands = target->additionalIndices;
      compoundLhs = sink.addExpression(previous);
      assignedValue =
          makeBinary(*kind, *compoundLhs, assignedValue, compoundLocation);
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    sink.addStatement(loc, SyntaxAssignment{
                               .target = std::move(*target),
                               .value = assignedValue,
                               .compoundLhs = compoundLhs,
                           });
    return success();
  }

  //===--- Measure ------------------------------------------------------===//

  [[nodiscard]] LogicalResult parseMeasure() {
    const auto loc = current().loc;
    advance(); // measure
    auto operand = parseGateOperand();
    if (failed(operand)) {
      return failure();
    }
    if (current().kind == TokenKind::Semicolon) {
      advance();
      sink.addStatement(
          loc, SyntaxMeasurement{.target = std::nullopt, .source = *operand});
      return success();
    }
    if (failed(expect(TokenKind::Arrow))) {
      return failure();
    }
    auto target = parseBitReference();
    if (failed(target)) {
      return failure();
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    sink.addStatement(loc, SyntaxMeasurement{
                               .target = std::move(*target),
                               .source = *operand,
                           });
    return success();
  }

  //===--- Reset --------------------------------------------------------===//

  [[nodiscard]] LogicalResult parseReset() {
    const auto loc = current().loc;
    advance(); // reset
    auto operand = parseGateOperand();
    if (failed(operand)) {
      return failure();
    }
    if (failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    sink.addStatement(loc, SyntaxReset{.operand = *operand});
    return success();
  }

  [[nodiscard]] FailureOr<DurationLiteral> parseDurationLiteral() {
    const auto& amount = current();
    const bool integer = amount.kind == TokenKind::IntegerLiteral;
    auto unit = peek().identifier;
    if (unit == "µs") {
      unit = "us";
    }
    if ((!integer && amount.kind != TokenKind::FloatLiteral) ||
        (unit != "dt" && unit != "ns" && unit != "us" && unit != "ms" &&
         unit != "s") ||
        (integer &&
         amount.spelling.find_first_not_of("0123456789_") != StringRef::npos) ||
        !std::all_of(amount.spelling.end(), peek().loc.getPointer(),
                     [](char ch) { return ch == ' ' || ch == '\t'; })) {
      return sink.error(
          amount.loc, "expected a duration name or a literal with a time unit");
    }
    DurationLiteral literal{.unit = unit};
    if (unit == "dt") {
      const auto ticks = amount.exactUnsignedValue();
      if (!ticks) {
        return sink.error(
            amount.loc,
            "duration in dt requires an unsigned 64-bit integer value");
      }
      literal.value = *ticks;
    } else if (amount.wideInteger) {
      const auto digits = withoutDigitSeparators(amount.spelling);
      double value = 0;
      if (StringRef(digits).getAsDouble(value) || !std::isfinite(value)) {
        return sink.error(amount.loc, "duration is too large");
      }
      literal.value = value;
    } else {
      literal.value =
          integer ? static_cast<double>(amount.intValue) : amount.floatValue;
    }
    advance(); // amount
    advance(); // unit
    return literal;
  }

  [[nodiscard]] FailureOr<SyntaxDuration>
  parseDuration(const TokenKind terminator) {
    SyntaxDuration duration;
    if (current().kind == TokenKind::Identifier) {
      duration = DurationReference{
          .location = current().loc,
          .identifier = current().identifier,
      };
      advance();
    } else {
      auto literal = parseDurationLiteral();
      if (failed(literal)) {
        return failure();
      }
      duration = *literal;
    }
    if (current().kind != terminator) {
      return sink.error(current().loc, Twine("expected ") +
                                           describe(terminator) +
                                           " after duration literal or name");
    }
    advance();
    return duration;
  }

  [[nodiscard]] LogicalResult parseDelay() {
    const auto loc = current().loc;
    advance(); // delay
    if (failed(expect(TokenKind::LBracket))) {
      return failure();
    }
    auto duration = parseDuration(TokenKind::RBracket);
    if (failed(duration)) {
      return failure();
    }
    auto operand = parseGateOperand();
    if (failed(operand) || failed(expect(TokenKind::Semicolon))) {
      return failure();
    }
    sink.addStatement(loc,
                      SyntaxDelay{.operand = *operand, .duration = *duration});
    return success();
  }

  //===--- Barrier ------------------------------------------------------===//

  [[nodiscard]] LogicalResult parseBarrier() {
    const auto loc = current().loc;
    advance(); // barrier
    SyntaxBarrier barrier;
    while (current().kind != TokenKind::Semicolon) {
      auto operand = parseGateOperand();
      if (failed(operand)) {
        return failure();
      }
      barrier.operands.push_back(*operand);
      if (current().kind != TokenKind::Semicolon &&
          failed(expect(TokenKind::Comma))) {
        return failure();
      }
    }
    advance(); // ;
    sink.addStatement(loc, std::move(barrier));
    return success();
  }

  //===--- Gate definitions and calls -----------------------------------===//

  [[nodiscard]] LogicalResult parseGateStatement(bool opaque = false) {
    const auto loc = current().loc;
    advance(); // gate or opaque
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected gate name");
    }
    SyntaxGateDefinition definition;
    definition.opaque = opaque;
    definition.identifier = current().identifier;
    advance();

    // Parse parameters
    if (current().kind == TokenKind::LParen) {
      advance();
      if (current().kind != TokenKind::RParen &&
          failed(parseIdentifierList(definition.parameters))) {
        return failure();
      }
      if (failed(expect(TokenKind::RParen))) {
        return failure();
      }
    }

    // Parse target qubits
    if (failed(parseIdentifierList(definition.qubits))) {
      return failure();
    }
    if (opaque) {
      if (failed(expect(TokenKind::Semicolon))) {
        return failure();
      }
    } else {
      if (current().kind != TokenKind::LBrace) {
        return sink.error(current().loc,
                          "expected '{' to begin gate definition body");
      }
      auto body = parseNestedBlock();
      if (failed(body)) {
        return failure();
      }
      definition.body = std::move(*body);
    }
    sink.addStatement(loc, std::move(definition));
    return success();
  }

  [[nodiscard]] LogicalResult parseGateCallStatement() {
    const bool mayBeSubroutine = current().kind == TokenKind::Identifier &&
                                 peek().kind == TokenKind::LParen;
    auto call = parseGateCall();
    if (failed(call)) {
      return failure();
    }
    const auto loc = call->location;
    if (mayBeSubroutine && call->modifiers.empty() && call->operands.empty()) {
      SyntaxExpression expression;
      expression.kind = Expr::Kind::Call;
      expression.location = loc;
      expression.identifier = call->identifier;
      expression.operands = std::move(call->parameters);
      const auto id = sink.addExpression(std::move(expression));
      sink.addStatement(loc, SyntaxSubroutineCallStatement{id});
      return success();
    }
    sink.addStatement(loc, std::move(*call));
    return success();
  }

  [[nodiscard]] FailureOr<SyntaxSubroutineType> parseSubroutineType() {
    SyntaxSubroutineType type;
    if (current().kind == TokenKind::Readonly ||
        current().kind == TokenKind::Mutable) {
      type.readonly = current().kind == TokenKind::Readonly;
      advance();
      if (failed(expect(TokenKind::Array)) ||
          failed(expect(TokenKind::LBracket))) {
        return failure();
      }
    }
    if (current().kind == TokenKind::Qubit && !type.readonly) {
      type.qubit = true;
    } else if (current().kind == TokenKind::Bit) {
      type.bitVector = true;
    } else if (const auto scalar = scalarType(current().kind)) {
      if (*scalar == ScalarType::Angle && !type.readonly) {
        return sink.error(current().loc,
                          "runtime angle subroutine types are not supported");
      }
      type.scalar = *scalar;
    } else {
      return sink.error(
          current().loc,
          "expected qubit, a scalar type or readonly/mutable array reference");
    }
    advance();
    if (current().kind == TokenKind::LBracket) {
      advance();
      if (type.qubit && current().kind == TokenKind::RBracket) {
        return sink.error(current().loc,
                          "qubit parameters require a fixed positive width");
      }
      auto width = parseExpression();
      if (failed(width) || failed(expect(TokenKind::RBracket))) {
        return failure();
      }
      type.width = *width;
    }
    if (type.readonly) {
      if (type.bitVector) {
        return sink.error(current().loc, "unsupported array element type");
      }
      if (failed(expect(TokenKind::Comma))) {
        return failure();
      }
      if (current().kind == TokenKind::Dim) {
        advance();
        if (failed(expect(TokenKind::Equals))) {
          return failure();
        }
        auto rank = parseExpression();
        if (failed(rank)) {
          return failure();
        }
        type.rank = *rank;
      } else {
        do {
          if (type.dimensions.size() >= ARRAY_RANK_LIMIT) {
            return sink.error(current().loc,
                              "arrays support at most 7 dimensions");
          }
          auto dimension = parseExpression();
          if (failed(dimension)) {
            return failure();
          }
          type.dimensions.push_back(*dimension);
          if (current().kind != TokenKind::Comma) {
            break;
          }
          advance();
        } while (current().kind != TokenKind::RBracket);
      }
      if (failed(expect(TokenKind::RBracket))) {
        return failure();
      }
    }
    return type;
  }

  [[nodiscard]] LogicalResult parseSubroutineDefinition() {
    const auto location = current().loc;
    advance();
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected subroutine name");
    }
    SyntaxSubroutineDefinition definition;
    definition.identifier = current().identifier;
    advance();
    if (failed(expect(TokenKind::LParen))) {
      return failure();
    }
    while (current().kind != TokenKind::RParen) {
      auto type = parseSubroutineType();
      if (failed(type)) {
        return failure();
      }
      if (current().kind != TokenKind::Identifier) {
        return expectedIdentifier("expected subroutine parameter name");
      }
      if (!definition.parameters.empty() &&
          type->qubit != definition.isQuantum()) {
        return sink.error(current().loc,
                          "quantum subroutines require only qubit parameters");
      }
      definition.parameters.push_back(
          {.type = std::move(*type), .identifier = current().identifier});
      advance();
      if (current().kind != TokenKind::RParen &&
          failed(expect(TokenKind::Comma))) {
        return failure();
      }
    }
    advance();
    if (current().kind == TokenKind::Arrow) {
      if (definition.isQuantum()) {
        return sink.error(current().loc,
                          "quantum subroutines must return void");
      }
      advance();
      auto type = parseSubroutineType();
      if (failed(type)) {
        return failure();
      }
      if (type->qubit) {
        return sink.error(location, "subroutines cannot return qubits");
      }
      if (type->readonly) {
        return sink.error(current().loc,
                          "subroutines cannot return array references");
      }
      definition.result = std::move(*type);
    }
    if (current().kind != TokenKind::LBrace) {
      return sink.error(current().loc, "expected subroutine body");
    }
    return sink.subroutineDefinition(location, std::move(definition),
                                     [this] { return parseBlock(); });
  }

  [[nodiscard]] LogicalResult parseCallArguments(auto& parameters) {
    advance();
    while (current().kind != TokenKind::RParen) {
      if (current().kind == TokenKind::HardwareQubit) {
        parameters.push_back(sink.addExpression({
            .location = current().loc,
            .integer = static_cast<uint64_t>(current().intValue),
            .kind = Expr::Kind::HardwareQubit,
        }));
        advance();
      } else {
        auto parameter = parseExpression();
        if (failed(parameter)) {
          return failure();
        }
        parameters.push_back(*parameter);
      }
      if (current().kind != TokenKind::RParen &&
          failed(expect(TokenKind::Comma))) {
        return failure();
      }
    }
    advance(); // )
    return success();
  }

  [[nodiscard]] FailureOr<SyntaxGateCall> parseGateCall() {
    SyntaxGateCall call;
    call.location = current().loc;

    while (const auto kind = modifierKind(current().kind)) {
      if (call.modifiers.size() >= MODIFIER_DEPTH_LIMIT) {
        return sink.error(
            current().loc,
            Twine("gate modifier depth exceeds the limit of ") +
                Twine(static_cast<unsigned>(MODIFIER_DEPTH_LIMIT)));
      }
      advance();
      Modifier modifier{.kind = *kind};
      if (*kind == ModifierKind::Pow ||
          (*kind != ModifierKind::Inv && current().kind == TokenKind::LParen)) {
        auto argument = parseParenthesizedExpression();
        if (failed(argument)) {
          return failure();
        }
        modifier.argument = *argument;
      }
      call.modifiers.push_back(modifier);
      if (failed(expect(TokenKind::At))) {
        return failure();
      }
    }

    switch (current().kind) {
    case TokenKind::Gphase: {
      call.identifier = "gphase";
      advance();
      break;
    }
    case TokenKind::Identifier: {
      call.identifier = current().identifier;
      advance();
      break;
    }
    default:
      if (current().kind == TokenKind::UnsupportedKeyword) {
        return unsupportedKeyword();
      }
      return sink.error(current().loc, "expected gate name");
    }

    // Parse parameters
    if (current().kind == TokenKind::LParen) {
      // OpenQASM 2 gate parameters use real arithmetic for integer literals.
      llvm::SaveAndRestore parameterGuard(realGateParameters,
                                          sink.isOpenQASM2());
      if (failed(parseCallArguments(call.parameters))) {
        return failure();
      }
    }

    if (current().kind == TokenKind::LBracket) {
      return sink.error(current().loc,
                        "gate-call designators are outside the supported "
                        "OpenQASM subset");
    }

    // Parse target qubits
    while (current().kind != TokenKind::Semicolon) {
      auto operand = parseGateOperand();
      if (failed(operand)) {
        return failure();
      }
      call.operands.push_back(*operand);
      if (current().kind != TokenKind::Semicolon &&
          failed(expect(TokenKind::Comma))) {
        return failure();
      }
    }
    advance(); // ;
    return call;
  }

  [[nodiscard]] FailureOr<Operand> parseGateOperand() {
    Operand operand;
    operand.location = current().loc;
    if (current().kind == TokenKind::HardwareQubit) {
      operand.hardwareQubit = static_cast<uint64_t>(current().intValue);
      advance();
      return operand;
    }
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected a gate operand");
    }
    operand.identifier = current().identifier;
    advance();
    if (current().kind == TokenKind::LBracket &&
        failed(parseSubscript(operand.index, operand.slice))) {
      return failure();
    }
    return operand;
  }

  [[nodiscard]] FailureOr<BitReference> parseBitReference() {
    BitReference reference;
    reference.location = current().loc;
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected an identifier");
    }
    reference.identifier = current().identifier;
    advance();
    if (current().kind == TokenKind::LBracket &&
        failed(parseSubscript(reference.index, reference.slice,
                              &reference.additionalIndices))) {
      return failure();
    }
    return reference;
  }

  [[nodiscard]] LogicalResult
  parseIdentifierList(std::vector<StringRef>& identifiers) {
    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected an identifier");
    }
    identifiers.push_back(current().identifier);
    advance();
    while (current().kind == TokenKind::Comma) {
      advance();
      if (current().kind != TokenKind::Identifier) {
        break;
      }
      identifiers.push_back(current().identifier);
      advance();
    }
    return success();
  }

  //===--- Control flow -------------------------------------------------===//

  [[nodiscard]] LogicalResult parseIf() {
    const auto loc = current().loc;
    advance(); // if
    auto condition = parseParenthesizedExpression();
    if (failed(condition)) {
      return failure();
    }
    SyntaxIf conditional;
    conditional.condition = *condition;
    auto thenStatements = parseNestedBlock();
    if (failed(thenStatements)) {
      return failure();
    }
    conditional.thenStatements = std::move(*thenStatements);
    if (current().kind == TokenKind::Else) {
      advance(); // else
      auto elseStatements = parseNestedBlock();
      if (failed(elseStatements)) {
        return failure();
      }
      conditional.elseStatements = std::move(*elseStatements);
    }
    sink.addStatement(loc, std::move(conditional));
    return success();
  }

  [[nodiscard]] LogicalResult parseSwitch() {
    const auto loc = current().loc;
    advance(); // switch
    auto control = parseParenthesizedExpression();
    if (failed(control)) {
      return failure();
    }
    SyntaxSwitch statement;
    statement.control = *control;
    if (failed(parseSwitchBody(statement))) {
      return failure();
    }
    sink.addStatement(loc, std::move(statement));
    return success();
  }

  [[nodiscard]] LogicalResult parseSwitchBody(SyntaxSwitch& statement) {
    if (failed(expect(TokenKind::LBrace))) {
      return failure();
    }
    bool sawCase = false;
    bool sawDefault = false;
    while (!atEnd() && current().kind != TokenKind::RBrace) {
      const auto loc = current().loc;
      if (current().kind == TokenKind::Case) {
        if (sawDefault) {
          return sink.error(loc, "case statements must precede default");
        }
        sawCase = true;
        advance(); // case
        SyntaxSwitchCase switchCase;
        while (true) {
          auto label = parseExpression();
          if (failed(label)) {
            return failure();
          }
          switchCase.labels.push_back(*label);
          if (current().kind != TokenKind::Comma) {
            break;
          }
          advance();
        }
        auto body = parseNestedBlock();
        if (failed(body)) {
          return failure();
        }
        switchCase.body = std::move(*body);
        statement.cases.push_back(std::move(switchCase));
        continue;
      }
      if (current().kind == TokenKind::Default) {
        if (sawDefault) {
          return sink.error(loc, "switch statement has multiple default cases");
        }
        sawDefault = true;
        advance(); // default
        auto body = parseNestedBlock();
        if (failed(body)) {
          return failure();
        }
        statement.defaultStatements = std::move(*body);
        continue;
      }
      return sink.error(current().loc,
                        "expected 'case' or 'default' in switch statement");
    }
    if (!sawCase) {
      return sink.error(current().loc,
                        "switch statement requires at least one case");
    }
    return expect(TokenKind::RBrace);
  }

  [[nodiscard]] LogicalResult parseFor() {
    const auto loc = current().loc;
    advance(); // for

    if (current().kind == TokenKind::UnsupportedKeyword) {
      return unsupportedKeyword();
    }
    SyntaxFor loop;
    const auto type = scalarType(current().kind);
    if (!type) {
      return sink.error(current().loc, "expected a scalar type after 'for'");
    }
    loop.type = *type;
    advance(); // type
    if (loop.type != ScalarType::Bool &&
        current().kind == TokenKind::LBracket) {
      auto width = parseDesignator();
      if (failed(width)) {
        return failure();
      }
      loop.width = *width;
    }

    if (current().kind != TokenKind::Identifier) {
      return expectedIdentifier("expected loop variable");
    }
    loop.inductionVariable = current().identifier;
    advance(); // identifier

    if (failed(expect(TokenKind::In))) {
      return failure();
    }
    if (current().kind != TokenKind::LBracket) {
      auto iterable = parseExpression();
      if (failed(iterable)) {
        return failure();
      }
      loop.iterable = *iterable;
      return parseForBody(loc, std::move(loop));
    }
    advance(); // [
    auto start = parseExpression();
    if (failed(start)) {
      return failure();
    }
    if (failed(expect(TokenKind::Colon))) {
      return failure();
    }
    auto second = parseExpression();
    if (failed(second)) {
      return failure();
    }

    SyntaxExpressionId step = 0;
    SyntaxExpressionId stop = 0;
    if (current().kind == TokenKind::Colon) {
      advance();
      auto third = parseExpression();
      if (failed(third)) {
        return failure();
      }
      step = *second;
      stop = *third;
    } else {
      SyntaxExpression one;
      one.location = loc;
      one.kind = Expr::Kind::Int;
      one.integer = 1;
      step = sink.addExpression(one);
      stop = *second;
    }
    if (failed(expect(TokenKind::RBracket))) {
      return failure();
    }

    loop.start = *start;
    loop.step = step;
    loop.stop = stop;
    return parseForBody(loc, std::move(loop));
  }

  [[nodiscard]] LogicalResult parseForBody(SMLoc loc, SyntaxFor loop) {
    auto body = parseNestedBlock();
    if (failed(body)) {
      return failure();
    }
    loop.body = std::move(*body);
    sink.addStatement(loc, std::move(loop));
    return success();
  }

  [[nodiscard]] LogicalResult parseWhile() {
    const auto loc = current().loc;
    advance(); // while
    auto condition = parseParenthesizedExpression();
    if (failed(condition)) {
      return failure();
    }
    auto body = parseNestedBlock();
    if (failed(body)) {
      return failure();
    }
    sink.addStatement(
        loc, SyntaxWhile{.condition = *condition, .body = std::move(*body)});
    return success();
  }

  //===--- Expressions --------------------------------------------------===//

  /// Parse an expression using OpenQASM's precedence hierarchy.
  [[nodiscard]] FailureOr<SyntaxExpressionId> parseExpression() {
    return parseBinary(/*minPrecedence=*/0);
  }

  struct BinaryOperator {
    Expr::Kind kind;
    /// Operators with a higher precedence bind tighter.
    unsigned precedence;
    /// Whether `a op b op c` is rejected instead of grouping to the left.
    bool nonAssociative = false;
  };

  /// The binary operator at the current token, if any.
  ///
  /// Exponentiation is not listed: it binds tighter than the unary operators
  /// and is parsed by `parsePower`.
  [[nodiscard]] std::optional<BinaryOperator> binaryOperator() const {
    switch (current().kind) {
    case TokenKind::DoublePlus:
      return BinaryOperator{.kind = Expr::Kind::Concat, .precedence = 0};
    case TokenKind::PipePipe:
      return BinaryOperator{.kind = Expr::Kind::Or, .precedence = 1};
    case TokenKind::AmpAmp:
      return BinaryOperator{.kind = Expr::Kind::And, .precedence = 2};
    case TokenKind::Pipe:
      return BinaryOperator{.kind = Expr::Kind::BitOr, .precedence = 3};
    case TokenKind::Caret:
      // OpenQASM 2 spells exponentiation `^`.
      if (sink.isOpenQASM2()) {
        return std::nullopt;
      }
      return BinaryOperator{.kind = Expr::Kind::BitXor, .precedence = 4};
    case TokenKind::Amp:
      return BinaryOperator{.kind = Expr::Kind::BitAnd, .precedence = 5};
    case TokenKind::EqualsEquals:
      return BinaryOperator{.kind = Expr::Kind::Equal, .precedence = 6};
    case TokenKind::NotEquals:
      return BinaryOperator{.kind = Expr::Kind::NotEqual, .precedence = 6};
    case TokenKind::Less:
      return BinaryOperator{
          .kind = Expr::Kind::Less, .precedence = 7, .nonAssociative = true};
    case TokenKind::LessEquals:
      return BinaryOperator{.kind = Expr::Kind::LessEqual,
                            .precedence = 7,
                            .nonAssociative = true};
    case TokenKind::Greater:
      return BinaryOperator{
          .kind = Expr::Kind::Greater, .precedence = 7, .nonAssociative = true};
    case TokenKind::GreaterEquals:
      return BinaryOperator{.kind = Expr::Kind::GreaterEqual,
                            .precedence = 7,
                            .nonAssociative = true};
    case TokenKind::ShiftLeft:
      return BinaryOperator{.kind = Expr::Kind::ShiftLeft, .precedence = 8};
    case TokenKind::ShiftRight:
      return BinaryOperator{.kind = Expr::Kind::ShiftRight, .precedence = 8};
    case TokenKind::Plus:
      return BinaryOperator{.kind = Expr::Kind::Add, .precedence = 9};
    case TokenKind::Minus:
      return BinaryOperator{.kind = Expr::Kind::Sub, .precedence = 9};
    case TokenKind::Asterisk:
      return BinaryOperator{.kind = Expr::Kind::Mul, .precedence = 10};
    case TokenKind::Slash:
      return BinaryOperator{.kind = Expr::Kind::Div, .precedence = 10};
    case TokenKind::Percent:
      return BinaryOperator{.kind = Expr::Kind::Mod, .precedence = 10};
    default:
      return std::nullopt;
    }
  }

  /// Parse unary expressions joined by binary operators of at least
  /// @p minPrecedence, grouping equal precedences to the left.
  [[nodiscard]] FailureOr<SyntaxExpressionId>
  parseBinary(unsigned minPrecedence) {
    auto lhs = parseUnary();
    if (failed(lhs)) {
      return failure();
    }
    SyntaxExpressionId result = *lhs;
    // A tighter operator would already belong to the right operand, unless
    // that operand stopped at a second non-associative operator.
    auto maxPrecedence = std::numeric_limits<unsigned>::max();
    while (const auto op = binaryOperator()) {
      if (op->precedence < minPrecedence || op->precedence > maxPrecedence) {
        break;
      }
      const auto loc = current().loc;
      advance();
      auto rhs = parseBinary(op->precedence + 1);
      if (failed(rhs)) {
        return failure();
      }
      result = makeBinary(op->kind, result, *rhs, loc);
      maxPrecedence = op->precedence - (op->nonAssociative ? 1 : 0);
    }
    return result;
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parseUnary() {
    ++recursiveExpressionDepth;
    auto depthGuard = llvm::scope_exit([&] { --recursiveExpressionDepth; });
    if (recursiveExpressionDepth > RECURSIVE_EXPRESSION_DEPTH_LIMIT) {
      return sink.error(
          current().loc,
          Twine("expression nesting exceeds the limit of ") +
              Twine(static_cast<unsigned>(RECURSIVE_EXPRESSION_DEPTH_LIMIT)));
    }
    if (current().kind == TokenKind::Minus ||
        current().kind == TokenKind::ExclamationPoint ||
        current().kind == TokenKind::Tilde) {
      const auto loc = current().loc;
      auto kind = Expr::Kind::Neg;
      if (current().kind == TokenKind::Tilde) {
        kind = Expr::Kind::BitNot;
      } else if (current().kind == TokenKind::ExclamationPoint) {
        kind = Expr::Kind::Not;
      }
      advance();
      auto operand = parseUnary();
      if (failed(operand)) {
        return failure();
      }
      SyntaxExpression expr;
      expr.location = loc;
      expr.kind = kind;
      expr.lhs = *operand;
      return sink.addExpression(std::move(expr));
    }
    return parsePower();
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parsePower() {
    auto lhs = parsePrimary();
    if (failed(lhs) ||
        (current().kind != TokenKind::DoubleAsterisk &&
         !(sink.isOpenQASM2() && current().kind == TokenKind::Caret))) {
      return lhs;
    }
    const auto loc = current().loc;
    advance();
    auto rhs = parseUnary();
    if (failed(rhs)) {
      return failure();
    }
    return makeBinary(Expr::Kind::Pow, *lhs, *rhs, loc);
  }

  [[nodiscard]] FailureOr<SyntaxExpressionId> parsePrimary() {
    SyntaxExpression expr;
    expr.location = current().loc;
    switch (current().kind) {
    case TokenKind::StringLiteral:
      expr.kind = Expr::Kind::BitString;
      expr.identifier = current().stringValue;
      if (expr.identifier.empty() ||
          !llvm::all_of(
              expr.identifier,
              [](char c) { return c == '0' || c == '1' || c == '_'; }) ||
          llvm::all_of(expr.identifier, [](char c) { return c == '_'; })) {
        return sink.error(current().loc, "bit strings require binary digits");
      }
      advance();
      return sink.addExpression(std::move(expr));
    case TokenKind::True:
    case TokenKind::False:
      expr.kind = Expr::Kind::Bool;
      expr.integer = current().kind == TokenKind::True ? 1 : 0;
      advance();
      return sink.addExpression(std::move(expr));
    case TokenKind::FloatLiteral:
      expr.kind = Expr::Kind::Float;
      expr.floatingPoint = current().floatValue;
      advance();
      return sink.addExpression(std::move(expr));
    case TokenKind::IntegerLiteral:
      expr.kind = Expr::Kind::Int;
      expr.integer = current().intValue;
      if (current().wideInteger) {
        expr.identifier = current().stringValue;
      }
      advance();
      if (realGateParameters) {
        const auto integer = sink.addExpression(expr);
        return sink.addExpression({
            .location = expr.location,
            .rhs = integer,
            .kind = Expr::Kind::FloatCast,
        });
      }
      return sink.addExpression(std::move(expr));
    case TokenKind::Bool:
    case TokenKind::Bit:
    case TokenKind::Int:
    case TokenKind::Uint:
    case TokenKind::Float:
    case TokenKind::Angle: {
      const auto type = current().kind;
      advance();
      std::optional<SyntaxExpressionId> size;
      if (current().kind == TokenKind::LBracket) {
        auto designator = parseDesignator();
        if (failed(designator)) {
          return failure();
        }
        size = *designator;
      }
      auto operand = parseParenthesizedExpression();
      if (failed(operand)) {
        return failure();
      }
      expr.kind = type == TokenKind::Int     ? Expr::Kind::IntCast
                  : type == TokenKind::Uint  ? Expr::Kind::UintCast
                  : type == TokenKind::Bool  ? Expr::Kind::BoolCast
                  : type == TokenKind::Float ? Expr::Kind::FloatCast
                  : type == TokenKind::Bit   ? Expr::Kind::BitCast
                                             : Expr::Kind::AngleCast;
      expr.lhs = size;
      expr.rhs = *operand;
      return sink.addExpression(std::move(expr));
    }
    case TokenKind::Identifier: {
      if (peek().kind == TokenKind::LParen) {
        const auto name = current().identifier;
        const auto kind = getMathFunctionKind(
            sink.isOpenQASM2() && name == "ln" ? "log" : name);
        if (!kind) {
          expr.kind = Expr::Kind::Call;
          expr.identifier = current().identifier;
          advance();
          if (failed(parseCallArguments(expr.operands))) {
            return failure();
          }
          return sink.addExpression(std::move(expr));
        }
        return parseBuiltinCall(*kind, expr);
      }
      expr.kind = Expr::Kind::Identifier;
      expr.identifier = current().identifier;
      advance();
      if (current().kind == TokenKind::LBracket) {
        if (failed(parseSubscript(expr.lhs, expr.slice, &expr.operands))) {
          return failure();
        }
        expr.kind = expr.slice ? Expr::Kind::Slice : Expr::Kind::Index;
      }
      return sink.addExpression(std::move(expr));
    }
    // `pow` is also a gate modifier, so it has a dedicated token.
    case TokenKind::Pow:
      return parseBuiltinCall(Expr::Kind::BuiltinPow, expr);
    case TokenKind::SizeOf:
      return parseBuiltinCall(Expr::Kind::SizeOf, expr);
    case TokenKind::LParen:
      return parseParenthesizedExpression();
    case TokenKind::UnsupportedKeyword:
      return unsupportedKeyword();
    default:
      return sink.error(current().loc, "expected expression");
    }
  }

  /// Parse the argument list of a call to the built-in function @p kind.
  [[nodiscard]] FailureOr<SyntaxExpressionId>
  parseBuiltinCall(Expr::Kind kind, SyntaxExpression expr) {
    expr.kind = kind;
    advance(); // function name

    if (failed(expect(TokenKind::LParen))) {
      return failure();
    }

    auto lhs = parseExpression();
    if (failed(lhs)) {
      return failure();
    }
    expr.lhs = *lhs;

    if (kind == Expr::Kind::BuiltinMod || kind == Expr::Kind::BuiltinPow ||
        kind == Expr::Kind::RotateLeft || kind == Expr::Kind::RotateRight ||
        (kind == Expr::Kind::SizeOf && current().kind == TokenKind::Comma)) {
      if (failed(expect(TokenKind::Comma))) {
        return failure();
      }
      auto rhs = parseExpression();
      if (failed(rhs)) {
        return failure();
      }
      expr.rhs = *rhs;
    }

    if (failed(expect(TokenKind::RParen))) {
      return failure();
    }
    return sink.addExpression(std::move(expr));
  }

  [[nodiscard]] SyntaxExpressionId makeBinary(const Expr::Kind kind,
                                              SyntaxExpressionId lhs,
                                              SyntaxExpressionId rhs,
                                              const SMLoc loc) {
    SyntaxExpression expr;
    expr.location = loc;
    expr.kind = kind;
    expr.lhs = lhs;
    expr.rhs = rhs;
    return sink.addExpression(std::move(expr));
  }

  // Parser collaborators are mandatory and outlive this single parse.
  Lexer& lexer;
  SyntaxBuilder& sink;
  Token currentToken;
  Token nextToken;
  bool realGateParameters = false;
  size_t blockDepth = 0;
  size_t recursiveExpressionDepth = 0;
};

} // namespace mlir::openqasm::frontend::detail
