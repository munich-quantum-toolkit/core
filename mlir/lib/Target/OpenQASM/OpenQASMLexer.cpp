/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Target/OpenQASM/Detail/OpenQASMLexer.h"

#include "mqt/Target/OpenQASM/Detail/OpenQASMUnicode.h"

#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ConvertUTF.h"
#include "llvm/Support/Error.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <system_error>

#ifdef __APPLE__
#include <cerrno>
#include <xlocale.h>
#endif

namespace mlir::openqasm::frontend::detail {

[[nodiscard]] static bool canContinueIdentifier(char c) {
  return llvm::isAlnum(c) || c == '_';
}

namespace {
struct DecodedCodePoint {
  uint32_t value = 0;
  size_t width = 0;
};
} // namespace

[[nodiscard]] static std::optional<DecodedCodePoint>
decodeCodePoint(const char* position, const char* end) {
  const auto* source = reinterpret_cast<const llvm::UTF8*>(position);
  const auto* const begin = source;
  const auto* const sourceEnd = reinterpret_cast<const llvm::UTF8*>(end);
  llvm::UTF32 codePoint = 0;
  if (llvm::convertUTF8Sequence(&source, sourceEnd, &codePoint,
                                llvm::strictConversion) != llvm::conversionOK) {
    return std::nullopt;
  }
  return DecodedCodePoint{
      .value = codePoint,
      .width = static_cast<size_t>(source - begin),
  };
}

[[nodiscard]] static TokenKind keywordKind(StringRef text) {
  static const DenseMap<StringRef, TokenKind> KEYWORDS{
      {"OPENQASM", TokenKind::OpenQASM},
      {"include", TokenKind::Include},
      {"const", TokenKind::Const},
      {"array", TokenKind::Array},
      {"readonly", TokenKind::Readonly},
      {"mutable", TokenKind::Mutable},
      {"qubit", TokenKind::Qubit},
      {"qreg", TokenKind::Qreg},
      {"bit", TokenKind::Bit},
      {"creg", TokenKind::CReg},
      {"gate", TokenKind::Gate},
      {"opaque", TokenKind::Opaque},
      {"input", TokenKind::Input},
      {"output", TokenKind::Output},
      {"barrier", TokenKind::Barrier},
      {"reset", TokenKind::Reset},
      {"delay", TokenKind::Delay},
      {"measure", TokenKind::Measure},
      {"if", TokenKind::If},
      {"else", TokenKind::Else},
      {"for", TokenKind::For},
      {"while", TokenKind::While},
      {"break", TokenKind::Break},
      {"continue", TokenKind::Continue},
      {"switch", TokenKind::Switch},
      {"case", TokenKind::Case},
      {"default", TokenKind::Default},
      {"in", TokenKind::In},
      {"gphase", TokenKind::Gphase},
      {"inv", TokenKind::Inv},
      {"pow", TokenKind::Pow},
      {"sizeof", TokenKind::SizeOf},
      {"ctrl", TokenKind::Ctrl},
      {"negctrl", TokenKind::NegCtrl},
      {"int", TokenKind::Int},
      {"uint", TokenKind::Uint},
      {"bool", TokenKind::Bool},
      {"float", TokenKind::Float},
      {"angle", TokenKind::Angle},
      {"duration", TokenKind::Duration},
      {"true", TokenKind::True},
      {"false", TokenKind::False},
      {"def", TokenKind::Def},
      {"return", TokenKind::Return},
      {"defcalgrammar", TokenKind::UnsupportedKeyword},
      {"cal", TokenKind::UnsupportedKeyword},
      {"defcal", TokenKind::UnsupportedKeyword},
      {"extern", TokenKind::UnsupportedKeyword},
      {"box", TokenKind::UnsupportedKeyword},
      {"let", TokenKind::Let},
      {"end", TokenKind::UnsupportedKeyword},
      {"pragma", TokenKind::UnsupportedKeyword},
      {"complex", TokenKind::UnsupportedKeyword},
      {"void", TokenKind::UnsupportedKeyword},
      {"stretch", TokenKind::UnsupportedKeyword},
      {"durationof", TokenKind::UnsupportedKeyword},
      {"im", TokenKind::UnsupportedKeyword},
  };
  return KEYWORDS.lookup_or(text, TokenKind::Identifier);
}

std::optional<uint64_t> Token::exactUnsignedValue() const {
  if (kind == TokenKind::IntegerLiteral && !wideInteger) {
    return intValue;
  }
  if (kind != TokenKind::FloatLiteral) {
    return std::nullopt;
  }
  // Binary128 represents every uint64_t exactly, including integer-valued
  // decimal or scientific literals that lose precision in binary64.
  const auto digits = withoutDigitSeparators(spelling);
  APFloat number(APFloat::IEEEquad());
  const auto status = llvm::expectedToOptional(
      number.convertFromString(digits, APFloat::rmNearestTiesToEven));
  llvm::APSInt ticks(64);
  bool exact = false;
  if (status != APFloat::opOK ||
      number.convertToInteger(ticks, APFloat::rmTowardZero, &exact) !=
          APFloat::opOK ||
      !exact) {
    return std::nullopt;
  }
  return ticks.getZExtValue();
}

StringRef describe(const TokenKind kind) {
  switch (kind) {
  case TokenKind::Eof:
    return "end of input";
  case TokenKind::Error:
    return "invalid token";
  case TokenKind::UnterminatedComment:
    return "unterminated block comment";
  case TokenKind::UnsupportedKeyword:
    return "unsupported reserved keyword";
  case TokenKind::Identifier:
    return "identifier";
  case TokenKind::HardwareQubit:
    return "hardware qubit";
  case TokenKind::StringLiteral:
    return "string literal";
  case TokenKind::IntegerLiteral:
    return "integer literal";
  case TokenKind::FloatLiteral:
    return "float literal";
  case TokenKind::LParen:
    return "'('";
  case TokenKind::RParen:
    return "')'";
  case TokenKind::LBracket:
    return "'['";
  case TokenKind::RBracket:
    return "']'";
  case TokenKind::LBrace:
    return "'{'";
  case TokenKind::RBrace:
    return "'}'";
  case TokenKind::Comma:
    return "','";
  case TokenKind::Semicolon:
    return "';'";
  case TokenKind::Colon:
    return "':'";
  case TokenKind::Arrow:
    return "'->'";
  case TokenKind::At:
    return "'@'";
  case TokenKind::Equals:
    return "'='";
  default:
    return "token";
  }
}

const char* Lexer::skipTrivia() {
  while (!atEnd()) {
    const char c = *cur;
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      ++cur;
      continue;
    }
    if (c == '/' && peek() == '/') {
      // Line comment
      cur += 2;
      while (!atEnd() && *cur != '\n') {
        ++cur;
      }
      continue;
    }
    if (c == '/' && peek() == '*') {
      // Block comment
      const char* start = cur;
      cur += 2;
      while (!atEnd() && (*cur != '*' || peek() != '/')) {
        ++cur;
      }
      if (atEnd()) {
        // Report unterminated block comment
        return start;
      }
      // Consume the closing */
      cur += 2;
      continue;
    }
    break;
  }
  return nullptr;
}

Token Lexer::lexIdentifierOrKeyword(const char* start) {
  while (!atEnd()) {
    if (canContinueIdentifier(*cur)) {
      ++cur;
      continue;
    }
    if (static_cast<unsigned char>(*cur) < 0x80) {
      break;
    }
    const auto codePoint = decodeCodePoint(cur, end);
    if (!codePoint || !isOpenQASMIdentifierCodePoint(codePoint->value)) {
      break;
    }
    cur += codePoint->width;
  }
  const StringRef text(start, static_cast<size_t>(cur - start));
  Token token;
  token.loc = SMLoc::getFromPointer(start);
  token.spelling = text;
  token.kind = keywordKind(text);
  if (token.kind == TokenKind::Identifier) {
    token.identifier = text;
  }
  return token;
}

/// Convert decimal floating-point digits without separators, correctly
/// rounded. Return false if `digits` is not a complete decimal literal.
static bool parseDecimalFloat(StringRef digits, double& value) {
// libc++ never defines __cpp_lib_to_chars and ships floating-point from_chars
// in its dylib only from LLVM 20 (macOS 26), as its availability macro reports.
#if (defined(_LIBCPP_VERSION) &&                                               \
     defined(_LIBCPP_AVAILABILITY_HAS_FROM_CHARS_FLOATING_POINT) &&            \
     _LIBCPP_AVAILABILITY_HAS_FROM_CHARS_FLOATING_POINT) ||                    \
    (!defined(_LIBCPP_VERSION) && defined(__cpp_lib_to_chars))
  const auto [end, error] =
      std::from_chars(digits.begin(), digits.end(), value);
  if (error != std::errc::result_out_of_range) {
    return error == std::errc{} && end == digits.end();
  }
#elif defined(__APPLE__)
  // Older macOS targets lack it; strtod_l rounds correctly, too, and a null
  // locale selects the C locale (xlocale(3)).
  llvm::SmallString<64> terminated(digits);
  errno = 0;
  char* end = nullptr;
  value = strtod_l(terminated.c_str(), &end, nullptr);
  if (errno != ERANGE) {
    return end == terminated.end();
  }
#endif
  // APFloat keeps the previous underflow and overflow results.
  return !digits.getAsDouble(value);
}

Token Lexer::lexNumber(const char* start) {
  unsigned radix = 10;
  bool isFloat = false;
  const char* digits = start;
  if (*start == '0' && (peek() == 'b' || peek() == 'B' || peek() == 'o' ||
                        peek() == 'O' || peek() == 'x' || peek() == 'X')) {
    const char prefix = peek();
    radix = prefix == 'b' || prefix == 'B'   ? 2
            : prefix == 'o' || prefix == 'O' ? 8
                                             : 16;
    cur += 2;
    digits = cur;
    while (!atEnd() && (llvm::isAlnum(*cur) || *cur == '_')) {
      ++cur;
    }
  } else {
    const auto consumeDigits = [&] {
      while (!atEnd() && (llvm::isDigit(*cur) || *cur == '_')) {
        ++cur;
      }
    };
    consumeDigits();
    if (!atEnd() && *cur == '.') {
      isFloat = true;
      ++cur;
      consumeDigits();
    }
    if (!atEnd() && (*cur == 'e' || *cur == 'E')) {
      isFloat = true;
      ++cur;
      if (!atEnd() && (*cur == '+' || *cur == '-')) {
        ++cur;
      }
      consumeDigits();
    }
  }
  Token token;
  token.loc = SMLoc::getFromPointer(start);
  token.spelling = StringRef(start, static_cast<size_t>(cur - start));
  StringRef digitText(digits, static_cast<size_t>(cur - digits));
  llvm::SmallString<64> normalized;
  const auto validDigit = [radix](char c) {
    return llvm::hexDigitValue(c) < radix;
  };
  if (digitText.contains('_')) {
    for (const auto [i, c] : llvm::enumerate(digitText)) {
      if (c != '_') {
        normalized.push_back(c);
      } else if (i == 0 || i + 1 == digitText.size() ||
                 !validDigit(digitText[i - 1]) ||
                 !validDigit(digitText[i + 1])) {
        token.kind = TokenKind::Error;
        return token;
      }
    }
    digitText = normalized;
  }
  if (isFloat) {
    token.kind = parseDecimalFloat(digitText, token.floatValue) &&
                         std::isfinite(token.floatValue)
                     ? TokenKind::FloatLiteral
                     : TokenKind::Error;
  } else {
    token.kind = TokenKind::IntegerLiteral;
    if (digitText.getAsInteger(radix, token.intValue)) {
      // Distinguish a valid wide integer from an invalid radix prefix or digit.
      if (digitText.empty() || !llvm::all_of(digitText, validDigit)) {
        token.kind = TokenKind::Error;
        return token;
      }
      token.wideInteger = true;
      token.stringValue = token.spelling;
      token.intValue = 0;
    }
  }
  return token;
}

Token Lexer::lexString(const char* start, const char quote) {
  ++cur; // consume opening quote
  const char* contentStart = cur;
  const char* invalidCharacter = nullptr;
  while (!atEnd() && *cur != quote) {
    if (invalidCharacter == nullptr &&
        (*cur == '\r' || *cur == '\n' || *cur == '\t')) {
      invalidCharacter = cur;
    }
    ++cur;
  }
  Token token;
  token.loc = SMLoc::getFromPointer(start);
  if (atEnd()) {
    token.kind = TokenKind::Error;
    return token;
  }
  if (contentStart == cur) {
    invalidCharacter = cur;
  }
  if (invalidCharacter != nullptr) {
    token.kind = TokenKind::Error;
    token.loc = SMLoc::getFromPointer(invalidCharacter);
    ++cur; // consume closing quote
    return token;
  }
  token.kind = TokenKind::StringLiteral;
  token.stringValue =
      StringRef(contentStart, static_cast<size_t>(cur - contentStart));
  ++cur; // consume closing quote
  return token;
}

Token Lexer::lexHardwareQubit(const char* start) {
  ++cur; // consume '$'
  const char* digitsStart = cur;
  while (!atEnd() && llvm::isDigit(*cur)) {
    ++cur;
  }
  Token token;
  token.loc = SMLoc::getFromPointer(start);
  const StringRef digits(digitsStart, static_cast<size_t>(cur - digitsStart));
  if (digits.empty() || digits.getAsInteger(10, token.intValue)) {
    token.kind = TokenKind::Error;
    return token;
  }
  token.kind = TokenKind::HardwareQubit;
  return token;
}

Token Lexer::next() {
  const char* unterminatedComment = skipTrivia();

  Token token;
  if (unterminatedComment != nullptr) {
    token.loc = SMLoc::getFromPointer(unterminatedComment);
    token.kind = TokenKind::UnterminatedComment;
    return token;
  }

  token.loc = SMLoc::getFromPointer(cur);
  if (atEnd()) {
    token.kind = TokenKind::Eof;
    return token;
  }

  const char* start = cur;
  const char c = *cur;

  if (llvm::isAlpha(c) || c == '_') {
    return lexIdentifierOrKeyword(start);
  }
  const auto remaining = static_cast<size_t>(end - cur);
  if (c == '#' && remaining >= 4 && StringRef(cur, 4) == "#dim" &&
      (remaining == 4 || !canContinueIdentifier(cur[4]))) {
    cur += 4;
    token.kind = TokenKind::Dim;
    token.spelling = StringRef(start, 4);
    return token;
  }
  if (c == '#' && remaining >= 7 && StringRef(cur, 7) == "#pragma" &&
      (remaining == 7 || !canContinueIdentifier(cur[7]))) {
    cur += 7;
    token.kind = TokenKind::UnsupportedKeyword;
    token.spelling = StringRef(start, 7);
    return token;
  }
  if (static_cast<unsigned char>(c) >= 0x80) {
    const auto codePoint = decodeCodePoint(cur, end);
    if (codePoint && isOpenQASMIdentifierCodePoint(codePoint->value)) {
      return lexIdentifierOrKeyword(start);
    }
    cur += codePoint ? codePoint->width : 1;
    token.kind = TokenKind::Error;
    token.spelling = StringRef(start, static_cast<size_t>(cur - start));
    return token;
  }
  // A float literal may lead with a dot
  if (llvm::isDigit(c) || (c == '.' && llvm::isDigit(peek()))) {
    return lexNumber(start);
  }
  if (c == '"' || c == '\'') {
    return lexString(start, c);
  }
  if (c == '$') {
    return lexHardwareQubit(start);
  }

  // Punctuation and operators
  const auto single = [&](const TokenKind kind) {
    ++cur;
    token.kind = kind;
    token.spelling = StringRef(start, 1);
    return token;
  };
  const auto twoChar = [&](const TokenKind kind) {
    cur += 2;
    token.kind = kind;
    token.spelling = StringRef(start, 2);
    return token;
  };
  const auto threeChar = [&](const TokenKind kind) {
    cur += 3;
    token.kind = kind;
    token.spelling = StringRef(start, 3);
    return token;
  };

  switch (c) {
  case '(':
    return single(TokenKind::LParen);
  case ')':
    return single(TokenKind::RParen);
  case '[':
    return single(TokenKind::LBracket);
  case ']':
    return single(TokenKind::RBracket);
  case '{':
    return single(TokenKind::LBrace);
  case '}':
    return single(TokenKind::RBrace);
  case ',':
    return single(TokenKind::Comma);
  case ';':
    return single(TokenKind::Semicolon);
  case ':':
    return single(TokenKind::Colon);
  case '@': {
    auto line = StringRef(cur, remaining);
    if (line.consume_front(SCRATCH_ANNOTATION) &&
        line.ltrim(" \t").find_first_of("\r\n") == 0) {
      cur += SCRATCH_ANNOTATION.size();
      token.kind = TokenKind::ScratchAnnotation;
      token.spelling = SCRATCH_ANNOTATION;
      return token;
    }
    return single(TokenKind::At);
  }
  case '~':
    return peek() == '=' ? twoChar(TokenKind::CompoundAssign)
                         : single(TokenKind::Tilde);
  case '=':
    return peek() == '=' ? twoChar(TokenKind::EqualsEquals)
                         : single(TokenKind::Equals);
  case '!':
    return peek() == '=' ? twoChar(TokenKind::NotEquals)
                         : single(TokenKind::ExclamationPoint);
  case '<':
    if (peek() == '<') {
      return cur + 2 < end && cur[2] == '='
                 ? threeChar(TokenKind::CompoundAssign)
                 : twoChar(TokenKind::ShiftLeft);
    }
    return peek() == '=' ? twoChar(TokenKind::LessEquals)
                         : single(TokenKind::Less);
  case '>':
    if (peek() == '>') {
      return cur + 2 < end && cur[2] == '='
                 ? threeChar(TokenKind::CompoundAssign)
                 : twoChar(TokenKind::ShiftRight);
    }
    return peek() == '=' ? twoChar(TokenKind::GreaterEquals)
                         : single(TokenKind::Greater);
  case '+':
    if (peek() == '+') {
      return twoChar(TokenKind::DoublePlus);
    }
    return peek() == '=' ? twoChar(TokenKind::CompoundAssign)
                         : single(TokenKind::Plus);
  case '-':
    if (peek() == '>') {
      return twoChar(TokenKind::Arrow);
    }
    return peek() == '=' ? twoChar(TokenKind::CompoundAssign)
                         : single(TokenKind::Minus);
  case '*':
    if (peek() == '*') {
      return cur + 2 < end && cur[2] == '='
                 ? threeChar(TokenKind::CompoundAssign)
                 : twoChar(TokenKind::DoubleAsterisk);
    }
    return peek() == '=' ? twoChar(TokenKind::CompoundAssign)
                         : single(TokenKind::Asterisk);
  case '/':
    return peek() == '=' ? twoChar(TokenKind::CompoundAssign)
                         : single(TokenKind::Slash);
  case '&':
    if (peek() == '&') {
      return twoChar(TokenKind::AmpAmp);
    }
    if (peek() == '=') {
      return twoChar(TokenKind::CompoundAssign);
    }
    return single(TokenKind::Amp);
  case '|':
    if (peek() == '|') {
      return twoChar(TokenKind::PipePipe);
    }
    if (peek() == '=') {
      return twoChar(TokenKind::CompoundAssign);
    }
    return single(TokenKind::Pipe);
  case '%':
    return peek() == '=' ? twoChar(TokenKind::CompoundAssign)
                         : single(TokenKind::Percent);
  case '^':
    if (peek() == '=') {
      return twoChar(TokenKind::CompoundAssign);
    }
    return single(TokenKind::Caret);
  default:
    break;
  }

  return single(TokenKind::Error);
}

} // namespace mlir::openqasm::frontend::detail
