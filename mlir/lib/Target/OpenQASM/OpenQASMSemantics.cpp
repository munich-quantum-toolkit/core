/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "mqt/Target/OpenQASM/Detail/OpenQASMSemantics.h"

#include "mqt/Target/OpenQASM/Detail/Frontend.h"
#include "mqt/Target/OpenQASM/Detail/GateCatalog.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMLexer.h"
#include "mqt/Target/OpenQASM/Detail/OpenQASMSyntax.h"

#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Analysis/Presburger/PresburgerSpace.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/DynamicAPInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SMLoc.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/SourceMgr.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace mlir::openqasm::frontend::detail {

bool areDisjoint(StaticArraySlice lhs, StaticArraySlice rhs) {
  const auto last = [](StaticArraySlice slice, int64_t& end) {
    return slice.size > 0 && slice.stride != 0 &&
           slice.stride != std::numeric_limits<int64_t>::min() &&
           !llvm::MulOverflow(slice.size - 1, slice.stride, end) &&
           !llvm::AddOverflow(slice.offset, end, end);
  };
  int64_t leftLast = 0;
  int64_t rightLast = 0;
  if (lhs.offset < 0 || rhs.offset < 0 || !last(lhs, leftLast) ||
      !last(rhs, rightLast)) {
    return false;
  }
  return std::max(lhs.offset, leftLast) < std::min(rhs.offset, rightLast) ||
         std::max(rhs.offset, rightLast) < std::min(lhs.offset, leftLast) ||
         (lhs.offset - rhs.offset) % std::gcd(lhs.stride, rhs.stride) != 0;
}

namespace {

// Classical arrays lower to stack storage; registers do not share this budget.
constexpr uint64_t ARRAY_ELEMENT_LIMIT = 100'000;
constexpr size_t EXPRESSION_DEPTH_LIMIT = 256;
constexpr size_t TYPED_STATEMENT_LIMIT = 100'000'000;
constexpr size_t AFFINE_DISTINCTNESS_COMPARISON_LIMIT = 1'024;
constexpr uint32_t DEFAULT_ANGLE_WIDTH = 52;
constexpr uint32_t MAX_ANGLE_WIDTH = 52;
constexpr double TWO_PI = 2.0 * std::numbers::pi;
constexpr uint64_t TWO_PI_BITS = 0x401921FB54442D18ULL;
constexpr uint64_t TWO_PI_ODD_SIGNIFICAND = 0x3243F6A8885A3ULL;
constexpr uint64_t DOUBLE_FRACTION_MASK = (uint64_t{1} << 52U) - 1U;
constexpr uint64_t DOUBLE_EXPONENT_MASK = 0x7FFU;

static_assert(std::bit_cast<uint64_t>(TWO_PI) == TWO_PI_BITS);

struct FixedAngle {
  uint64_t bits = 0;
  uint32_t bitWidth = DEFAULT_ANGLE_WIDTH;
};

struct Constant {
  ScalarType type = ScalarType::Int;
  unsigned integerWidth = 0;
  std::variant<bool, int64_t, uint64_t, double, FixedAngle> value = int64_t{0};
};

enum class SymbolKind : uint8_t {
  Scalar,
  Array,
  GateLocalScalar,
  Constant,
  Duration,
  Register,
  Alias,
  GateParameter,
  GateQubit,
};

struct Symbol {
  SymbolKind kind = SymbolKind::Scalar;
  ScalarType type = ScalarType::Int;
  uint32_t id = 0;
  std::optional<Constant> constant;
  // Duration names borrow their resolved literal from the syntax program.
  const DurationLiteral* duration = nullptr;
  unsigned integerWidth = 0;
  unsigned angleWidth = 0;
};

} // namespace

[[nodiscard]] static uint64_t angleMask(const uint32_t bitWidth) {
  assert(bitWidth >= 1 && bitWidth <= MAX_ANGLE_WIDTH);
  return (uint64_t{1} << bitWidth) - 1U;
}

[[nodiscard]] static llvm::APInt
roundUnsignedQuotient(const llvm::APInt& numerator,
                      const llvm::APInt& denominator) {
  const auto quotient = numerator.udiv(denominator);
  const auto remainder = numerator.urem(denominator);
  const auto twiceRemainder = remainder.shl(1U);
  const auto roundUp = twiceRemainder.ugt(denominator) ||
                       (twiceRemainder == denominator && quotient[0]);
  return roundUp ? quotient + 1U : quotient;
}

[[nodiscard]] static uint64_t
quantizeAngleMagnitude(const uint64_t significand, const int32_t binaryExponent,
                       const uint32_t bitWidth) {
  constexpr unsigned workingWidth = 128;
  const llvm::APInt modulus(workingWidth, TWO_PI_ODD_SIGNIFICAND);
  const llvm::APInt magnitude(workingWidth, significand);
  llvm::APInt rounded(workingWidth, 0);

  if (binaryExponent >= 0) {
    auto power = llvm::APInt(workingWidth, 2);
    auto factor = llvm::APInt(workingWidth, 1);
    auto exponent = static_cast<uint32_t>(binaryExponent);
    while (exponent != 0) {
      if ((exponent & 1U) != 0) {
        factor = (factor * power).urem(modulus);
      }
      power = (power * power).urem(modulus);
      exponent >>= 1U;
    }
    const auto remainder = (magnitude.urem(modulus) * factor).urem(modulus);
    rounded = roundUnsignedQuotient(remainder.shl(bitWidth), modulus);
  } else {
    const auto scaledExponent = binaryExponent + static_cast<int32_t>(bitWidth);
    if (scaledExponent >= 0) {
      rounded = roundUnsignedQuotient(
          magnitude.shl(static_cast<unsigned>(scaledExponent)), modulus);
    } else {
      const auto denominatorShift = static_cast<unsigned>(-scaledExponent);
      // The numerator has at most 53 bits and the odd denominator has 50.
      // Five more denominator bits put even the largest numerator below half.
      if (denominatorShift >= 5U) {
        return 0;
      }
      rounded = roundUnsignedQuotient(magnitude, modulus.shl(denominatorShift));
    }
  }

  return rounded.trunc(bitWidth).getZExtValue();
}

[[nodiscard]] static std::optional<uint64_t>
quantizeAngle(const double radians, const uint32_t bitWidth) {
  if (bitWidth < 1 || bitWidth > MAX_ANGLE_WIDTH || !std::isfinite(radians)) {
    return std::nullopt;
  }

  const auto representation = std::bit_cast<uint64_t>(radians);
  const auto exponent =
      static_cast<uint32_t>((representation >> 52U) & DOUBLE_EXPONENT_MASK);
  const auto fraction = representation & DOUBLE_FRACTION_MASK;
  if (exponent == 0 && fraction == 0) {
    return 0;
  }

  const auto significand =
      exponent == 0 ? fraction : fraction | (uint64_t{1} << 52U);
  // The binary64 value of 2*π is TWO_PI_ODD_SIGNIFICAND * 2^-47.
  const auto binaryExponent =
      exponent == 0 ? -1027 : static_cast<int32_t>(exponent) - 1028;
  auto result = quantizeAngleMagnitude(significand, binaryExponent, bitWidth);
  if ((representation >> 63U) != 0) {
    result = (uint64_t{0} - result) & angleMask(bitWidth);
  }
  return result;
}

[[nodiscard]] static double angleToRadians(const FixedAngle angle) {
  assert(angle.bitWidth >= 1 && angle.bitWidth <= MAX_ANGLE_WIDTH);
  return static_cast<double>(angle.bits) *
         std::ldexp(TWO_PI, -static_cast<int>(angle.bitWidth));
}

[[nodiscard]] static FixedAngle resizeAngle(const FixedAngle angle,
                                            const uint32_t targetWidth) {
  assert(targetWidth >= 1 && targetWidth <= MAX_ANGLE_WIDTH);
  if (angle.bitWidth == targetWidth) {
    return angle;
  }
  if (angle.bitWidth < targetWidth) {
    return {
        .bits = angle.bits << (targetWidth - angle.bitWidth),
        .bitWidth = targetWidth,
    };
  }

  const auto discardedWidth = angle.bitWidth - targetWidth;
  auto retained = angle.bits >> discardedWidth;
  const auto discarded = angle.bits & ((uint64_t{1} << discardedWidth) - 1U);
  const auto halfway = uint64_t{1} << (discardedWidth - 1U);
  if (discarded > halfway || (discarded == halfway && (retained & 1U) != 0)) {
    ++retained;
  }
  return {.bits = retained & angleMask(targetWidth), .bitWidth = targetWidth};
}

[[nodiscard]] static bool isInteger(const ScalarType type) {
  return type == ScalarType::Int || type == ScalarType::Uint;
}

[[nodiscard]] static StringRef scalarTypeName(const ScalarType type) {
  switch (type) {
  case ScalarType::Bool:
    return "bool";
  case ScalarType::Int:
    return "int";
  case ScalarType::Uint:
    return "uint";
  case ScalarType::Float:
    return "float";
  case ScalarType::Angle:
    return "angle";
  }
  llvm_unreachable("unknown scalar type");
}

[[nodiscard]] static bool
belongsToStdGates(const GateAvailability availability) {
  return availability == GateAvailability::StandardLibrary ||
         availability == GateAvailability::StandardLibraryAndQELib1;
}

[[nodiscard]] static bool belongsToQELib1(const GateAvailability availability) {
  return availability == GateAvailability::QELib1 ||
         availability == GateAvailability::StandardLibraryAndQELib1;
}

[[nodiscard]] static double asDouble(const Constant& constant) {
  return std::visit(
      [](const auto value) {
        using T = std::remove_cvref_t<decltype(value)>;
        if constexpr (std::is_same_v<T, FixedAngle>) {
          return angleToRadians(value);
        } else {
          return static_cast<double>(value);
        }
      },
      constant.value);
}

[[nodiscard]] static std::optional<int64_t> asSigned(const Constant& constant) {
  if (constant.type == ScalarType::Uint) {
    const auto value = std::get<uint64_t>(constant.value);
    if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      return std::nullopt;
    }
    return static_cast<int64_t>(value);
  }
  return std::get<int64_t>(constant.value);
}

/// Return the bits of a Boolean or integer constant.
[[nodiscard]] static uint64_t unsignedBits(const Constant& constant) {
  if (constant.type == ScalarType::Bool) {
    return static_cast<uint64_t>(std::get<bool>(constant.value));
  }
  return constant.type == ScalarType::Uint
             ? std::get<uint64_t>(constant.value)
             : static_cast<uint64_t>(std::get<int64_t>(constant.value));
}

/// Recover a folded scalar from a typed expression.
///
/// Typed angles store radians and no longer carry their fixed-point bits.
[[nodiscard]] static Constant scalarConstant(const ScalarExpression& node) {
  assert(node.kind == ExpressionKind::Constant &&
         node.type != ScalarType::Angle);
  return std::visit(
      [&](auto value) {
        return Constant{
            .type = node.type,
            .integerWidth = node.integerWidth,
            .value = value,
        };
      },
      node.constant);
}

/// Check a folded or typed integer before using it as an unsigned operand.
[[nodiscard]] static bool fitsUnsigned(const auto& value, unsigned width) {
  if (const auto* integer = std::get_if<int64_t>(&value)) {
    return *integer >= 0 &&
           llvm::isUIntN(width, static_cast<uint64_t>(*integer));
  }
  return llvm::isUIntN(width, std::get<uint64_t>(value));
}

[[nodiscard]] static bool canImplicitlyPromote(const Constant& initializer,
                                               const ScalarType destination) {
  if (initializer.type == destination) {
    return true;
  }
  switch (initializer.type) {
  case ScalarType::Bool:
    return destination == ScalarType::Int || destination == ScalarType::Uint ||
           destination == ScalarType::Float;
  case ScalarType::Int:
    return destination == ScalarType::Float ||
           (destination == ScalarType::Uint &&
            std::get<int64_t>(initializer.value) >= 0);
  case ScalarType::Uint:
    return destination == ScalarType::Float ||
           (destination == ScalarType::Int &&
            std::get<uint64_t>(initializer.value) <=
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
  case ScalarType::Float:
    return destination == ScalarType::Angle;
  case ScalarType::Angle:
    return false;
  }
  llvm_unreachable("unknown scalar type");
}

/// Every narrower unsigned integer fits the language's signed machine integer.
static void promoteIntegerConstant(Constant& value) {
  if (value.type == ScalarType::Uint && value.integerWidth > 0 &&
      value.integerWidth < 64) {
    value.type = ScalarType::Int;
    value.value = static_cast<int64_t>(std::get<uint64_t>(value.value));
  }
}

// The lexer has already checked digits and separators; scalar widths remain
// restricted to 64 bits, but bit-register literals may be wider.
[[nodiscard]] static llvm::APInt parseWideInteger(StringRef spelling) {
  const auto digits = withoutDigitSeparators(spelling);
  StringRef normalized(digits);
  const uint8_t radix = normalized.consume_front_insensitive("0x")   ? 16
                        : normalized.consume_front_insensitive("0o") ? 8
                        : normalized.consume_front_insensitive("0b") ? 2
                                                                     : 10;
  // The constructor avoids the costly full-width multiply in getAsInteger.
  return {static_cast<unsigned>(normalized.size() * 4), normalized, radix};
}

/// Order two constants after converting both to the comparison type `type`.
[[nodiscard]] static int compareConstants(ScalarType type, const Constant& lhs,
                                          const Constant& rhs) {
  const auto order = [](auto left, auto right) {
    if (left < right) {
      return -1;
    }
    return left > right ? 1 : 0;
  };
  switch (type) {
  case ScalarType::Bool:
    return std::get<bool>(lhs.value) == std::get<bool>(rhs.value) ? 0 : 1;
  case ScalarType::Angle:
    // The caller converts both angles to a common width.
    return order(std::get<FixedAngle>(lhs.value).bits,
                 std::get<FixedAngle>(rhs.value).bits);
  case ScalarType::Float:
    return order(asDouble(lhs), asDouble(rhs));
  case ScalarType::Uint:
    return order(unsignedBits(lhs), unsignedBits(rhs));
  case ScalarType::Int:
    // An unsigned operand reaches a signed comparison only when narrower.
    return order(*asSigned(lhs), *asSigned(rhs));
  }
  llvm_unreachable("unknown scalar type");
}

namespace {

#define MQT_OQ3_TRY_ASSIGN(NAME, EXPRESSION)                                   \
  auto NAME##Result = (EXPRESSION);                                            \
  if (::mlir::failed(NAME##Result)) {                                          \
    return ::mlir::failure();                                                  \
  }                                                                            \
  /* NOLINTNEXTLINE(bugprone-macro-parentheses) */                             \
  auto NAME = std::move(*NAME##Result)

class SemanticAnalyzer {
public:
  SemanticAnalyzer(const SyntaxProgram& syntaxProgram,
                   const llvm::SourceMgr& sourceManager, GatePolicy policy)
      : syntax(syntaxProgram),
        sourceLocations_(sourceManager, syntax.includeContexts),
        gatePolicy(policy),
        constantExpressionStatus(syntax.expressions.size(), 0) {
    // Typed programs mirror the syntax closely; avoid regrowing them.
    program.expressions.reserve(syntax.expressions.size());
    program.statements.reserve(syntax.statements.size());
    enterScope();
  }

  [[nodiscard]] AnalysisResult run() {
    if (failed(analyzeVersion()) || failed(validateExpressionDepth()) ||
        failed(analyzeTopLevelBody()) || failed(finalizeOutputs())) {
      assert(failureDiagnostic.has_value());
      return {
          .program = nullptr,
          .diagnostics = {std::move(*failureDiagnostic)},
      };
    }
    return {
        .program = std::make_unique<TypedProgram>(std::move(program)),
        .diagnostics = {},
    };
  }

private:
  struct AffineForm {
    SmallVector<llvm::DynamicAPInt> coefficients;
    llvm::DynamicAPInt constant{0};
  };

  // One bit per initialized bit-register or classical-array element.
  using BitInitialization = llvm::BitVector;
  struct Induction {
    std::optional<unsigned> dimension;
    int64_t lower = 0;
    int64_t upper = 0;
    // Zero denotes an unknown or empty range.
    int64_t step = 0;
  };
  // Track c[scale * i + offset]. A write to c[i] does not establish
  // c[n-1-i] in the same iteration, even if both span the same range.
  using IndexedWrite = std::tuple<RegisterId, ScalarId, int64_t, int64_t>;
  // Two buckets keep a single write inline.
  using IndexedWrites = llvm::SmallDenseSet<IndexedWrite, 2>;
  struct Initialization {
    std::vector<std::shared_ptr<BitInitialization>> bits;
    IndexedWrites indexedWrites;
    BitVector scalars;

    [[nodiscard]] BitInitialization& writable(size_t reg) {
      auto& mask = bits[reg];
      if (mask.use_count() != 1) {
        mask = std::make_shared<BitInitialization>(*mask);
      }
      return *mask;
    }

    void intersect(const Initialization& other) {
      llvm::set_intersect(indexedWrites, other.indexedWrites);
      scalars &= other.scalars;
      for (auto [reg, mask] : llvm::enumerate(bits)) {
        if (mask != other.bits[reg]) {
          writable(reg) &= *other.bits[reg];
        }
      }
    }
  };

  struct FlowState {
    Initialization init;
    std::vector<uint64_t> scalarGenerations;
    std::vector<std::optional<ExpressionId>> affineScalarValues;
  };
  struct LoopExits {
    size_t scope;
    bool isWhile;
    bool hasBreak = false;
    std::optional<Initialization> common;
    std::vector<uint64_t> generations;
  };
  SmallVector<LoopExits, 1> loopExits;
  bool reachable = true;
  bool activePath = true;

  // Retain only facts visible outside the loop, regardless of branch locals.
  void recordExit(bool continuing) {
    auto& exits = loopExits.back();
    const auto& scope = scopes[exits.scope];
    exits.generations.resize(scope.scalars);
    for (auto [saved, current] :
         llvm::zip(exits.generations, scalarGenerations)) {
      saved = std::max(saved, current);
    }
    if (continuing && exits.isWhile) {
      return;
    }
    exits.hasBreak |= !continuing;
    if (exits.common) {
      exits.common->intersect(init);
    } else {
      exits.common = init;
      exits.common->bits.resize(scope.registers);
      exits.common->scalars.resize(scope.scalars);
    }
  }

  [[nodiscard]] FlowState snapshot() const {
    return {init, scalarGenerations, affineScalarValues};
  }

  void restore(const FlowState& state) {
    assert(state.init.bits.size() == init.bits.size() &&
           state.init.scalars.size() == init.scalars.size() &&
           "flow state restored across a scope boundary");
    init = state.init;
    scalarGenerations = state.scalarGenerations;
    affineScalarValues = state.affineScalarValues;
  }

  /// Intersect the current path with `other`, which shares its scopes.
  ///
  /// A scalar keeps its affine value only if neither path reassigned it since
  /// `entryGenerations` or both paths assigned the same affine value.
  void joinFlow(const FlowState& other, ArrayRef<uint64_t> entryGenerations) {
    init.intersect(other.init);
    for (size_t scalar = 0; scalar < scalarGenerations.size(); ++scalar) {
      const auto otherGeneration = other.scalarGenerations[scalar];
      if (scalarGenerations[scalar] == entryGenerations[scalar] &&
          otherGeneration == entryGenerations[scalar]) {
        continue;
      }
      scalarGenerations[scalar] =
          std::max(scalarGenerations[scalar], otherGeneration);
      auto& value = affineScalarValues[scalar];
      const auto& otherValue = other.affineScalarValues[scalar];
      if (!value || !otherValue || !sameAffineValue(*value, *otherValue)) {
        value.reset();
      }
    }
  }

  // A scalar reassigned on any iteration has no known value after the loop.
  void forgetLoopAssignments(ArrayRef<uint64_t> entryGenerations,
                             const LoopExits& exits) {
    for (auto [current, saved] :
         llvm::zip(scalarGenerations, exits.generations)) {
      current = std::max(current, saved);
    }
    for (auto [entry, current, value] : llvm::zip_equal(
             entryGenerations, scalarGenerations, affineScalarValues)) {
      if (current != entry) {
        value.reset();
      }
    }
  }

  // The analyzed syntax and source manager are mandatory and outlive this run.
  const SyntaxProgram& syntax;
  mutable SourceLocationResolver sourceLocations_;
  GatePolicy gatePolicy;
  TypedProgram program;
  struct Scope {
    llvm::StringMap<Symbol> symbols;
    size_t registers;
    unsigned scalars;
  };
  SmallVector<Scope> scopes;
  llvm::StringMap<GateId> customGates;
  llvm::StringMap<uint32_t> subroutines_;
  StringRef activeSubroutine_;
  Initialization init;
  std::vector<uint64_t> scalarGenerations;
  std::vector<std::optional<ExpressionId>> affineScalarValues;
  /// Typed IDs remain stable; analysis slots are reused after lexical scope
  /// exit.
  std::vector<size_t> registerStateSlots_;
  std::vector<size_t> scalarStateSlots_;
  // An empty mask has no elements left to track. This includes initialized
  // arrays and borrowed views whose callers checked the selected elements.
  std::vector<size_t> arrayStateSlots_;
  // Each enclosing loop reserves one coefficient, used only for proven ranges.
  llvm::SmallDenseMap<ScalarId, Induction> activeInductions;
  llvm::DenseSet<ScalarId> loopVariantScalars;
  // A nested index can depend on outer loop bounds as well as its own.
  size_t dynamicQubitIndices_ = 0;
  SmallVector<AffineForm> dependentBounds;
  std::vector<ProgramOutput> implicitOutputs;
  std::vector<ProgramOutput> explicitOutputs;
  std::vector<int8_t> constantExpressionStatus;
  // Set while evaluating an operand that `&&` or `||` skips. Such operands
  // are only type-checked; see valueFailure.
  bool typeCheckOnly_ = false;
  // Reuse the nodes created while deciding whether sizeof is constant.
  llvm::DenseMap<SyntaxExpressionId, ExpressionId> sizeOfExpressions_;
  std::optional<std::pair<SyntaxExpressionId, ExpressionId>> assignmentLhs_;
  StringRef activeGate_;
  bool stdGatesIncluded_ = false;
  bool qelib1Included_ = false;
  std::set<uint64_t> hardwareQubits;
  uint64_t totalArrayElements = 0;
  std::optional<SyntaxIncludeContextId> currentIncludeContext;
  mutable std::optional<Diagnostic> failureDiagnostic;

  void enterScope() {
    scopes.push_back({
        .symbols = {},
        .registers = init.bits.size(),
        .scalars = init.scalars.size(),
    });
  }

  void leaveScope() {
    const auto& scope = scopes.back();
    for (const auto& entry : scope.symbols) {
      const auto& symbol = entry.getValue();
      if (symbol.kind == SymbolKind::Register) {
        registerStateSlots_[symbol.id] = std::numeric_limits<size_t>::max();
      } else if (symbol.kind == SymbolKind::Array) {
        arrayStateSlots_[symbol.id] = std::numeric_limits<size_t>::max();
      } else if (symbol.kind == SymbolKind::Scalar ||
                 symbol.kind == SymbolKind::GateLocalScalar) {
        scalarStateSlots_[symbol.id] = std::numeric_limits<size_t>::max();
      }
    }
    init.bits.resize(scope.registers);
    init.scalars.resize(scope.scalars);
    scalarGenerations.resize(scope.scalars);
    affineScalarValues.resize(scope.scalars);
    scopes.pop_back();
  }

  [[nodiscard]] std::optional<ExpressionId>
  affineScalarValue(ScalarId scalar) const {
    if (scalar < scalarStateSlots_.size()) {
      const auto slot = scalarStateSlots_[scalar];
      if (slot < affineScalarValues.size()) {
        return affineScalarValues[slot];
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] SourceLocation getSourceLocation(const SMLoc location) const {
    return sourceLocations_.resolve(location, currentIncludeContext);
  }

  [[nodiscard]] LogicalResult fail(SourceLocation location,
                                   const Twine& message) const {
    assert(!failureDiagnostic.has_value());
    failureDiagnostic =
        Diagnostic{.location = std::move(location), .message = message.str()};
    return failure();
  }

  [[nodiscard]] LogicalResult fail(const SMLoc location,
                                   const Twine& message) const {
    return fail(getSourceLocation(location), message);
  }

  [[nodiscard]] static Constant zeroConstant(ScalarType type, unsigned width) {
    switch (type) {
    case ScalarType::Int:
      return Constant{.type = type, .integerWidth = width, .value = int64_t{0}};
    case ScalarType::Uint:
      return Constant{
          .type = type,
          .integerWidth = width,
          .value = uint64_t{0},
      };
    case ScalarType::Float:
      return Constant{.type = type, .value = 0.0};
    case ScalarType::Angle:
      return Constant{
          .type = type,
          .value =
              FixedAngle{
                  .bitWidth = width != 0 ? width : DEFAULT_ANGLE_WIDTH,
              },
      };
    case ScalarType::Bool:
      return Constant{.type = type, .value = false};
    }
    llvm_unreachable("unknown scalar type");
  }

  /// Fail for an operand value, such as a zero divisor or an overflow.
  ///
  /// Operands that `&&` or `||` skip only need a type, so they get a zero of
  /// the result type instead of a diagnostic.
  [[nodiscard]] FailureOr<Constant>
  valueFailure(const SMLoc location, const Twine& message,
               const ScalarType type, const unsigned width = 0) const {
    if (!typeCheckOnly_) {
      return fail(location, message);
    }
    return zeroConstant(type, width);
  }

  // The emitter evaluates affine index expressions in signed i64.
  static constexpr auto AFFINE_MIN = std::numeric_limits<int64_t>::min();
  static constexpr auto AFFINE_MAX = std::numeric_limits<int64_t>::max();

  [[nodiscard]] AffineForm constantAffineForm(int64_t value) const {
    return {
        .coefficients =
            SmallVector<llvm::DynamicAPInt>(activeInductions.size()),
        .constant = llvm::DynamicAPInt(value),
    };
  }

  [[nodiscard]] std::optional<AffineForm>
  integerForm(const ScalarExpression& expr) const {
    if (const auto value = asSigned(scalarConstant(expr))) {
      return constantAffineForm(*value);
    }
    return std::nullopt;
  }

  [[nodiscard]] static bool isAffineConstant(const AffineForm& form) {
    return llvm::all_of(form.coefficients,
                        [](const auto& value) { return value == 0; });
  }

  [[nodiscard]] static AffineForm addAffineForms(const AffineForm& lhs,
                                                 const AffineForm& rhs) {
    assert(lhs.coefficients.size() == rhs.coefficients.size());
    auto result = lhs;
    for (const auto [index, value] : llvm::enumerate(rhs.coefficients)) {
      result.coefficients[index] += value;
    }
    result.constant += rhs.constant;
    return result;
  }

  [[nodiscard]] static AffineForm negateAffineForm(const AffineForm& form) {
    auto result = form;
    for (auto& coefficient : result.coefficients) {
      coefficient = -coefficient;
    }
    result.constant = -result.constant;
    return result;
  }

  [[nodiscard]] static AffineForm
  scaleAffineForm(const AffineForm& form, const llvm::DynamicAPInt& scale) {
    auto result = form;
    for (auto& coefficient : result.coefficients) {
      coefficient *= scale;
    }
    result.constant *= scale;
    return result;
  }

  [[nodiscard]] SmallVector<DynamicAPInt>
  affineConstraint(const AffineForm& form) const {
    // Outer bounds have zero coefficients for loops entered since.
    auto result = form.coefficients;
    result.resize(activeInductions.size());
    result.push_back(form.constant);
    return result;
  }

  using Bound = presburger::BoundType;
  // Materialize independent bounds only for relational queries.
  [[nodiscard]] presburger::IntegerPolyhedron indexDomain() const {
    presburger::IntegerPolyhedron domain(
        presburger::PresburgerSpace::getSetSpace(activeInductions.size()));
    for (const auto& bound : dependentBounds) {
      domain.addInequality(affineConstraint(bound));
    }
    for (const auto& iv : llvm::make_second_range(activeInductions)) {
      if (iv.dimension && iv.step != 0) {
        domain.addBound(Bound::LB, *iv.dimension, iv.lower);
        domain.addBound(Bound::UB, *iv.dimension, iv.upper);
      }
    }
    return domain;
  }

  [[nodiscard]] bool provesBound(const AffineForm& form, Bound type,
                                 int64_t bound) const {
    const bool upper = type == Bound::UB;
    const auto exact = [&] {
      auto candidate = indexDomain();
      candidate.addBound(upper ? Bound::LB : Bound::UB, affineConstraint(form),
                         DynamicAPInt(bound) + (upper ? 1 : -1));
      return candidate.isIntegerEmpty();
    };
    // A dependent loop can restrict outer dimensions even if unused here.
    auto extreme = form.constant;
    for (const auto& iv : llvm::make_second_range(activeInductions)) {
      if (!iv.dimension) {
        continue;
      }
      const auto& coefficient = form.coefficients[*iv.dimension];
      if (iv.step == 0) {
        if (coefficient != 0) {
          return exact();
        }
      } else {
        extreme +=
            coefficient * ((coefficient > 0) == upper ? iv.upper : iv.lower);
      }
    }
    return (upper ? extreme <= bound : extreme >= bound) ||
           (!dependentBounds.empty() && exact());
  }

  [[nodiscard]] bool affineFormFitsType(const AffineForm& form,
                                        const ScalarType type) const {
    const auto lower = type == ScalarType::Int ? AFFINE_MIN : 0;
    if (isAffineConstant(form)) {
      return form.constant >= lower && form.constant <= AFFINE_MAX;
    }
    return provesBound(form, Bound::LB, lower) &&
           provesBound(form, Bound::UB, AFFINE_MAX);
  }

  [[nodiscard]] std::optional<AffineForm>
  buildAffineForm(ExpressionId expression) const {
    llvm::SmallDenseMap<ExpressionId, std::optional<AffineForm>> cache;
    return buildAffineForm(expression, cache, 0);
  }

  [[nodiscard]] std::optional<AffineForm> buildAffineForm(
      ExpressionId id,
      llvm::SmallDenseMap<ExpressionId, std::optional<AffineForm>>& cache,
      size_t depth) const {
    const auto& value = program.expressions.at(id);
    if (!isInteger(value.type) ||
        (value.integerWidth != 0 && value.integerWidth != 64)) {
      return std::nullopt;
    }
    const auto operand = [&](ExpressionId child) -> std::optional<AffineForm> {
      auto [it, inserted] = cache.try_emplace(child, std::nullopt);
      if (!inserted) {
        return it->second;
      }
      if (depth + 1 == EXPRESSION_DEPTH_LIMIT || cache.size() >= 4096) {
        return std::nullopt;
      }
      auto form = buildAffineForm(child, cache, depth + 1);
      cache[child] = form;
      return form;
    };
    std::optional<AffineForm> result;
    switch (value.kind) {
    case ExpressionKind::Constant:
      return integerForm(value);
    case ExpressionKind::Variable: {
      if (loopVariantScalars.contains(value.variable)) {
        break;
      }
      if (const auto dimension =
              activeInductions.lookup(value.variable).dimension) {
        result = constantAffineForm(0);
        result->coefficients[*dimension] = DynamicAPInt(1);
        if (value.type == ScalarType::Int) {
          return result;
        }
        break;
      }
      if (const auto known = affineScalarValue(value.variable)) {
        result = operand(*known);
      }
      break;
    }
    case ExpressionKind::Cast:
      result = operand(value.lhs);
      break;
    case ExpressionKind::Negate:
      if (auto arg = operand(value.lhs)) {
        result = negateAffineForm(*arg);
      }
      break;
    case ExpressionKind::Add:
    case ExpressionKind::Subtract:
    case ExpressionKind::Multiply: {
      auto lhs = operand(value.lhs);
      auto rhs = operand(value.rhs);
      if (!lhs || !rhs) {
        break;
      }
      if (value.kind == ExpressionKind::Add) {
        result = addAffineForms(*lhs, *rhs);
      } else if (value.kind == ExpressionKind::Subtract) {
        result = addAffineForms(*lhs, negateAffineForm(*rhs));
      } else if (isAffineConstant(*lhs)) {
        result = scaleAffineForm(*rhs, lhs->constant);
      } else if (isAffineConstant(*rhs)) {
        result = scaleAffineForm(*lhs, rhs->constant);
      }
      break;
    }
    default:
      break;
    }
    if (!result || !affineFormFitsType(*result, value.type)) {
      return std::nullopt;
    }
    return result;
  }

  [[nodiscard]] std::optional<ExpressionId>
  expandAffineScalarValues(const ExpressionId expression) {
    const auto& value = program.expressions.at(expression);
    switch (value.kind) {
    case ExpressionKind::Constant:
      return expression;
    case ExpressionKind::Variable:
      if (activeInductions.lookup(value.variable).dimension) {
        return expression;
      }
      return affineScalarValue(value.variable);
    case ExpressionKind::Cast:
    case ExpressionKind::Negate:
    case ExpressionKind::Add:
    case ExpressionKind::Subtract:
    case ExpressionKind::Multiply: {
      // Recursion may reallocate the expression arena. Keep only the IDs.
      const auto left = value.lhs;
      const auto right = value.rhs;
      const bool unary = value.kind == ExpressionKind::Cast ||
                         value.kind == ExpressionKind::Negate;
      const auto lhs = expandAffineScalarValues(left);
      const auto rhs =
          unary ? std::optional{right} : expandAffineScalarValues(right);
      if (!lhs || !rhs) {
        return std::nullopt;
      }
      if (*lhs == left && *rhs == right) {
        return expression;
      }
      auto expanded = program.expressions[expression];
      expanded.lhs = *lhs;
      expanded.rhs = *rhs;
      return addExpression(std::move(expanded));
    }
    default:
      return std::nullopt;
    }
  }

  [[nodiscard]] bool sameAffineValue(const ExpressionId lhs,
                                     const ExpressionId rhs) const {
    const auto left = buildAffineForm(lhs);
    const auto right = buildAffineForm(rhs);
    return left && right && left->coefficients == right->coefficients &&
           left->constant == right->constant;
  }

  void
  collectLoopMutations(const ArrayRef<SyntaxStatementId> statements,
                       llvm::DenseSet<ScalarId>& mutations,
                       llvm::DenseSet<StringRef>& blockLocalScalars) const {
    const auto collectNested = [&](const ArrayRef<SyntaxStatementId> body,
                                   llvm::DenseSet<StringRef> locals) {
      collectLoopMutations(body, mutations, locals);
    };
    for (const auto statement : statements) {
      const auto& data = syntax.statements[statement].data;
      if (const auto* assignment = std::get_if<SyntaxAssignment>(&data)) {
        if (!assignment->target.index &&
            !blockLocalScalars.contains(assignment->target.identifier)) {
          const auto* symbol = lookup(assignment->target.identifier);
          if (symbol != nullptr && symbol->kind == SymbolKind::Scalar) {
            mutations.insert(symbol->id);
          }
        }
        continue;
      }
      if (const auto* declaration =
              std::get_if<SyntaxScalarDeclaration>(&data)) {
        if (!declaration->isConst) {
          blockLocalScalars.insert(declaration->identifier);
        }
        continue;
      }
      if (const auto* conditional = std::get_if<SyntaxIf>(&data)) {
        collectNested(conditional->thenStatements, blockLocalScalars);
        collectNested(conditional->elseStatements, blockLocalScalars);
        continue;
      }
      if (const auto* loop = std::get_if<SyntaxFor>(&data)) {
        auto locals = blockLocalScalars;
        locals.insert(loop->inductionVariable);
        collectNested(loop->body, std::move(locals));
        continue;
      }
      if (const auto* loop = std::get_if<SyntaxWhile>(&data)) {
        collectNested(loop->body, blockLocalScalars);
        continue;
      }
      if (const auto* switchStatement = std::get_if<SyntaxSwitch>(&data)) {
        for (const auto& switchCase : switchStatement->cases) {
          collectNested(switchCase.body, blockLocalScalars);
        }
        collectNested(switchStatement->defaultStatements, blockLocalScalars);
      }
    }
  }

  [[nodiscard]] bool proveDistinct(const QubitReference& lhs,
                                   const QubitReference& rhs,
                                   size_t& affineComparisons) const {
    if (lhs.kind != rhs.kind) {
      return true;
    }
    if (lhs.kind == QubitReferenceKind::GateArgument) {
      return lhs.symbol != rhs.symbol;
    }
    if (lhs.kind == QubitReferenceKind::Hardware) {
      return lhs.index != rhs.index;
    }
    if (lhs.symbol != rhs.symbol) {
      return true;
    }
    if (!lhs.provenIndex && !rhs.provenIndex) {
      return lhs.index != rhs.index;
    }
    const auto indexForm =
        [&](const QubitReference& reference) -> std::optional<AffineForm> {
      if (reference.provenIndex) {
        return buildAffineForm(*reference.provenIndex);
      }
      return constantAffineForm(static_cast<int64_t>(reference.index));
    };
    auto left = indexForm(lhs);
    auto right = indexForm(rhs);
    if (!left || !right) {
      return false;
    }
    const auto difference = addAffineForms(*left, negateAffineForm(*right));
    if (isAffineConstant(difference)) {
      return difference.constant != 0;
    }
    if (affineComparisons >= AFFINE_DISTINCTNESS_COMPARISON_LIMIT) {
      return false;
    }
    ++affineComparisons;
    auto candidate = indexDomain();
    candidate.addEquality(affineConstraint(difference));
    return candidate.isIntegerEmpty();
  }

  [[nodiscard]] LogicalResult validateExpressionDepth() const {
    std::vector<size_t> depths(syntax.expressions.size(), 1);
    for (const auto [id, expression] : llvm::enumerate(syntax.expressions)) {
      auto depth = size_t{1};
      if (expression.lhs) {
        depth = std::max(depth, depths[*expression.lhs] + 1);
      }
      if (expression.rhs) {
        depth = std::max(depth, depths[*expression.rhs] + 1);
      }
      for (const auto operand : expression.operands) {
        depth = std::max(depth, depths[operand] + 1);
      }
      if (depth > EXPRESSION_DEPTH_LIMIT) {
        return fail(expression.location,
                    Twine("expression depth exceeds the limit of ") +
                        Twine(static_cast<unsigned>(EXPRESSION_DEPTH_LIMIT)));
      }
      depths[id] = depth;
    }
    return success();
  }

  void markElementInitialized(size_t slot, size_t index) {
    if (!(*init.bits[slot])[index]) {
      init.writable(slot).set(index);
    }
  }

  [[nodiscard]] std::optional<bool> constantCondition(ConditionId id) const {
    const auto& condition = program.conditions[id];
    if (condition.kind == ConditionKind::Literal) {
      return condition.literal;
    }
    return std::nullopt;
  }

  [[nodiscard]] const Symbol* lookup(StringRef name) const {
    for (const auto& scope : llvm::reverse(scopes)) {
      if (const auto found = scope.symbols.find(name);
          found != scope.symbols.end()) {
        if (!activeSubroutine_.empty() && &scope == &scopes.front() &&
            found->second.kind != SymbolKind::Constant) {
          return nullptr;
        }
        return &found->second;
      }
    }
    return nullptr;
  }

  [[nodiscard]] bool isGateDeclared(const GateCatalogEntry& gate) const {
    return gate.availability == GateAvailability::Language ||
           (belongsToStdGates(gate.availability) && stdGatesIncluded_) ||
           (belongsToQELib1(gate.availability) && qelib1Included_) ||
           (program.openQASM2 && gate.name == "CX");
  }

  [[nodiscard]] LogicalResult declare(SMLoc location, StringRef name,
                                      Symbol symbol) {
    const auto* catalog = lookupGate(name);
    const bool catalogNameReserved =
        catalog != nullptr && isGateDeclared(*catalog);
    if (builtinConstant(name) ||
        (scopes.size() == 1 &&
         (customGates.contains(name) || subroutines_.contains(name) ||
          catalogNameReserved))) {
      return fail(location, "identifier '" + name + "' is already declared");
    }
    if (!scopes.back().symbols.insert({name, symbol}).second) {
      return fail(location, "identifier '" + name + "' is already declared");
    }
    return success();
  }

  [[nodiscard]] bool isGateAvailable(const GateCatalogEntry& gate) const {
    return gatePolicy == GatePolicy::MQTCompatibility || isGateDeclared(gate);
  }

  [[nodiscard]] LogicalResult analyzeVersion() {
    if (!syntax.version) {
      return success();
    }
    const auto version = *syntax.version;
    if (version.major == 2) {
      program.openQASM2 = true;
      return success();
    }
    if (version.major == 3) {
      return success();
    }
    return fail(syntax.versionLocation, "Unsupported OpenQASM version " +
                                            std::to_string(version.major) +
                                            "." +
                                            std::to_string(version.minor));
  }

  [[nodiscard]] FailureOr<StatementId> addStatement(SMLoc location,
                                                    StatementData data) {
    return addStatement(
        {.data = std::move(data), .location = getSourceLocation(location)});
  }

  [[nodiscard]] FailureOr<StatementId> addStatement(Statement statement) {
    if (program.statements.size() >= TYPED_STATEMENT_LIMIT) {
      return fail(std::move(statement.location),
                  Twine("typed OpenQASM program exceeds the "
                        "statement limit of ") +
                      Twine(static_cast<unsigned>(TYPED_STATEMENT_LIMIT)));
    }
    const auto id = static_cast<StatementId>(program.statements.size());
    program.statements.push_back(std::move(statement));
    return id;
  }

  [[nodiscard]] ExpressionId addExpression(ScalarExpression expression) {
    const auto id = static_cast<ExpressionId>(program.expressions.size());
    program.expressions.push_back(std::move(expression));
    return id;
  }

  [[nodiscard]] LogicalResult checkRegisterExpansion(uint64_t count,
                                                     SMLoc location) {
    if (count > TYPED_STATEMENT_LIMIT) {
      return fail(location, "register operand expansion exceeds the limit of " +
                                Twine(TYPED_STATEMENT_LIMIT));
    }
    return success();
  }

  [[nodiscard]] BitVectorExpressionId
  addBitVectorExpression(BitVectorExpression expression) {
    const auto id =
        static_cast<BitVectorExpressionId>(program.bitVectorExpressions.size());
    program.bitVectorExpressions.push_back(std::move(expression));
    return id;
  }

  [[nodiscard]] ConditionId addCondition(ConditionExpression condition) {
    const auto id = static_cast<ConditionId>(program.conditions.size());
    program.conditions.push_back(condition);
    return id;
  }

  [[nodiscard]] ExpressionId addConstant(const Constant& constant) {
    if (constant.type == ScalarType::Angle) {
      return addExpression({
          .kind = ExpressionKind::Constant,
          .type = ScalarType::Angle,
          .constant = angleToRadians(std::get<FixedAngle>(constant.value)),
      });
    }
    return std::visit(
        [&](const auto value) -> ExpressionId {
          using T = std::remove_cvref_t<decltype(value)>;
          if constexpr (std::is_same_v<T, FixedAngle>) {
            llvm_unreachable("fixed angles require angle type");
          } else {
            return addExpression({
                .kind = ExpressionKind::Constant,
                .type = constant.type,
                .constant = value,
                .integerWidth = constant.integerWidth,
            });
          }
        },
        constant.value);
  }

  [[nodiscard]] static bool canImplicitlyConvert(const ScalarType source,
                                                 const ScalarType target) {
    if (source == target) {
      return true;
    }
    switch (source) {
    case ScalarType::Bool:
      return target == ScalarType::Int || target == ScalarType::Uint ||
             target == ScalarType::Float;
    case ScalarType::Int:
    case ScalarType::Uint:
      return target == ScalarType::Int || target == ScalarType::Uint ||
             target == ScalarType::Float || target == ScalarType::Angle;
    case ScalarType::Float:
      return target == ScalarType::Int || target == ScalarType::Uint ||
             target == ScalarType::Angle;
    case ScalarType::Angle:
      return target == ScalarType::Float;
    }
    llvm_unreachable("unknown scalar type");
  }

  [[nodiscard]] FailureOr<ExpressionId>
  castExpression(const ExpressionId expression, const ScalarType target,
                 const SMLoc location, const unsigned width = 0) {
    const auto source = program.expressions[expression].type;
    if (source == target &&
        program.expressions[expression].integerWidth == width) {
      return expression;
    }
    if (!canImplicitlyConvert(source, target)) {
      return fail(location, "expression of type '" + scalarTypeName(source) +
                                "' cannot be implicitly converted to '" +
                                scalarTypeName(target) + "'");
    }
    return addExpression({
        .kind = ExpressionKind::Cast,
        .type = target,
        .lhs = expression,
        .integerWidth = width,
    });
  }

  [[nodiscard]] FailureOr<ExpressionId>
  promoteIntegerExpression(ExpressionId expression, SMLoc location) {
    const auto& value = program.expressions[expression];
    if (isInteger(value.type) && value.integerWidth > 0 &&
        value.integerWidth < 64) {
      if (value.kind == ExpressionKind::Constant) {
        auto constant = scalarConstant(value);
        promoteIntegerConstant(constant);
        constant.integerWidth = 0;
        return addConstant(constant);
      }
      return castExpression(expression, ScalarType::Int, location);
    }
    return expression;
  }

  [[nodiscard]] FailureOr<uint32_t>
  angleWidth(const std::optional<SyntaxExpressionId> size,
             const SMLoc location) {
    if (!size) {
      return DEFAULT_ANGLE_WIDTH;
    }
    // The width is part of the operand type, so it is always evaluated.
    const llvm::SaveAndRestore evaluated(typeCheckOnly_, false);
    MQT_OQ3_TRY_ASSIGN(
        constant,
        requireConstant(*size, location,
                        "angle width must be a constant integer expression"));
    if (!isInteger(constant.type)) {
      return fail(location, "angle width must be an integer expression");
    }
    const auto width = asSigned(constant);
    if (!width || *width < 1 || std::cmp_greater(*width, MAX_ANGLE_WIDTH)) {
      return fail(location, Twine("angle width must be between 1 and ") +
                                Twine(MAX_ANGLE_WIDTH));
    }
    return static_cast<uint32_t>(*width);
  }

  [[nodiscard]] FailureOr<Constant>
  convertToFixedAngle(const Constant& source, const uint32_t bitWidth,
                      const SMLoc location) const {
    if (source.type != ScalarType::Angle && source.type != ScalarType::Float) {
      return fail(location,
                  "angle conversion requires a float or angle operand");
    }
    return foldCast(source, ScalarType::Angle, bitWidth, location);
  }

  [[nodiscard]] FailureOr<uint64_t>
  angleIntegerLiteral(const SyntaxExpressionId id,
                      const uint32_t bitWidth) const {
    const auto& expression = syntax.expressions[id];
    if (expression.kind != Expr::Kind::Int ||
        !expression.wideInteger().empty() ||
        expression.integer > angleMask(bitWidth)) {
      return fail(expression.location,
                  "angle multiplication and division require a nonnegative "
                  "integer literal that fits the angle width");
    }
    return expression.integer;
  }

  [[nodiscard]] FailureOr<uint64_t>
  bitVectorCastWidth(std::optional<SyntaxExpressionId> size, SMLoc location,
                     const uint64_t maxWidth = 64) {
    if (!size) {
      return 64;
    }
    // The width is part of the operand type, so it is always evaluated.
    const llvm::SaveAndRestore evaluated(typeCheckOnly_, false);
    MQT_OQ3_TRY_ASSIGN(constant,
                       requireConstant(*size, location,
                                       "bit-register cast width must be a "
                                       "constant integer expression"));
    if (!isInteger(constant.type)) {
      return fail(location,
                  "bit-register cast width must be an integer expression");
    }
    const auto width = asSigned(constant);
    if (!width || *width < 1 || std::cmp_greater(*width, maxWidth)) {
      return fail(location,
                  "bit-register cast supports widths from 1 through " +
                      std::to_string(maxWidth));
    }
    return static_cast<uint64_t>(*width);
  }

  [[nodiscard]] bool expressionProducesBool(const SyntaxExpressionId id) const {
    const auto& expression = syntax.expressions[id];
    switch (expression.kind) {
    case Expr::Kind::Bool:
    case Expr::Kind::BoolCast:
    case Expr::Kind::Not:
    case Expr::Kind::And:
    case Expr::Kind::Or:
    case Expr::Kind::Equal:
    case Expr::Kind::NotEqual:
    case Expr::Kind::Less:
    case Expr::Kind::LessEqual:
    case Expr::Kind::Greater:
    case Expr::Kind::GreaterEqual:
      return true;
    case Expr::Kind::Identifier: {
      const auto* symbol = lookup(expression.identifier);
      return symbol != nullptr &&
             ((symbol->kind == SymbolKind::Scalar &&
               symbol->type == ScalarType::Bool) ||
              (symbol->kind == SymbolKind::Constant && symbol->constant &&
               symbol->constant->type == ScalarType::Bool) ||
              (symbol->kind == SymbolKind::Register &&
               program.registers[symbol->id].kind == RegisterKind::Bit));
    }
    case Expr::Kind::Index: {
      const auto* symbol = lookup(expression.identifier);
      return symbol == nullptr || symbol->kind != SymbolKind::Array ||
             symbol->type == ScalarType::Bool;
    }
    default:
      return false;
    }
  }

  [[nodiscard]] FailureOr<ConditionId>
  analyzeBoolValue(const SyntaxExpressionId syntaxId) {
    if (isBitVectorExpression(syntaxId)) {
      MQT_OQ3_TRY_ASSIGN(value, analyzeBitVectorExpression(syntaxId));
      const auto width = program.bitVectorExpressions[value].width;
      const auto zero = addBitVectorExpression({
          .kind = BitVectorExpressionKind::Constant,
          .width = width,
          .constant = llvm::APInt(static_cast<unsigned>(width), 0),
      });
      return addCondition({
          .kind = ConditionKind::BitVectorComparison,
          .bit = {},
          .bitVectorComparisonLhs = value,
          .bitVectorComparisonRhs = zero,
          .comparison = ComparisonKind::NotEqual,
      });
    }
    if (expressionProducesBool(syntaxId)) {
      return analyzeCondition(syntaxId);
    }
    MQT_OQ3_TRY_ASSIGN(value, analyzeExpression(syntaxId));
    const auto& expression = program.expressions[value];
    if (expression.kind == ExpressionKind::Constant) {
      return addCondition({
          .kind = ConditionKind::Literal,
          .literal =
              std::visit([](auto v) { return v != 0; }, expression.constant),
          .bit = {},
      });
    }
    const auto zero =
        addConstant(zeroConstant(expression.type, expression.integerWidth));
    return addCondition({
        .kind = ConditionKind::Comparison,
        .bit = {},
        .comparisonLhs = value,
        .comparisonRhs = zero,
        .comparison = ComparisonKind::NotEqual,
    });
  }

  [[nodiscard]] static std::optional<Constant>
  builtinConstant(StringRef identifier) {
    if (const auto value = getBuiltinConstant(identifier)) {
      return Constant{.type = ScalarType::Float, .value = *value};
    }
    return std::nullopt;
  }

  /// Return the value of a scalar literal.
  ///
  /// Literals wider than 64 bits are only valid in bit-register contexts, and
  /// literals above the signed 64-bit range are unsigned.
  [[nodiscard]] static std::optional<Constant>
  literalConstant(const SyntaxExpression& expression) {
    switch (expression.kind) {
    case Expr::Kind::Int:
      if (!expression.wideInteger().empty()) {
        return std::nullopt;
      }
      if (expression.integer <=
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return Constant{
            .type = ScalarType::Int,
            .value = static_cast<int64_t>(expression.integer),
        };
      }
      return Constant{.type = ScalarType::Uint, .value = expression.integer};
    case Expr::Kind::Float:
      return Constant{
          .type = ScalarType::Float,
          .value = expression.floatingPoint,
      };
    case Expr::Kind::Bool:
      return Constant{
          .type = ScalarType::Bool,
          .value = expression.integer != 0,
      };
    default:
      return std::nullopt;
    }
  }

  /// Return the value of `id` if it is a compile-time constant expression.
  [[nodiscard]] FailureOr<std::optional<Constant>>
  constantValue(SyntaxExpressionId id) {
    if (const auto literal = literalConstant(syntax.expressions[id])) {
      return literal;
    }
    MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(id));
    if (!isConstant) {
      return std::optional<Constant>{};
    }
    MQT_OQ3_TRY_ASSIGN(value, evaluateConstant(id));
    return std::optional<Constant>(value);
  }

  /// Return the value of `id`, or report `notConstant` at `location` if it is
  /// not a compile-time constant expression.
  [[nodiscard]] FailureOr<Constant> requireConstant(SyntaxExpressionId id,
                                                    SMLoc location,
                                                    const Twine& notConstant) {
    MQT_OQ3_TRY_ASSIGN(value, constantValue(id));
    if (!value) {
      return fail(location, notConstant);
    }
    return *value;
  }

  [[nodiscard]] FailureOr<Constant>
  evaluateConstant(const SyntaxExpressionId id) {
    const auto& expression = syntax.expressions[id];
    if (const auto literal = literalConstant(expression)) {
      return *literal;
    }
    switch (expression.kind) {
    case Expr::Kind::Int:
      return fail(expression.location,
                  "integer literal exceeds 64-bit constant evaluation");
    case Expr::Kind::SizeOf: {
      MQT_OQ3_TRY_ASSIGN(size, analyzeSizeOf(id));
      const auto& value = program.expressions[size];
      if (value.kind != ExpressionKind::Constant) {
        return fail(expression.location,
                    "sizeof requires a compile-time extent in this context");
      }
      return Constant{
          .type = ScalarType::Uint,
          .value = std::get<uint64_t>(value.constant),
      };
    }
    case Expr::Kind::Identifier: {
      if (const auto builtin = builtinConstant(expression.identifier)) {
        return *builtin;
      }
      const auto* symbol = lookup(expression.identifier);
      if (symbol == nullptr || symbol->kind != SymbolKind::Constant ||
          !symbol->constant) {
        return fail(expression.location,
                    "expression is not a compile-time constant");
      }
      return *symbol->constant;
    }
    case Expr::Kind::BoolCast: {
      if (expression.lhs) {
        return fail(expression.location, "bool casts do not have a width");
      }
      MQT_OQ3_TRY_ASSIGN(operand, evaluateConstant(*expression.rhs));
      return foldCast(operand, ScalarType::Bool, 0, expression.location);
    }
    case Expr::Kind::BitString:
    case Expr::Kind::BitCast:
      return fail(expression.location,
                  "bit-register value is not a scalar constant");
    case Expr::Kind::Not:
    case Expr::Kind::And:
    case Expr::Kind::Or:
    case Expr::Kind::Equal:
    case Expr::Kind::NotEqual:
    case Expr::Kind::Less:
    case Expr::Kind::LessEqual:
    case Expr::Kind::Greater:
    case Expr::Kind::GreaterEqual:
      return foldCondition(expression);
    case Expr::Kind::HardwareQubit:
    case Expr::Kind::Index:
    case Expr::Kind::Call:
    case Expr::Kind::Slice:
    case Expr::Kind::Range:
    case Expr::Kind::Concat:
      return fail(expression.location,
                  "expression is not a compile-time constant");
    case Expr::Kind::PopCount:
    case Expr::Kind::RotateLeft:
    case Expr::Kind::RotateRight:
      return fail(expression.location,
                  "bit-register expressions are not compile-time constants");
    case Expr::Kind::FloatCast: {
      MQT_OQ3_TRY_ASSIGN(
          width, bitVectorCastWidth(expression.lhs, expression.location));
      if (width != 64) {
        return fail(expression.location, "float casts support only width 64");
      }
      MQT_OQ3_TRY_ASSIGN(operand, evaluateConstant(*expression.rhs));
      return foldCast(operand, ScalarType::Float, 0, expression.location);
    }
    case Expr::Kind::AngleCast: {
      MQT_OQ3_TRY_ASSIGN(width,
                         angleWidth(expression.lhs, expression.location));
      MQT_OQ3_TRY_ASSIGN(operand, evaluateConstant(*expression.rhs));
      return convertToFixedAngle(operand, width, expression.location);
    }
    case Expr::Kind::IntCast:
    case Expr::Kind::UintCast: {
      MQT_OQ3_TRY_ASSIGN(
          width, bitVectorCastWidth(expression.lhs, expression.location));
      MQT_OQ3_TRY_ASSIGN(operand, evaluateConstant(*expression.rhs));
      if (operand.type == ScalarType::Angle) {
        return fail(expression.location,
                    "integer casts require integer, float or bool operands");
      }
      return foldCast(operand,
                      expression.kind == Expr::Kind::IntCast ? ScalarType::Int
                                                             : ScalarType::Uint,
                      expression.lhs ? static_cast<unsigned>(width) : 0,
                      expression.location);
    }
    case Expr::Kind::BitNot:
    case Expr::Kind::BitAnd:
    case Expr::Kind::BitOr:
    case Expr::Kind::BitXor:
    case Expr::Kind::ShiftLeft:
    case Expr::Kind::ShiftRight:
      return foldBitwiseOperator(expression);
    default:
      return foldArithmeticOperator(expression);
    }
  }

  [[nodiscard]] static ExpressionKind scalarOperatorKind(Expr::Kind kind) {
    switch (kind) {
    case Expr::Kind::Neg:
      return ExpressionKind::Negate;
    case Expr::Kind::BitNot:
      return ExpressionKind::BitNot;
    case Expr::Kind::Add:
      return ExpressionKind::Add;
    case Expr::Kind::Sub:
      return ExpressionKind::Subtract;
    case Expr::Kind::Mul:
      return ExpressionKind::Multiply;
    case Expr::Kind::Div:
      return ExpressionKind::Divide;
    case Expr::Kind::Mod:
    case Expr::Kind::BuiltinMod:
      return ExpressionKind::Modulo;
    case Expr::Kind::Pow:
    case Expr::Kind::BuiltinPow:
      return ExpressionKind::Power;
    case Expr::Kind::BitAnd:
      return ExpressionKind::BitAnd;
    case Expr::Kind::BitOr:
      return ExpressionKind::BitOr;
    case Expr::Kind::BitXor:
      return ExpressionKind::BitXor;
    case Expr::Kind::ShiftLeft:
      return ExpressionKind::ShiftLeft;
    case Expr::Kind::ShiftRight:
      return ExpressionKind::ShiftRight;
    case Expr::Kind::ArcCos:
      return ExpressionKind::ArcCos;
    case Expr::Kind::ArcSin:
      return ExpressionKind::ArcSin;
    case Expr::Kind::ArcTan:
      return ExpressionKind::ArcTan;
    case Expr::Kind::Ceiling:
      return ExpressionKind::Ceiling;
    case Expr::Kind::Cos:
      return ExpressionKind::Cos;
    case Expr::Kind::Exp:
      return ExpressionKind::Exp;
    case Expr::Kind::Floor:
      return ExpressionKind::Floor;
    case Expr::Kind::Log:
      return ExpressionKind::Log;
    case Expr::Kind::Sin:
      return ExpressionKind::Sin;
    case Expr::Kind::Sqrt:
      return ExpressionKind::Sqrt;
    case Expr::Kind::Tan:
      return ExpressionKind::Tan;
    default:
      llvm_unreachable("not a scalar operator");
    }
  }

  [[nodiscard]] FailureOr<Constant> foldUnary(ExpressionKind kind,
                                              const Constant& operand,
                                              SMLoc location) const {
    if (kind == ExpressionKind::Negate) {
      switch (operand.type) {
      case ScalarType::Angle: {
        const auto angle = std::get<FixedAngle>(operand.value);
        return Constant{
            .type = ScalarType::Angle,
            .value =
                FixedAngle{
                    .bits =
                        (uint64_t{0} - angle.bits) & angleMask(angle.bitWidth),
                    .bitWidth = angle.bitWidth,
                },
        };
      }
      case ScalarType::Float:
        return Constant{
            .type = ScalarType::Float,
            .value = -std::get<double>(operand.value),
        };
      case ScalarType::Uint:
        return Constant{
            .type = ScalarType::Uint,
            .value = 0ULL - std::get<uint64_t>(operand.value),
        };
      case ScalarType::Int: {
        const auto value = std::get<int64_t>(operand.value);
        if (value == std::numeric_limits<int64_t>::min()) {
          return valueFailure(location, "integer negation overflows i64",
                              ScalarType::Int);
        }
        return Constant{.type = ScalarType::Int, .value = -value};
      }
      case ScalarType::Bool:
        break;
      }
      llvm_unreachable("negation requires a numeric operand");
    }
    const auto value = asDouble(operand);
    double result = 0.0;
    switch (kind) {
    case ExpressionKind::ArcCos:
      result = std::acos(value);
      break;
    case ExpressionKind::ArcSin:
      result = std::asin(value);
      break;
    case ExpressionKind::ArcTan:
      result = std::atan(value);
      break;
    case ExpressionKind::Ceiling:
      result = std::ceil(value);
      break;
    case ExpressionKind::Cos:
      result = std::cos(value);
      break;
    case ExpressionKind::Exp:
      result = std::exp(value);
      break;
    case ExpressionKind::Floor:
      result = std::floor(value);
      break;
    case ExpressionKind::Log:
      result = std::log(value);
      break;
    case ExpressionKind::Sin:
      result = std::sin(value);
      break;
    case ExpressionKind::Sqrt:
      result = std::sqrt(value);
      break;
    case ExpressionKind::Tan:
      result = std::tan(value);
      break;
    default:
      llvm_unreachable("not a unary operator");
    }
    if (!std::isfinite(result)) {
      return valueFailure(location,
                          "constant math expression has a non-finite result",
                          ScalarType::Float);
    }
    return Constant{.type = ScalarType::Float, .value = result};
  }

  // The binary fold kernels take operands that already have the result type,
  // except for the exponent of an int power, which may be a uint, and the uint
  // factor or divisor of a fixed angle, which is the right operand.

  [[nodiscard]] FailureOr<Constant>
  foldAngleBinary(ExpressionKind kind, unsigned width, const Constant& lhs,
                  const Constant& rhs, SMLoc location) const {
    const auto angle = std::get<FixedAngle>(lhs.value);
    if (kind == ExpressionKind::Add || kind == ExpressionKind::Subtract) {
      const auto left = resizeAngle(angle, width).bits;
      const auto right =
          resizeAngle(std::get<FixedAngle>(rhs.value), width).bits;
      const auto bits =
          kind == ExpressionKind::Add ? left + right : left - right;
      return Constant{
          .type = ScalarType::Angle,
          .value =
              FixedAngle{.bits = bits & angleMask(width), .bitWidth = width},
      };
    }
    const auto factor = std::get<uint64_t>(rhs.value);
    if (kind == ExpressionKind::Multiply) {
      return Constant{
          .type = ScalarType::Angle,
          .value =
              FixedAngle{
                  .bits = (angle.bits * factor) & angleMask(width),
                  .bitWidth = width,
              },
      };
    }
    assert(kind == ExpressionKind::Divide && "unsupported angle operator");
    if (factor == 0) {
      return valueFailure(location, "division by zero", ScalarType::Angle,
                          width);
    }
    return Constant{
        .type = ScalarType::Angle,
        .value = FixedAngle{.bits = angle.bits / factor, .bitWidth = width},
    };
  }

  [[nodiscard]] FailureOr<Constant> foldFloatBinary(ExpressionKind kind,
                                                    double left, double right,
                                                    SMLoc location) const {
    double result = 0.0;
    switch (kind) {
    case ExpressionKind::Add:
      result = left + right;
      break;
    case ExpressionKind::Subtract:
      result = left - right;
      break;
    case ExpressionKind::Multiply:
      result = left * right;
      break;
    case ExpressionKind::Divide:
      if (right == 0.0) {
        return valueFailure(location, "division by zero", ScalarType::Float);
      }
      result = left / right;
      break;
    case ExpressionKind::Modulo:
      if (right == 0.0) {
        return valueFailure(location, "modulo by zero", ScalarType::Float);
      }
      result = std::fmod(left, right);
      break;
    case ExpressionKind::Power:
      result = std::pow(left, right);
      break;
    default:
      llvm_unreachable("not a float operator");
    }
    if (!std::isfinite(result)) {
      return valueFailure(location,
                          "constant arithmetic has a non-finite result",
                          ScalarType::Float);
    }
    return Constant{.type = ScalarType::Float, .value = result};
  }

  /// Fold C99 unsigned arithmetic; int operands wrap to uint.
  [[nodiscard]] FailureOr<Constant> foldUnsignedBinary(ExpressionKind kind,
                                                       const Constant& lhs,
                                                       const Constant& rhs,
                                                       SMLoc location) const {
    const auto left = unsignedBits(lhs);
    const auto right = unsignedBits(rhs);
    uint64_t result = 0;
    switch (kind) {
    case ExpressionKind::Add:
      result = left + right;
      break;
    case ExpressionKind::Subtract:
      result = left - right;
      break;
    case ExpressionKind::Multiply:
      result = left * right;
      break;
    case ExpressionKind::Divide:
      if (right == 0) {
        return valueFailure(location, "division by zero", ScalarType::Uint);
      }
      result = left / right;
      break;
    case ExpressionKind::Modulo:
      if (right == 0) {
        return valueFailure(location, "modulo by zero", ScalarType::Uint);
      }
      result = left % right;
      break;
    case ExpressionKind::Power:
      result = 1;
      for (auto base = left, exponent = right; exponent != 0;
           exponent >>= 1U, base *= base) {
        if ((exponent & 1U) != 0) {
          result *= base;
        }
      }
      break;
    default:
      llvm_unreachable("not a uint operator");
    }
    return Constant{.type = ScalarType::Uint, .value = result};
  }

  [[nodiscard]] FailureOr<Constant> foldSignedBinary(ExpressionKind kind,
                                                     int64_t left,
                                                     const Constant& rhs,
                                                     SMLoc location) const {
    int64_t result = 0;
    bool overflow = false;
    if (kind == ExpressionKind::Power) {
      if (rhs.type == ScalarType::Int && std::get<int64_t>(rhs.value) < 0) {
        return valueFailure(location,
                            "integer power requires a nonnegative exponent",
                            ScalarType::Int);
      }
      result = 1;
      auto base = left;
      auto exponent = unsignedBits(rhs);
      while (exponent != 0 && !overflow) {
        if ((exponent & 1U) != 0) {
          overflow = llvm::MulOverflow(result, base, result) != 0;
        }
        exponent >>= 1U;
        if (exponent != 0 && !overflow) {
          overflow = llvm::MulOverflow(base, base, base) != 0;
        }
      }
    } else {
      const auto right = std::get<int64_t>(rhs.value);
      switch (kind) {
      case ExpressionKind::Add:
        overflow = llvm::AddOverflow(left, right, result) != 0;
        break;
      case ExpressionKind::Subtract:
        overflow = llvm::SubOverflow(left, right, result) != 0;
        break;
      case ExpressionKind::Multiply:
        overflow = llvm::MulOverflow(left, right, result) != 0;
        break;
      case ExpressionKind::Divide:
      case ExpressionKind::Modulo:
        if (right == 0) {
          return valueFailure(location,
                              kind == ExpressionKind::Divide
                                  ? "division by zero"
                                  : "modulo by zero",
                              ScalarType::Int);
        }
        if (left == std::numeric_limits<int64_t>::min() && right == -1) {
          overflow = true;
        } else {
          result = kind == ExpressionKind::Divide ? left / right : left % right;
        }
        break;
      default:
        llvm_unreachable("not an int operator");
      }
    }
    if (overflow) {
      return valueFailure(location, "constant integer arithmetic overflows i64",
                          ScalarType::Int);
    }
    return Constant{.type = ScalarType::Int, .value = result};
  }

  [[nodiscard]] static bool foldCompare(ComparisonKind kind, ScalarType type,
                                        const Constant& lhs,
                                        const Constant& rhs) {
    const auto ordering = compareConstants(type, lhs, rhs);
    switch (kind) {
    case ComparisonKind::Equal:
      return ordering == 0;
    case ComparisonKind::NotEqual:
      return ordering != 0;
    case ComparisonKind::Less:
      return ordering < 0;
    case ComparisonKind::LessEqual:
      return ordering <= 0;
    case ComparisonKind::Greater:
      return ordering > 0;
    case ComparisonKind::GreaterEqual:
      return ordering >= 0;
    }
    llvm_unreachable("unknown comparison");
  }

  /// Convert a constant to `type`; `width` is the integer or angle width.
  ///
  /// Integer targets take int, uint, bool or float operands and fixed angles
  /// take float or angle operands.
  [[nodiscard]] FailureOr<Constant> foldCast(const Constant& operand,
                                             ScalarType type, unsigned width,
                                             SMLoc location) const {
    if (operand.type == type && type != ScalarType::Angle &&
        operand.integerWidth == width) {
      return operand;
    }
    switch (type) {
    case ScalarType::Bool:
      return Constant{.type = type, .value = asDouble(operand) != 0};
    case ScalarType::Float:
      return Constant{.type = type, .value = asDouble(operand)};
    case ScalarType::Angle: {
      if (operand.type == ScalarType::Angle) {
        return Constant{
            .type = type,
            .value = resizeAngle(std::get<FixedAngle>(operand.value), width),
        };
      }
      const auto bits = quantizeAngle(std::get<double>(operand.value), width);
      if (!bits) {
        return valueFailure(location,
                            "angle conversion requires a finite float value",
                            ScalarType::Angle, width);
      }
      return Constant{
          .type = type,
          .value = FixedAngle{.bits = *bits, .bitWidth = width},
      };
    }
    case ScalarType::Int:
    case ScalarType::Uint: {
      llvm::APSInt narrowed(width == 0 ? 64 : width, type == ScalarType::Uint);
      if (operand.type == ScalarType::Float) {
        // Truncate toward zero, as the runtime conversion does in range.
        bool exact = false;
        if (llvm::APFloat(std::get<double>(operand.value))
                .convertToInteger(narrowed, llvm::APFloat::rmTowardZero,
                                  &exact) == llvm::APFloat::opInvalidOp) {
          return valueFailure(location,
                              "integer conversion requires a finite float "
                              "value within the integer range",
                              type, width);
        }
      } else {
        narrowed = llvm::APInt(64, unsignedBits(operand))
                       .trunc(narrowed.getBitWidth());
      }
      if (type == ScalarType::Int) {
        return Constant{
            .type = type,
            .integerWidth = width,
            .value = narrowed.getSExtValue(),
        };
      }
      return Constant{
          .type = type,
          .integerWidth = width,
          .value = narrowed.getZExtValue(),
      };
    }
    }
    llvm_unreachable("unknown scalar type");
  }

  [[nodiscard]] FailureOr<bool>
  isConstantExpression(const SyntaxExpressionId id) {
    const auto& expression = syntax.expressions[id];
    switch (expression.kind) {
    case Expr::Kind::Identifier: {
      if (builtinConstant(expression.identifier)) {
        return true;
      }
      const auto* symbol = lookup(expression.identifier);
      if (symbol != nullptr && symbol->duration != nullptr) {
        return fail(
            expression.location,
            "duration '" + expression.identifier +
                "' can only be used in a duration initializer or delay");
      }
      return symbol != nullptr && symbol->kind == SymbolKind::Constant;
    }
    case Expr::Kind::Int:
    case Expr::Kind::Float:
    case Expr::Kind::Bool:
      return true;
    case Expr::Kind::SizeOf: {
      MQT_OQ3_TRY_ASSIGN(size, analyzeSizeOf(id));
      return program.expressions[size].kind == ExpressionKind::Constant;
    }
    case Expr::Kind::Call:
    case Expr::Kind::Index:
    case Expr::Kind::Slice:
    case Expr::Kind::Range:
    case Expr::Kind::Concat:
    case Expr::Kind::PopCount:
    case Expr::Kind::BitString:
    case Expr::Kind::BitCast:
    case Expr::Kind::RotateLeft:
    case Expr::Kind::RotateRight:
      return false;
    default:
      // Memoize recursive checks so a chain with a runtime leaf stays linear.
      auto& status = constantExpressionStatus[id];
      if (status != 0) {
        return status > 0;
      }
      for (const auto operand : {expression.lhs, expression.rhs}) {
        if (operand) {
          MQT_OQ3_TRY_ASSIGN(constant, isConstantExpression(*operand));
          if (!constant) {
            status = -1;
            return false;
          }
        }
      }
      status = 1;
      return true;
    }
  }

  [[nodiscard]] LogicalResult
  validateGateExpression(const SyntaxExpressionId id) const {
    const auto& expression = syntax.expressions[id];
    if (expression.kind == Expr::Kind::Call) {
      return fail(expression.location,
                  "subroutine calls are not supported in gate definitions");
    }
    if (expression.kind == Expr::Kind::Identifier &&
        !builtinConstant(expression.identifier)) {
      const auto* symbol = lookup(expression.identifier);
      if (symbol == nullptr || (symbol->kind != SymbolKind::GateParameter &&
                                symbol->kind != SymbolKind::GateLocalScalar &&
                                symbol->kind != SymbolKind::Constant)) {
        return fail(expression.location,
                    "gate definitions cannot capture outer scalar '" +
                        expression.identifier + "'");
      }
    }
    return success();
  }

  [[nodiscard]] bool
  isBitVectorExpression(const SyntaxExpressionId syntaxId) const {
    const auto& expression = syntax.expressions[syntaxId];
    if (expression.kind == Expr::Kind::Call) {
      const auto function = subroutines_.find(expression.identifier);
      return function != subroutines_.end() &&
             program.subroutines[function->second].result &&
             program.subroutines[function->second].result->type.bitVector &&
             !program.subroutines[function->second].result->type.scalarBit;
    }
    if (expression.kind == Expr::Kind::Identifier) {
      const auto* symbol = lookup(expression.identifier);
      return symbol != nullptr && symbol->kind == SymbolKind::Register &&
             program.registers[symbol->id].kind == RegisterKind::Bit &&
             !program.registers[symbol->id].isScalar;
    }
    switch (expression.kind) {
    case Expr::Kind::Slice:
    case Expr::Kind::BitString:
    case Expr::Kind::BitCast:
      return true;
    case Expr::Kind::BitNot:
    case Expr::Kind::ShiftLeft:
    case Expr::Kind::ShiftRight:
    case Expr::Kind::RotateLeft:
    case Expr::Kind::RotateRight:
      return expression.lhs && isBitVectorExpression(*expression.lhs);
    case Expr::Kind::BitAnd:
    case Expr::Kind::BitOr:
    case Expr::Kind::BitXor:
      return (expression.lhs && isBitVectorExpression(*expression.lhs)) ||
             (expression.rhs && isBitVectorExpression(*expression.rhs));
    default:
      return false;
    }
  }

  [[nodiscard]] FailureOr<BitVectorExpressionId> analyzeBitVectorExpression(
      const SyntaxExpressionId syntaxId,
      const std::optional<uint64_t> expectedWidth = std::nullopt) {
    const auto& expression = syntax.expressions[syntaxId];
    if (expression.kind == Expr::Kind::Call) {
      MQT_OQ3_TRY_ASSIGN(call, analyzeSubroutineCall(expression));
      const auto& result =
          program.subroutines[program.calls[call].callee].result;
      if (!result || !result->type.bitVector || result->type.scalarBit ||
          (expectedWidth && *expectedWidth != result->type.width)) {
        return fail(expression.location,
                    "subroutine result must be a matching-width bit value");
      }
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::Call,
          .width = result->type.width,
          .call = call,
      });
    }
    if (expression.kind == Expr::Kind::BitString) {
      const auto digits = withoutDigitSeparators(expression.identifier);
      if (digits.size() > IntegerType::kMaxWidth ||
          (expectedWidth && *expectedWidth != digits.size())) {
        return fail(expression.location,
                    "bit-string width must match the supported register width");
      }
      // Setting bits directly avoids a full-width shift for each digit.
      llvm::APInt value(static_cast<unsigned>(digits.size()), 0);
      for (const auto [index, digit] : llvm::enumerate(digits)) {
        if (digit == '1') {
          value.setBit(static_cast<unsigned>(digits.size() - index - 1));
        }
      }
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::Constant,
          .width = digits.size(),
          .constant = std::move(value),
      });
    }
    if (expression.kind == Expr::Kind::BitCast) {
      MQT_OQ3_TRY_ASSIGN(
          width, bitVectorCastWidth(expression.lhs, expression.location));
      if (expectedWidth && *expectedWidth != width) {
        return fail(expression.location,
                    "bit-vector operand widths must match");
      }
      if (isBitVectorExpression(*expression.rhs)) {
        return analyzeBitVectorExpression(*expression.rhs, width);
      }
      MQT_OQ3_TRY_ASSIGN(scalar, analyzeExpression(*expression.rhs));
      if (program.expressions[scalar].type == ScalarType::Bool) {
        scalar = addExpression({
            .kind = ExpressionKind::Cast,
            .type = ScalarType::Uint,
            .lhs = scalar,
            .integerWidth = static_cast<unsigned>(width),
        });
      }
      if (!isInteger(program.expressions[scalar].type) ||
          program.expressions[scalar].integerWidth != width) {
        return fail(expression.location,
                    "bit-register casts require a matching-width integer");
      }
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::ScalarCast,
          .width = width,
          .scalar = scalar,
      });
    }
    if (expression.kind == Expr::Kind::Identifier ||
        expression.kind == Expr::Kind::Slice) {
      const auto* symbol = lookup(expression.identifier);
      if (symbol == nullptr || symbol->kind != SymbolKind::Register ||
          program.registers[symbol->id].kind != RegisterKind::Bit) {
        return fail(expression.location,
                    "bit-vector expression requires a bit register");
      }
      const auto reg = static_cast<RegisterId>(symbol->id);
      if (program.registers[reg].isScalar) {
        return fail(
            expression.location,
            "bit-vector expression requires a bit register, not scalar bit");
      }
      if (failed(checkBitRegisterScope(reg, expression.location))) {
        return failure();
      }
      auto width = program.registers[reg].width;
      SmallVector<frontend::BitReference, 1> selection;
      if (expression.slice) {
        if (failed(resolveBits(
                {
                    .location = expression.location,
                    .identifier = expression.identifier,
                    .slice = expression.slice,
                    .additionalIndices = expression.operands,
                },
                selection, /*collapseWholeRegisterSlice=*/true))) {
          return failure();
        }
      }
      if (!selection.empty()) {
        width = selection.size();
        for (const auto& bit : selection) {
          if (failed(ensureBitInitialized(bit, expression.location))) {
            return failure();
          }
        }
      } else if (!ensureBitsInitialized(reg)) {
        return fail(expression.location,
                    "classical condition bit has not been initialized");
      }
      if (expectedWidth && *expectedWidth != width) {
        return fail(expression.location,
                    "bit-vector operand widths must match");
      }
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::Register,
          .width = width,
          .reg = reg,
          .selection = ArrayRef(selection).vec(),
      });
    }

    MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(syntaxId));
    if (expectedWidth && isConstant && expression.kind != Expr::Kind::BitNot &&
        expression.kind != Expr::Kind::BitAnd &&
        expression.kind != Expr::Kind::BitOr &&
        expression.kind != Expr::Kind::BitXor &&
        expression.kind != Expr::Kind::ShiftLeft &&
        expression.kind != Expr::Kind::ShiftRight) {
      llvm::APInt value(static_cast<unsigned>(*expectedWidth), 0);
      if (expression.kind == Expr::Kind::Int &&
          !expression.wideInteger().empty()) {
        const auto parsed = parseWideInteger(expression.wideInteger());
        if (!typeCheckOnly_ && parsed.getActiveBits() > *expectedWidth) {
          return fail(expression.location,
                      "bit-vector constant does not fit the operand width");
        }
        value = parsed.zextOrTrunc(static_cast<unsigned>(*expectedWidth));
      } else {
        MQT_OQ3_TRY_ASSIGN(constant, evaluateConstant(syntaxId));
        if (!isInteger(constant.type) ||
            (!typeCheckOnly_ &&
             !fitsUnsigned(constant.value, value.getBitWidth()))) {
          return fail(expression.location,
                      "bit-vector constant must be nonnegative and fit the "
                      "operand width");
        }
        value = unsignedBits(constant);
      }
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::Constant,
          .width = *expectedWidth,
          .constant = std::move(value),
      });
    }

    if (expression.kind == Expr::Kind::BitNot) {
      MQT_OQ3_TRY_ASSIGN(
          operand, analyzeBitVectorExpression(*expression.lhs, expectedWidth));
      return addBitVectorExpression({
          .kind = BitVectorExpressionKind::Not,
          .width = program.bitVectorExpressions[operand].width,
          .operand = operand,
      });
    }

    if (expression.kind == Expr::Kind::BitAnd ||
        expression.kind == Expr::Kind::BitOr ||
        expression.kind == Expr::Kind::BitXor) {
      auto width = expectedWidth;
      std::optional<BitVectorExpressionId> lhs;
      std::optional<BitVectorExpressionId> rhs;
      if (!width && isBitVectorExpression(*expression.lhs)) {
        MQT_OQ3_TRY_ASSIGN(value, analyzeBitVectorExpression(*expression.lhs));
        lhs = value;
        width = program.bitVectorExpressions[*lhs].width;
      } else if (!width && isBitVectorExpression(*expression.rhs)) {
        MQT_OQ3_TRY_ASSIGN(value, analyzeBitVectorExpression(*expression.rhs));
        rhs = value;
        width = program.bitVectorExpressions[*rhs].width;
      }
      if (!width) {
        return fail(expression.location,
                    "bit-vector operators require a bit-register operand");
      }
      if (!lhs) {
        MQT_OQ3_TRY_ASSIGN(value,
                           analyzeBitVectorExpression(*expression.lhs, width));
        lhs = value;
      }
      if (!rhs) {
        MQT_OQ3_TRY_ASSIGN(value,
                           analyzeBitVectorExpression(*expression.rhs, width));
        rhs = value;
      }
      auto kind = BitVectorExpressionKind::And;
      if (expression.kind == Expr::Kind::BitOr) {
        kind = BitVectorExpressionKind::Or;
      } else if (expression.kind == Expr::Kind::BitXor) {
        kind = BitVectorExpressionKind::Xor;
      }
      return addBitVectorExpression(
          {.kind = kind, .width = *width, .operand = *lhs, .rhs = *rhs});
    }

    const bool shift = expression.kind == Expr::Kind::ShiftLeft ||
                       expression.kind == Expr::Kind::ShiftRight;
    const bool rotation = expression.kind == Expr::Kind::RotateLeft ||
                          expression.kind == Expr::Kind::RotateRight;
    if (!shift && !rotation) {
      return fail(expression.location,
                  "bit-vector expression requires a bit register or bitwise "
                  "operation");
    }
    MQT_OQ3_TRY_ASSIGN(
        operand, analyzeBitVectorExpression(*expression.lhs, expectedWidth));
    std::optional<ExpressionId> distance;
    if (shift && isBitVectorExpression(*expression.rhs)) {
      MQT_OQ3_TRY_ASSIGN(bitVector,
                         analyzeBitVectorExpression(*expression.rhs));
      const auto width = program.bitVectorExpressions[bitVector].width;
      if (width > 64) {
        return fail(syntax.expressions[*expression.rhs].location,
                    "bit-register shift distance supports at most 64 bits");
      }
      distance = addExpression({
          .kind = ExpressionKind::BitVectorCast,
          .type = ScalarType::Uint,
          .bitVector = bitVector,
      });
    } else {
      MQT_OQ3_TRY_ASSIGN(value, analyzeExpression(*expression.rhs));
      distance = value;
    }
    const auto& distanceExpression = program.expressions[*distance];
    if (shift) {
      if (!isInteger(distanceExpression.type) ||
          (distanceExpression.kind != ExpressionKind::Constant &&
           distanceExpression.type != ScalarType::Uint)) {
        return fail(syntax.expressions[*expression.rhs].location,
                    "bit-register shift distance must have unsigned integer "
                    "type");
      }
      if (!typeCheckOnly_ && distanceExpression.type == ScalarType::Int &&
          std::get<int64_t>(distanceExpression.constant) < 0) {
        return fail(syntax.expressions[*expression.rhs].location,
                    "bit-register shift distance must be nonnegative");
      }
    } else if (distanceExpression.type != ScalarType::Int) {
      return fail(syntax.expressions[*expression.rhs].location,
                  "bit-register rotation distance must have signed int type");
    }
    auto kind = expression.kind == Expr::Kind::ShiftLeft
                    ? BitVectorExpressionKind::ShiftLeft
                : expression.kind == Expr::Kind::ShiftRight
                    ? BitVectorExpressionKind::ShiftRight
                : expression.kind == Expr::Kind::RotateLeft
                    ? BitVectorExpressionKind::RotateLeft
                    : BitVectorExpressionKind::RotateRight;
    return addBitVectorExpression({
        .kind = kind,
        .width = program.bitVectorExpressions[operand].width,
        .operand = operand,
        .distance = *distance,
    });
  }

  [[nodiscard]] FailureOr<ExpressionId>
  analyzeExpression(const SyntaxExpressionId syntaxId,
                    const bool allowWideBitVectorCast = false) {
    if (assignmentLhs_ && assignmentLhs_->first == syntaxId) {
      return assignmentLhs_->second;
    }
    const auto& expression = syntax.expressions[syntaxId];
    if (expression.kind == Expr::Kind::HardwareQubit) {
      return fail(expression.location, "expected a classical expression");
    }
    if (expression.kind == Expr::Kind::Range) {
      return fail(expression.location,
                  "array range is not a scalar expression");
    }
    if (!activeGate_.empty() && failed(validateGateExpression(syntaxId))) {
      return failure();
    }
    if (expression.kind == Expr::Kind::Call) {
      MQT_OQ3_TRY_ASSIGN(call, analyzeSubroutineCall(expression));
      const auto& result =
          program.subroutines[program.calls[call].callee].result;
      if (!result || (result->type.bitVector && result->type.width != 1)) {
        return fail(expression.location,
                    "subroutine call does not return a scalar value");
      }
      const auto type =
          result->type.bitVector ? ScalarType::Bool : result->type.scalar;
      return addExpression({
          .kind = ExpressionKind::Call,
          .type = type,
          .integerWidth = isInteger(type) ? result->type.width : 0,
          .call = call,
      });
    }
    MQT_OQ3_TRY_ASSIGN(constant, constantValue(syntaxId));
    if (constant) {
      return addConstant(*constant);
    }
    if (expression.kind == Expr::Kind::SizeOf) {
      return analyzeSizeOf(syntaxId);
    }
    if (expression.kind == Expr::Kind::Index) {
      const auto* symbol = lookup(expression.identifier);
      if (symbol != nullptr && symbol->kind == SymbolKind::Array) {
        return analyzeArrayLoad(symbol->id, expression);
      }
      if (!expression.operands.empty()) {
        return fail(expression.location,
                    "only arrays support multiple indices");
      }
    }
    if (expression.kind == Expr::Kind::PopCount) {
      MQT_OQ3_TRY_ASSIGN(bitVector,
                         analyzeBitVectorExpression(*expression.lhs));
      return addExpression({
          .kind = ExpressionKind::PopCount,
          .type = ScalarType::Uint,
          .bitVector = bitVector,
      });
    }
    if (expression.kind == Expr::Kind::IntCast ||
        expression.kind == Expr::Kind::UintCast ||
        expression.kind == Expr::Kind::FloatCast) {
      const bool toFloat = expression.kind == Expr::Kind::FloatCast;
      const bool bitVectorOperand =
          !toFloat && isBitVectorExpression(*expression.rhs);
      // Wide bit-register views must be narrowed by the enclosing integer cast.
      const auto maxWidth = allowWideBitVectorCast && bitVectorOperand
                                ? IntegerType::kMaxWidth
                                : 64;
      MQT_OQ3_TRY_ASSIGN(
          width,
          bitVectorCastWidth(expression.lhs, expression.location, maxWidth));
      if (toFloat && width != 64) {
        return fail(expression.location, "float casts support only width 64");
      }
      const auto target = toFloat ? ScalarType::Float
                          : expression.kind == Expr::Kind::IntCast
                              ? ScalarType::Int
                              : ScalarType::Uint;
      if (bitVectorOperand) {
        MQT_OQ3_TRY_ASSIGN(bitVector,
                           analyzeBitVectorExpression(*expression.rhs));
        if (program.bitVectorExpressions[bitVector].width != width) {
          return fail(
              expression.location,
              "bit-register cast width must match the bit-register width");
        }
        return addExpression({
            .kind = ExpressionKind::BitVectorCast,
            .type = target,
            .bitVector = bitVector,
            .integerWidth = static_cast<unsigned>(width),
        });
      }
      MQT_OQ3_TRY_ASSIGN(operand, analyzeExpression(*expression.rhs, !toFloat));
      if (!toFloat && isRuntimeAngle(operand)) {
        return fail(expression.location,
                    "cast runtime angles to float before integer conversion");
      }
      const auto integerWidth =
          !toFloat && expression.lhs ? static_cast<unsigned>(width) : 0;
      const auto& value = program.expressions[operand];
      if (value.type == target && value.integerWidth == integerWidth) {
        return operand;
      }
      // A short-circuit expression can become constant during analysis.
      if (value.kind == ExpressionKind::Constant &&
          value.type != ScalarType::Angle) {
        MQT_OQ3_TRY_ASSIGN(folded, foldCast(scalarConstant(value), target,
                                            integerWidth, expression.location));
        return addConstant(folded);
      }
      return addExpression({
          .kind = ExpressionKind::Cast,
          .type = target,
          .lhs = operand,
          .integerWidth = integerWidth,
      });
    }
    if (expressionProducesBool(syntaxId)) {
      MQT_OQ3_TRY_ASSIGN(condition, analyzeCondition(syntaxId));
      if (auto literal = constantCondition(condition)) {
        return addConstant({.type = ScalarType::Bool, .value = *literal});
      }
      return addExpression({
          .kind = ExpressionKind::Condition,
          .type = ScalarType::Bool,
          .condition = condition,
      });
    }
    if (expression.kind == Expr::Kind::Identifier) {
      const auto* symbol = lookup(expression.identifier);
      if (symbol == nullptr) {
        return fail(expression.location, "unknown scalar identifier '" +
                                             expression.identifier + "'");
      }
      if (symbol->kind == SymbolKind::GateParameter) {
        return addExpression({
            .kind = ExpressionKind::GateParameter,
            .type = symbol->type,
            .parameter = symbol->id,
        });
      }
      if (symbol->kind != SymbolKind::Scalar &&
          symbol->kind != SymbolKind::GateLocalScalar) {
        return fail(expression.location, "identifier '" +
                                             expression.identifier +
                                             "' is not a scalar value");
      }
      if (!typeCheckOnly_ && !init.scalars[scalarStateSlots_[symbol->id]]) {
        return fail(expression.location,
                    "scalar '" + expression.identifier + "' is uninitialized");
      }
      return addExpression({
          .kind = ExpressionKind::Variable,
          .type = symbol->type,
          .variable = symbol->id,
          .integerWidth = symbol->integerWidth,
      });
    }

    switch (expression.kind) {
    case Expr::Kind::FloatCast:
    case Expr::Kind::IntCast:
    case Expr::Kind::UintCast:
    case Expr::Kind::BoolCast:
      llvm_unreachable("handled cast");
    case Expr::Kind::BitString:
    case Expr::Kind::BitCast:
      return fail(expression.location, "expected a scalar, not a bit register");
    case Expr::Kind::AngleCast:
      return fail(expression.location,
                  "runtime angle conversions are not supported");
    case Expr::Kind::RotateLeft:
    case Expr::Kind::RotateRight:
      return fail(expression.location,
                  "bit-register rotations require a whole-register assignment");
    case Expr::Kind::PopCount:
      llvm_unreachable("handled bit-register population count");
    case Expr::Kind::Not:
    case Expr::Kind::Equal:
    case Expr::Kind::NotEqual:
    case Expr::Kind::Less:
    case Expr::Kind::LessEqual:
    case Expr::Kind::Greater:
    case Expr::Kind::GreaterEqual:
    case Expr::Kind::And:
    case Expr::Kind::Or:
    case Expr::Kind::Index:
    case Expr::Kind::Concat:
      return fail(expression.location,
                  "expected a scalar arithmetic expression");
    case Expr::Kind::Slice:
      return fail(expression.location,
                  "slice is not a scalar arithmetic expression");
    case Expr::Kind::Int:
    case Expr::Kind::Float:
    case Expr::Kind::Bool:
    case Expr::Kind::Identifier:
    case Expr::Kind::Range:
    case Expr::Kind::SizeOf:
      llvm_unreachable("handled expression kind");
    default:
      break;
    }
    const auto kind = scalarOperatorKind(expression.kind);
    MQT_OQ3_TRY_ASSIGN(lhs, analyzeExpression(*expression.lhs));
    std::optional<ExpressionId> rhs;
    if (expression.rhs) {
      MQT_OQ3_TRY_ASSIGN(evaluatedRhs, analyzeExpression(*expression.rhs));
      rhs = evaluatedRhs;
    }
    auto lhsType = program.expressions[lhs].type;
    auto rhsType =
        rhs ? std::optional<ScalarType>(program.expressions[*rhs].type)
            : std::nullopt;
    const bool shift =
        kind == ExpressionKind::ShiftLeft || kind == ExpressionKind::ShiftRight;
    const bool bitwise = shift || kind == ExpressionKind::BitNot ||
                         kind == ExpressionKind::BitAnd ||
                         kind == ExpressionKind::BitOr ||
                         kind == ExpressionKind::BitXor;
    if (!bitwise && (lhsType == ScalarType::Bool ||
                     (rhsType && *rhsType == ScalarType::Bool))) {
      return fail(expression.location, numericOperandError(kind));
    }
    if (bitwise) {
      MQT_OQ3_TRY_ASSIGN(sizedWidth,
                         bitwiseWidth(kind, program.expressions[lhs],
                                      program.expressions[rhs.value_or(lhs)],
                                      expression.location));
      if (lhsType == ScalarType::Bool) {
        return addExpression({
            .kind = kind,
            .type = lhsType,
            .lhs = lhs,
            .rhs = rhs.value_or(0),
        });
      }
      const auto width = sizedWidth != 0 ? sizedWidth : 64;
      MQT_OQ3_TRY_ASSIGN(value, castExpression(lhs, ScalarType::Uint,
                                               expression.location, width));
      if (rhs && !shift) {
        MQT_OQ3_TRY_ASSIGN(other, castExpression(*rhs, ScalarType::Uint,
                                                 expression.location, width));
        rhs = other;
      }
      return addExpression({
          .kind = kind,
          .type = ScalarType::Uint,
          .lhs = value,
          .rhs = rhs.value_or(0),
          .integerWidth = width,
      });
    }
    MQT_OQ3_TRY_ASSIGN(promotedLhs,
                       promoteIntegerExpression(lhs, expression.location));
    lhs = promotedLhs;
    lhsType = program.expressions[lhs].type;
    if (rhs) {
      MQT_OQ3_TRY_ASSIGN(promotedRhs,
                         promoteIntegerExpression(*rhs, expression.location));
      *rhs = promotedRhs;
      rhsType = program.expressions[*rhs].type;
    }
    if (isMathFunction(kind)) {
      const bool trig = isTrigonometric(kind);
      if (lhsType == ScalarType::Angle && !trig) {
        return fail(expression.location, angleMathOperandError(kind));
      }
      MQT_OQ3_TRY_ASSIGN(
          convertedLhs,
          castExpression(lhs, trig ? ScalarType::Angle : ScalarType::Float,
                         expression.location));
      lhs = convertedLhs;
      return addExpression(
          {.kind = kind, .type = ScalarType::Float, .lhs = lhs});
    }
    if (isRuntimeAngle(lhs) || (rhs && isRuntimeAngle(*rhs))) {
      return fail(expression.location,
                  "runtime fixed-width angle arithmetic is not supported; "
                  "cast runtime angles to float first");
    }
    if (!rhs) {
      return addExpression({.kind = kind, .type = lhsType, .lhs = lhs});
    }

    if (expression.kind == Expr::Kind::Mod &&
        (lhsType == ScalarType::Float || lhsType == ScalarType::Angle ||
         *rhsType == ScalarType::Float || *rhsType == ScalarType::Angle)) {
      return fail(expression.location,
                  "the '%' operator requires integer operands; use mod() for "
                  "floating-point remainder");
    }

    if (lhsType == ScalarType::Angle || *rhsType == ScalarType::Angle) {
      ScalarType type = ScalarType::Angle;
      if (kind == ExpressionKind::Add || kind == ExpressionKind::Subtract) {
        MQT_OQ3_TRY_ASSIGN(convertedLhs, castExpression(lhs, ScalarType::Angle,
                                                        expression.location));
        MQT_OQ3_TRY_ASSIGN(convertedRhs, castExpression(*rhs, ScalarType::Angle,
                                                        expression.location));
        lhs = convertedLhs;
        *rhs = convertedRhs;
      } else if (kind == ExpressionKind::Multiply &&
                 (lhsType == ScalarType::Angle) !=
                     (*rhsType == ScalarType::Angle)) {
        if (lhsType != ScalarType::Angle) {
          MQT_OQ3_TRY_ASSIGN(
              convertedLhs,
              castExpression(lhs, ScalarType::Float, expression.location));
          lhs = convertedLhs;
        } else {
          MQT_OQ3_TRY_ASSIGN(
              convertedRhs,
              castExpression(*rhs, ScalarType::Float, expression.location));
          *rhs = convertedRhs;
        }
      } else if (kind == ExpressionKind::Divide &&
                 lhsType == ScalarType::Angle) {
        if (*rhsType == ScalarType::Angle) {
          type = ScalarType::Float;
        } else {
          MQT_OQ3_TRY_ASSIGN(
              convertedRhs,
              castExpression(*rhs, ScalarType::Float, expression.location));
          *rhs = convertedRhs;
        }
      } else {
        return fail(expression.location,
                    "unsupported arithmetic operation on angle operands");
      }
      return addExpression(
          {.kind = kind, .type = type, .lhs = lhs, .rhs = *rhs});
    }

    const auto& exponent = program.expressions[*rhs];
    const auto type =
        arithmeticType(expression.kind, lhsType, *rhsType,
                       exponent.kind == ExpressionKind::Constant &&
                           exponent.type == ScalarType::Int &&
                           std::get<int64_t>(exponent.constant) >= 0);
    // An integer power converts only its exponent, and only to uint.
    if (expression.kind == Expr::Kind::BuiltinPow &&
        type != ScalarType::Float) {
      if (type == ScalarType::Uint || *rhsType == ScalarType::Int) {
        MQT_OQ3_TRY_ASSIGN(convertedRhs, castExpression(*rhs, ScalarType::Uint,
                                                        expression.location));
        *rhs = convertedRhs;
      }
    } else {
      MQT_OQ3_TRY_ASSIGN(convertedLhs,
                         castExpression(lhs, type, expression.location));
      MQT_OQ3_TRY_ASSIGN(convertedRhs,
                         castExpression(*rhs, type, expression.location));
      lhs = convertedLhs;
      *rhs = convertedRhs;
    }
    return addExpression({.kind = kind, .type = type, .lhs = lhs, .rhs = *rhs});
  }

  [[nodiscard]] static bool isMathFunction(ExpressionKind kind) {
    switch (kind) {
    case ExpressionKind::ArcCos:
    case ExpressionKind::ArcSin:
    case ExpressionKind::ArcTan:
    case ExpressionKind::Ceiling:
    case ExpressionKind::Cos:
    case ExpressionKind::Exp:
    case ExpressionKind::Floor:
    case ExpressionKind::Log:
    case ExpressionKind::Sin:
    case ExpressionKind::Sqrt:
    case ExpressionKind::Tan:
      return true;
    default:
      return false;
    }
  }

  [[nodiscard]] static bool isTrigonometric(ExpressionKind kind) {
    return kind == ExpressionKind::Cos || kind == ExpressionKind::Sin ||
           kind == ExpressionKind::Tan;
  }

  /// Only trigonometric functions take an angle operand.
  [[nodiscard]] static StringRef angleMathOperandError(ExpressionKind kind) {
    return kind == ExpressionKind::ArcCos || kind == ExpressionKind::ArcSin ||
                   kind == ExpressionKind::ArcTan
               ? "inverse trigonometric functions require a float operand"
               : "this math function does not accept an angle operand";
  }

  /// Return the diagnostic for a bool operand of a numeric operator.
  [[nodiscard]] static StringRef numericOperandError(ExpressionKind kind) {
    if (kind == ExpressionKind::Negate) {
      return "numeric negation requires a numeric operand";
    }
    return isMathFunction(kind)
               ? "math functions require numeric operands"
               : "arithmetic operators require numeric operands";
  }

  /// Check bitwise operands and return the explicit width, if any.
  ///
  /// A shift distance never sets the result width. Qiskit also emits untyped
  /// integer constants, which can take the other operand's width if they fit.
  template <typename Operand>
  [[nodiscard]] FailureOr<unsigned>
  bitwiseWidth(ExpressionKind kind, const Operand& lhs, const Operand& rhs,
               SMLoc location) const {
    const bool shift =
        kind == ExpressionKind::ShiftLeft || kind == ExpressionKind::ShiftRight;
    // As values, bool and scalar bit are interchangeable.
    if (!shift && lhs.type == ScalarType::Bool &&
        rhs.type == ScalarType::Bool) {
      return 1U;
    }
    const auto sizedWidth = [](const Operand& value) {
      return value.type == ScalarType::Uint ? value.integerWidth : 0U;
    };
    const auto width =
        sizedWidth(lhs) != 0 || shift ? sizedWidth(lhs) : sizedWidth(rhs);
    const auto constant = [](const Operand& value) {
      if constexpr (std::is_same_v<Operand, Constant>) {
        return &value.value;
      } else {
        return value.kind == ExpressionKind::Constant ? &value.constant
                                                      : nullptr;
      }
    };
    const auto fits = [&](const Operand& value) {
      if (sizedWidth(value) != 0) {
        return value.integerWidth == width;
      }
      if (const auto operand = constant(value)) {
        return typeCheckOnly_ ||
               fitsUnsigned(*operand, width != 0 ? width : 64);
      }
      return value.type == ScalarType::Uint && (width == 0 || width == 64);
    };
    if (!isInteger(lhs.type) || !isInteger(rhs.type) || !fits(lhs) ||
        (!shift && kind != ExpressionKind::BitNot && !fits(rhs))) {
      return fail(location, "bitwise operands require matching explicitly "
                            "sized uint or single bits");
    }
    if (shift && rhs.type == ScalarType::Int) {
      const auto distance = constant(rhs);
      if (!distance) {
        return fail(location, "runtime shift distance must be unsigned");
      }
      if (!typeCheckOnly_ && std::get<int64_t>(*distance) < 0) {
        return fail(location, "shift distance must be a nonnegative integer");
      }
    }
    return width;
  }

  /// Return the result type of binary arithmetic on promoted numeric operands
  /// that are not angles.
  ///
  /// The built-in pow keeps an integer base when the exponent is a uint or a
  /// nonnegative int constant.
  [[nodiscard]] static ScalarType
  arithmeticType(Expr::Kind kind, ScalarType lhs, ScalarType rhs,
                 bool nonnegativeConstantExponent) {
    if (kind == Expr::Kind::BuiltinPow) {
      return isInteger(lhs) &&
                     (rhs == ScalarType::Uint || nonnegativeConstantExponent)
                 ? lhs
                 : ScalarType::Float;
    }
    if (lhs == ScalarType::Float || rhs == ScalarType::Float) {
      return ScalarType::Float;
    }
    if (lhs == ScalarType::Uint || rhs == ScalarType::Uint) {
      return ScalarType::Uint;
    }
    return ScalarType::Int;
  }

  /// Fold a constant logical operator or comparison with the condition
  /// builder's rules.
  ///
  /// An operand that `&&` or `||` skips is only type-checked.
  [[nodiscard]] FailureOr<Constant>
  foldCondition(const SyntaxExpression& expression) {
    MQT_OQ3_TRY_ASSIGN(lhs, evaluateConstant(*expression.lhs));
    const bool logical = expression.kind == Expr::Kind::Not ||
                         expression.kind == Expr::Kind::And ||
                         expression.kind == Expr::Kind::Or;
    if (logical && lhs.type != ScalarType::Bool) {
      return fail(expression.location, logicalOperandError(expression.kind));
    }
    if (expression.kind == Expr::Kind::Not) {
      return Constant{
          .type = ScalarType::Bool,
          .value = !std::get<bool>(lhs.value),
      };
    }
    if (logical) {
      const auto left = std::get<bool>(lhs.value);
      const auto shortCircuits =
          expression.kind == Expr::Kind::And ? !left : left;
      const llvm::SaveAndRestore skipped(typeCheckOnly_,
                                         typeCheckOnly_ || shortCircuits);
      MQT_OQ3_TRY_ASSIGN(rhs, evaluateConstant(*expression.rhs));
      if (rhs.type != ScalarType::Bool) {
        return fail(expression.location, logicalOperandError(expression.kind));
      }
      return Constant{
          .type = ScalarType::Bool,
          .value = shortCircuits ? left : std::get<bool>(rhs.value),
      };
    }
    MQT_OQ3_TRY_ASSIGN(rhs, evaluateConstant(*expression.rhs));
    const auto kind = comparisonKind(expression.kind);
    MQT_OQ3_TRY_ASSIGN(type,
                       comparisonType(kind, lhs, rhs, expression.location));
    if (type == ScalarType::Angle) {
      if ((lhs.type != ScalarType::Angle && lhs.type != ScalarType::Float) ||
          (rhs.type != ScalarType::Angle && rhs.type != ScalarType::Float)) {
        return fail(expression.location,
                    "angles can only be compared with angles or finite float "
                    "constants");
      }
      // A float compares with an angle after quantization to its width.
      uint32_t commonWidth = 0;
      if (lhs.type == ScalarType::Angle) {
        commonWidth = std::get<FixedAngle>(lhs.value).bitWidth;
      }
      if (rhs.type == ScalarType::Angle) {
        commonWidth =
            std::max(commonWidth, std::get<FixedAngle>(rhs.value).bitWidth);
      }
      MQT_OQ3_TRY_ASSIGN(leftAngle, foldCast(lhs, ScalarType::Angle,
                                             commonWidth, expression.location));
      MQT_OQ3_TRY_ASSIGN(
          rightAngle,
          foldCast(rhs, ScalarType::Angle, commonWidth, expression.location));
      lhs = leftAngle;
      rhs = rightAngle;
    }
    return Constant{
        .type = ScalarType::Bool,
        .value = foldCompare(kind, type, lhs, rhs),
    };
  }

  /// Return the diagnostic for a non-bool operand of `!`, `&&` or `||`.
  [[nodiscard]] static StringRef logicalOperandError(Expr::Kind kind) {
    return kind == Expr::Kind::Not ? "logical negation requires a bool operand"
                                   : "logical operators require bool operands";
  }

  /// Return the type both operands of a comparison convert to.
  ///
  /// Angles take precedence over floats, and a 64-bit uint makes the
  /// comparison unsigned. Bool values only compare for equality with bools.
  [[nodiscard]] FailureOr<ScalarType> comparisonType(ComparisonKind kind,
                                                     const auto& lhs,
                                                     const auto& rhs,
                                                     SMLoc location) {
    if (lhs.type == ScalarType::Bool || rhs.type == ScalarType::Bool) {
      if (lhs.type != rhs.type ||
          (kind != ComparisonKind::Equal && kind != ComparisonKind::NotEqual)) {
        return fail(
            location,
            "bool values only support equality comparisons with bool values");
      }
      return ScalarType::Bool;
    }
    if (lhs.type == ScalarType::Angle || rhs.type == ScalarType::Angle) {
      return ScalarType::Angle;
    }
    if (lhs.type == ScalarType::Float || rhs.type == ScalarType::Float) {
      return ScalarType::Float;
    }
    const auto wideUnsigned = [](const auto& value) {
      return value.type == ScalarType::Uint &&
             (value.integerWidth == 0 || value.integerWidth == 64);
    };
    if (wideUnsigned(lhs) || wideUnsigned(rhs)) {
      return ScalarType::Uint;
    }
    return ScalarType::Int;
  }

  /// Fold a constant bitwise operator with the builder's width rule.
  [[nodiscard]] FailureOr<Constant>
  foldBitwiseOperator(const SyntaxExpression& expression) {
    const auto kind = scalarOperatorKind(expression.kind);
    MQT_OQ3_TRY_ASSIGN(lhs, evaluateConstant(*expression.lhs));
    auto rhs = lhs;
    if (expression.rhs) {
      MQT_OQ3_TRY_ASSIGN(value, evaluateConstant(*expression.rhs));
      rhs = value;
    }
    MQT_OQ3_TRY_ASSIGN(sizedWidth,
                       bitwiseWidth(kind, lhs, rhs, expression.location));
    const auto width = sizedWidth != 0 ? sizedWidth : 64;
    const auto left = unsignedBits(lhs);
    const auto right = unsignedBits(rhs);
    uint64_t result = 0;
    switch (kind) {
    case ExpressionKind::BitNot:
      result = ~left;
      break;
    case ExpressionKind::BitAnd:
      result = left & right;
      break;
    case ExpressionKind::BitOr:
      result = left | right;
      break;
    case ExpressionKind::BitXor:
      result = left ^ right;
      break;
    case ExpressionKind::ShiftLeft:
      result = right < width ? left << right : 0;
      break;
    case ExpressionKind::ShiftRight:
      result = right < width ? left >> right : 0;
      break;
    default:
      llvm_unreachable("not a bitwise operator");
    }
    result &= llvm::maxUIntN(width);
    if (lhs.type == ScalarType::Bool) {
      return Constant{
          .type = ScalarType::Bool,
          .value = static_cast<bool>(result),
      };
    }
    return Constant{
        .type = ScalarType::Uint,
        .integerWidth = sizedWidth,
        .value = result,
    };
  }

  [[nodiscard]] FailureOr<Constant>
  foldArithmeticOperator(const SyntaxExpression& expression) {
    const auto kind = scalarOperatorKind(expression.kind);
    MQT_OQ3_TRY_ASSIGN(lhs, evaluateConstant(*expression.lhs));
    if (!expression.rhs) {
      if (lhs.type == ScalarType::Bool) {
        return fail(expression.location, numericOperandError(kind));
      }
      promoteIntegerConstant(lhs);
      if (kind == ExpressionKind::Negate) {
        return foldNegation(expression, lhs);
      }
      if (lhs.type == ScalarType::Angle && !isTrigonometric(kind)) {
        return fail(expression.location, angleMathOperandError(kind));
      }
      return foldUnary(kind, lhs, expression.location);
    }
    MQT_OQ3_TRY_ASSIGN(rhs, evaluateConstant(*expression.rhs));
    if (lhs.type == ScalarType::Bool || rhs.type == ScalarType::Bool) {
      return fail(expression.location, numericOperandError(kind));
    }
    promoteIntegerConstant(lhs);
    promoteIntegerConstant(rhs);
    if (lhs.type == ScalarType::Angle || rhs.type == ScalarType::Angle) {
      return foldFixedAngleBinary(expression, kind, lhs, rhs);
    }
    if (expression.kind == Expr::Kind::Mod &&
        (lhs.type == ScalarType::Float || rhs.type == ScalarType::Float)) {
      return fail(expression.location,
                  "the '%' operator requires integer operands; use mod() for "
                  "floating-point remainder");
    }
    switch (arithmeticType(expression.kind, lhs.type, rhs.type,
                           rhs.type == ScalarType::Int &&
                               std::get<int64_t>(rhs.value) >= 0)) {
    case ScalarType::Float:
      return foldFloatBinary(kind, asDouble(lhs), asDouble(rhs),
                             expression.location);
    case ScalarType::Uint:
      return foldUnsignedBinary(kind, lhs, rhs, expression.location);
    default:
      return foldSignedBinary(kind, std::get<int64_t>(lhs.value), rhs,
                              expression.location);
    }
  }

  [[nodiscard]] FailureOr<Constant>
  foldNegation(const SyntaxExpression& expression, const Constant& operand) {
    // Only the literal 2^63 negates to the signed minimum.
    if (operand.type == ScalarType::Uint &&
        syntax.expressions[*expression.lhs].kind == Expr::Kind::Int) {
      if (std::get<uint64_t>(operand.value) > (1ULL << 63U)) {
        return valueFailure(expression.location,
                            "integer negation overflows i64", ScalarType::Int);
      }
      return Constant{
          .type = ScalarType::Int,
          .value = std::numeric_limits<int64_t>::min(),
      };
    }
    return foldUnary(ExpressionKind::Negate, operand, expression.location);
  }

  /// Fold exact fixed-angle arithmetic: angles add to angles, and only an
  /// integer literal scales an angle.
  [[nodiscard]] FailureOr<Constant>
  foldFixedAngleBinary(const SyntaxExpression& expression, ExpressionKind kind,
                       const Constant& lhs, const Constant& rhs) {
    if (kind == ExpressionKind::Add || kind == ExpressionKind::Subtract) {
      if (lhs.type != ScalarType::Angle || rhs.type != ScalarType::Angle) {
        return fail(expression.location,
                    "angle addition and subtraction require angle operands");
      }
      const auto bitWidth = std::max(std::get<FixedAngle>(lhs.value).bitWidth,
                                     std::get<FixedAngle>(rhs.value).bitWidth);
      return foldAngleBinary(kind, bitWidth, lhs, rhs, expression.location);
    }
    const bool scale =
        (kind == ExpressionKind::Multiply &&
         (lhs.type == ScalarType::Angle) != (rhs.type == ScalarType::Angle)) ||
        (kind == ExpressionKind::Divide && lhs.type == ScalarType::Angle &&
         rhs.type != ScalarType::Angle);
    if (!scale) {
      return fail(expression.location,
                  "unsupported compile-time arithmetic on angle operands");
    }
    const auto& angle = lhs.type == ScalarType::Angle ? lhs : rhs;
    const auto bitWidth = std::get<FixedAngle>(angle.value).bitWidth;
    MQT_OQ3_TRY_ASSIGN(factor, angleIntegerLiteral(lhs.type == ScalarType::Angle
                                                       ? *expression.rhs
                                                       : *expression.lhs,
                                                   bitWidth));
    return foldAngleBinary(kind, bitWidth, angle,
                           Constant{.type = ScalarType::Uint, .value = factor},
                           expression.location);
  }

  [[nodiscard]] FailureOr<uint64_t>
  constantWidth(const std::optional<SyntaxExpressionId> size, SMLoc location,
                StringRef description = "register width",
                bool allowEmpty = false,
                uint64_t limit = std::numeric_limits<int64_t>::max()) {
    if (!size) {
      return 1;
    }
    MQT_OQ3_TRY_ASSIGN(
        constant, requireConstant(
                      *size, location,
                      description + " must be a constant integer expression"));
    if (!isInteger(constant.type)) {
      return fail(location, description + " must be an integer expression");
    }
    const auto value = unsignedBits(constant);
    if ((!allowEmpty && value == 0) ||
        (constant.type == ScalarType::Int &&
         std::get<int64_t>(constant.value) < 0)) {
      return fail(location,
                  description + (allowEmpty ? " must be non-negative"
                                            : " must be greater than zero"));
    }
    if (value > limit) {
      return fail(location,
                  description + " exceeds the limit of " + Twine(limit));
    }
    return value;
  }

  [[nodiscard]] FailureOr<std::optional<uint64_t>>
  constantIndex(const SyntaxExpressionId id, const uint64_t width,
                SMLoc location) {
    MQT_OQ3_TRY_ASSIGN(constant, constantValue(id));
    if (!constant) {
      return std::optional<uint64_t>{};
    }
    if (!isInteger(constant->type)) {
      return fail(location, "index must be an integer expression");
    }
    auto value = asSigned(*constant);
    if (!value) {
      return fail(location, "unsigned value does not fit in signed i64");
    }
    if (*value < 0) {
      *value += static_cast<int64_t>(width);
    }
    if (*value < 0) {
      return fail(location, "index is out of bounds");
    }
    return std::optional<uint64_t>(static_cast<uint64_t>(*value));
  }

  [[nodiscard]] LogicalResult analyzeTopLevelBody() {
    assert(syntax.bodyIncludeContexts.empty() ||
           syntax.body.size() == syntax.bodyIncludeContexts.size());
    for (const auto [index, id] : llvm::enumerate(syntax.body)) {
      // Repeated includes share syntax IDs but bind fresh local variables.
      sizeOfExpressions_.clear();
      if (!syntax.bodyIncludeContexts.empty()) {
        currentIncludeContext = syntax.bodyIncludeContexts[index];
      }
      if (failed(analyzeStatement(syntax.statements[id], program.body,
                                  /*global=*/true))) {
        currentIncludeContext.reset();
        return failure();
      }
    }
    currentIncludeContext.reset();
    return success();
  }

  [[nodiscard]] std::optional<ExpressionId>
  normalizeProvenIndex(ExpressionId index, uint64_t width) {
    auto form = buildAffineForm(index);
    if (!form) {
      return std::nullopt;
    }
    const auto signedWidth = static_cast<int64_t>(width);
    const bool negative = !provesBound(*form, Bound::LB, 0);
    if (negative) {
      if (!provesBound(*form, Bound::UB, -1) ||
          !provesBound(*form, Bound::LB, -signedWidth)) {
        return std::nullopt;
      }
      form->constant += signedWidth;
    } else if (!provesBound(*form, Bound::UB, signedWidth - 1)) {
      return std::nullopt;
    }
    if (isAffineConstant(*form)) {
      return addConstant({
          .type = ScalarType::Int,
          .value = static_cast<int64_t>(form->constant),
      });
    }
    const auto expanded = expandAffineScalarValues(index);
    assert(expanded && "affine indices must have expandable expressions");
    if (!negative) {
      return expanded;
    }
    return addExpression({
        .kind = ExpressionKind::Add,
        .type = ScalarType::Int,
        .lhs = *expanded,
        .rhs = addConstant({.type = ScalarType::Int, .value = signedWidth}),
    });
  }

  /// Expand a bounded affine selection with a known length.
  ///
  /// Bounds and distinctness remain frontend proof obligations, including
  /// nonconstant indices. Bit-vector operations may request an empty selection
  /// for a whole-register slice instead of expanding its indices.
  [[nodiscard]] FailureOr<std::vector<ExpressionId>>
  resolveSliceIndices(const Slice& slice, uint64_t width, SMLoc location,
                      bool collapseWholeRegisterSlice = false) {
    bool positive = true;
    uint64_t stride = 1;
    if (slice.step) {
      MQT_OQ3_TRY_ASSIGN(value, constantValue(*slice.step));
      Constant constant;
      if (value) {
        constant = *value;
      } else {
        MQT_OQ3_TRY_ASSIGN(step, analyzeExpression(*slice.step));
        const auto form = buildAffineForm(step);
        if (!form || !isAffineConstant(*form)) {
          return fail(location, "register slice step must be statically known");
        }
        constant = {
            .type = ScalarType::Int,
            .value = static_cast<int64_t>(form->constant),
        };
      }
      if (!isInteger(constant.type)) {
        return fail(location,
                    "register slice step must be an integer expression");
      }
      if (constant.type == ScalarType::Uint) {
        stride = std::get<uint64_t>(constant.value);
      } else {
        const auto step = std::get<int64_t>(constant.value);
        positive = step > 0;
        // Unsigned magnitude also handles INT64_MIN without signed overflow.
        stride = positive ? static_cast<uint64_t>(step)
                          : uint64_t{0} - static_cast<uint64_t>(step);
      }
    }
    if (stride == 0) {
      return fail(location, "register slice step must not be zero");
    }
    const auto endpoint = [&](std::optional<SyntaxExpressionId> id,
                              uint64_t fallback) -> FailureOr<ExpressionId> {
      if (!id) {
        return addConstant(
            {.type = ScalarType::Int, .value = static_cast<int64_t>(fallback)});
      }
      MQT_OQ3_TRY_ASSIGN(value, constantIndex(*id, width, location));
      if (value) {
        if (*value >= width) {
          return fail(location, "register slice index is out of bounds");
        }
        return addConstant(
            {.type = ScalarType::Int, .value = static_cast<int64_t>(*value)});
      }
      MQT_OQ3_TRY_ASSIGN(index, analyzeExpression(*id));
      if (!isInteger(program.expressions[index].type)) {
        return fail(location,
                    "register slice index must be an integer expression");
      }
      const auto normalized = normalizeProvenIndex(index, width);
      if (!normalized) {
        return fail(location,
                    "cannot prove that register slice index is in bounds");
      }
      return *normalized;
    };
    MQT_OQ3_TRY_ASSIGN(start, endpoint(slice.start, positive ? 0 : width - 1));
    MQT_OQ3_TRY_ASSIGN(stop, endpoint(slice.stop, positive ? width - 1 : 0));
    const auto startForm = buildAffineForm(start);
    const auto stopForm = buildAffineForm(stop);
    assert(startForm && stopForm && "slice endpoints must be affine");
    auto difference = addAffineForms(*stopForm, negateAffineForm(*startForm));
    if (!positive) {
      difference = negateAffineForm(difference);
    }
    if (!isAffineConstant(difference)) {
      return fail(location, "register slice length must be statically known");
    }
    if (difference.constant < 0) {
      return fail(location, "register slice must not be empty");
    }
    const auto distance =
        static_cast<uint64_t>(static_cast<int64_t>(difference.constant));
    std::vector<ExpressionId> indices;
    if (collapseWholeRegisterSlice && positive && stride == 1 &&
        distance == width - 1 && isAffineConstant(*startForm) &&
        startForm->constant == 0) {
      return indices;
    }
    const auto count = distance / stride + 1;
    if (failed(checkRegisterExpansion(count, location))) {
      return failure();
    }
    indices.reserve(count);
    for (uint64_t offset = 0; offset <= distance;) {
      const auto signedOffset = positive ? static_cast<int64_t>(offset)
                                         : -static_cast<int64_t>(offset);
      if (isAffineConstant(*startForm)) {
        indices.push_back(addConstant({
            .type = ScalarType::Int,
            .value = static_cast<int64_t>(startForm->constant) + signedOffset,
        }));
      } else if (offset == 0) {
        indices.push_back(start);
      } else {
        indices.push_back(addExpression({
            .kind = ExpressionKind::Add,
            .type = ScalarType::Int,
            .lhs = start,
            .rhs =
                addConstant({.type = ScalarType::Int, .value = signedOffset}),
        }));
      }
      if (stride > distance - offset) {
        break;
      }
      offset += stride;
    }
    return indices;
  }

  [[nodiscard]] FailureOr<const DurationLiteral*>
  resolveDuration(const SyntaxDuration& duration,
                  bool requireConst = false) const {
    if (const auto* literal = std::get_if<DurationLiteral>(&duration)) {
      return literal;
    }
    const auto& reference = std::get<DurationReference>(duration);
    const auto* symbol = lookup(reference.identifier);
    if (symbol == nullptr) {
      return fail(reference.location,
                  "unknown duration '" + reference.identifier + "'");
    }
    if (symbol->duration == nullptr) {
      return fail(reference.location, "identifier '" + reference.identifier +
                                          "' is not a duration");
    }
    if (requireConst && symbol->kind != SymbolKind::Constant) {
      return fail(reference.location,
                  "const duration requires a constant initializer");
    }
    return symbol->duration;
  }

  [[nodiscard]] LogicalResult analyzeBody(ArrayRef<SyntaxStatementId> source,
                                          std::vector<StatementId>& destination,
                                          const bool global) {
    for (const auto id : source) {
      if (!reachable) {
        break;
      }
      if (failed(
              analyzeStatement(syntax.statements[id], destination, global))) {
        return failure();
      }
    }
    return success();
  }

  [[nodiscard]] LogicalResult
  analyzeStatement(const SyntaxStatement& statement,
                   std::vector<StatementId>& destination, const bool global) {
    return std::visit(
        [&](const auto& data) -> LogicalResult {
          using T = std::decay_t<decltype(data)>;
          if constexpr (!std::is_same_v<T, SyntaxGateCall> &&
                        !std::is_same_v<T, SyntaxFor> &&
                        !std::is_same_v<T, SyntaxWhile>) {
            if (!activeGate_.empty() &&
                !(program.openQASM2 && std::is_same_v<T, SyntaxBarrier>)) {
              return fail(
                  statement.location,
                  "gate bodies may contain only gate calls and loops over "
                  "gate calls");
            }
          }
          if constexpr (std::is_same_v<T, SyntaxStandardLibraryInclude>) {
            return activateStandardLibrary(statement.location, data.kind);
          } else if constexpr (std::is_same_v<T, SyntaxScalarDeclaration>) {
            return analyzeScalarDeclaration(statement.location, data,
                                            destination, global);
          } else if constexpr (std::is_same_v<T, SyntaxDurationDeclaration>) {
            if (program.openQASM2) {
              return fail(statement.location, "duration requires OpenQASM 3");
            }
            MQT_OQ3_TRY_ASSIGN(duration,
                               resolveDuration(data.initializer, data.isConst));
            return declare(statement.location, data.identifier,
                           {
                               .kind = data.isConst ? SymbolKind::Constant
                                                    : SymbolKind::Duration,
                               .duration = duration,
                           });
          } else if constexpr (std::is_same_v<T, SyntaxArrayDeclaration>) {
            return analyzeArrayDeclaration(statement.location, data,
                                           destination, global);
          } else if constexpr (std::is_same_v<T, SyntaxAssignment>) {
            return analyzeAssignment(statement.location, data, destination);
          } else if constexpr (std::is_same_v<T, SyntaxAlias>) {
            if (program.openQASM2) {
              return fail(statement.location, "aliases require OpenQASM 3");
            }
            SmallVector<QubitReference> refs;
            for (const auto& operand : data.operands) {
              if (failed(resolveQubitOperand(operand, refs)) ||
                  failed(
                      checkRegisterExpansion(refs.size(), operand.location))) {
                return failure();
              }
            }
            if (llvm::any_of(refs, [](const auto& ref) {
                  return ref.provenIndex.has_value();
                })) {
              return fail(statement.location,
                          "alias indices must be statically known");
            }
            auto id = static_cast<uint32_t>(program.aliases.size());
            program.aliases.push_back({
                .globalName = global ? data.identifier.str() : std::string{},
                .members = std::move(refs),
            });
            return declare(statement.location, data.identifier,
                           {.kind = SymbolKind::Alias, .id = id});
          } else if constexpr (std::is_same_v<T, SyntaxQubitDeclaration> ||
                               std::is_same_v<T, SyntaxBitDeclaration>) {
            return analyzeRegisterDeclaration(statement.location, data,
                                              destination, global);
          } else if constexpr (std::is_same_v<T, SyntaxMeasurement>) {
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               analyzeMeasurement(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxDelay>) {
            if (program.openQASM2) {
              return fail(statement.location, "delay requires OpenQASM 3");
            }
            MQT_OQ3_TRY_ASSIGN(duration, resolveDuration(data.duration));
            SmallVector<QubitReference, 1> qubits;
            if (failed(resolveQubitOperand(data.operand, qubits))) {
              return failure();
            }
            if (qubits.size() != 1) {
              return fail(data.operand.location,
                          "delay requires a single qubit");
            }
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               addStatement(statement.location,
                                            DelayStatement{
                                                .qubit = qubits.front(),
                                                .duration = duration->value,
                                                .unit = duration->unit.str(),
                                            }));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxReset>) {
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               analyzeReset(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxBarrier>) {
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               analyzeBarrier(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxGateCall>) {
            return analyzeGateApplication(data, destination);
          } else if constexpr (std::is_same_v<T, SyntaxGateDefinition>) {
            if (!global) {
              return fail(statement.location,
                          "gate definitions are only allowed at global scope");
            }
            return analyzeGateDefinition(statement.location, data);
          } else if constexpr (std::is_same_v<T, SyntaxSubroutineDefinition>) {
            if (!global) {
              return fail(
                  statement.location,
                  "subroutine definitions are only allowed at global scope");
            }
            return analyzeSubroutineDefinition(statement.location, data);
          } else if constexpr (std::is_same_v<T,
                                              SyntaxSubroutineCallStatement>) {
            MQT_OQ3_TRY_ASSIGN(
                call, analyzeSubroutineCall(syntax.expressions[data.call]));
            MQT_OQ3_TRY_ASSIGN(typed,
                               addStatement(statement.location,
                                            SubroutineCallStatement{call}));
            destination.push_back(typed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxReturn>) {
            return fail(
                statement.location,
                "only a final top-level subroutine return is supported");
          } else if constexpr (std::is_same_v<T, SyntaxIf>) {
            MQT_OQ3_TRY_ASSIGN(analyzed, analyzeIf(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxFor>) {
            MQT_OQ3_TRY_ASSIGN(analyzed, analyzeFor(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxBreak> ||
                               std::is_same_v<T, SyntaxContinue>) {
            constexpr bool continuing = std::is_same_v<T, SyntaxContinue>;
            if (loopExits.empty()) {
              return fail(
                  statement.location,
                  continuing
                      ? "continue requires an enclosing for or while loop"
                      : "break requires an enclosing for or while loop");
            }
            if (activePath) {
              recordExit(continuing);
            }
            reachable = false;
            using Jump = std::conditional_t<continuing, ContinueStatement,
                                            BreakStatement>;
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               addStatement(statement.location, Jump{}));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxWhile>) {
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               analyzeWhile(statement.location, data));
            destination.push_back(analyzed);
            return success();
          } else if constexpr (std::is_same_v<T, SyntaxSwitch>) {
            MQT_OQ3_TRY_ASSIGN(analyzed,
                               analyzeSwitch(statement.location, data));
            destination.push_back(analyzed);
            return success();
          }
          llvm_unreachable("unknown syntax statement kind");
        },
        statement.data);
  }

  [[nodiscard]] LogicalResult
  activateStandardLibrary(SMLoc location, const StandardLibraryKind kind) {
    auto& alreadyIncluded = kind == StandardLibraryKind::StdGates
                                ? stdGatesIncluded_
                                : qelib1Included_;
    if (alreadyIncluded) {
      return fail(location, kind == StandardLibraryKind::StdGates
                                ? "stdgates.inc is included more than once"
                                : "qelib1.inc is included more than once");
    }
    for (const auto& gate : getGateCatalog()) {
      const bool belongsToLibrary = kind == StandardLibraryKind::StdGates
                                        ? belongsToStdGates(gate.availability)
                                        : belongsToQELib1(gate.availability);
      if (!belongsToLibrary) {
        continue;
      }
      if (customGates.contains(gate.name) || subroutines_.contains(gate.name) ||
          lookup(gate.name) != nullptr) {
        return fail(location, "standard-library gate '" + gate.name +
                                  "' is already declared");
      }
    }
    alreadyIncluded = true;
    return success();
  }

  [[nodiscard]] FailureOr<ScalarId>
  bindScalar(SMLoc location, StringRef identifier, ScalarType type,
             unsigned integerWidth, bool initialized,
             SymbolKind kind = SymbolKind::Scalar, unsigned angleBits = 0) {
    const auto id = static_cast<ScalarId>(program.scalars.size());
    program.scalars.push_back({
        .type = type,
        .integerWidth = integerWidth,
        .name = identifier.str(),
        .location = getSourceLocation(location),
    });
    scalarStateSlots_.push_back(init.scalars.size());
    init.scalars.push_back(initialized);
    scalarGenerations.push_back(0);
    affineScalarValues.emplace_back();
    if (failed(declare(location, identifier,
                       {
                           .kind = kind,
                           .type = type,
                           .id = id,
                           .constant = std::nullopt,
                           .integerWidth = integerWidth,
                           .angleWidth = angleBits,
                       }))) {
      return failure();
    }
    return id;
  }

  [[nodiscard]] LogicalResult analyzeScalarDeclaration(
      SMLoc location, const SyntaxScalarDeclaration& declaration,
      std::vector<StatementId>& destination, const bool global) {
    const bool isInput = declaration.io == IOQualifier::Input;
    const bool isOutput = declaration.io == IOQualifier::Output;
    if ((isInput || isOutput) && !global) {
      return fail(location,
                  "inputs and outputs must be declared at global scope");
    }
    if (isInput && program.openQASM2) {
      return fail(location, "OpenQASM 2 does not support input declarations");
    }
    const auto type = declaration.kind;
    if (isInput && declaration.identifier.starts_with("_mqt_")) {
      return fail(location,
                  "the '_mqt_' prefix is reserved for generated names");
    }
    if (type == ScalarType::Float && declaration.size) {
      MQT_OQ3_TRY_ASSIGN(width, constantWidth(declaration.size, location));
      if (width != 64) {
        return fail(location, "float declarations require a width of 64");
      }
    }
    unsigned integerWidth = 0;
    if (isInteger(type) && declaration.size) {
      MQT_OQ3_TRY_ASSIGN(width, bitVectorCastWidth(declaration.size, location));
      integerWidth = static_cast<unsigned>(width);
    }
    if (type == ScalarType::Angle) {
      if (isOutput) {
        return fail(location, "angle outputs are not supported");
      }
      if (!declaration.initializer) {
        return fail(location,
                    "angle declarations require a compile-time initializer");
      }
      MQT_OQ3_TRY_ASSIGN(isConstant,
                         isConstantExpression(*declaration.initializer));
      if (!isConstant) {
        return fail(location,
                    "angle declarations require a compile-time initializer");
      }
      MQT_OQ3_TRY_ASSIGN(width, angleWidth(declaration.size, location));
      MQT_OQ3_TRY_ASSIGN(initializer,
                         evaluateConstant(*declaration.initializer));
      MQT_OQ3_TRY_ASSIGN(constant,
                         convertToFixedAngle(initializer, width, location));
      return declare(location, declaration.identifier,
                     {
                         .kind = SymbolKind::Constant,
                         .type = ScalarType::Angle,
                         .constant = constant,
                     });
    }
    if (declaration.isConst) {
      if (!declaration.initializer) {
        return fail(location,
                    "const declaration requires a constant initializer");
      }
      MQT_OQ3_TRY_ASSIGN(
          initializer,
          requireConstant(*declaration.initializer, location,
                          "const declaration requires a constant initializer"));
      if (!canImplicitlyPromote(initializer, type)) {
        return fail(location, "constant initializer of type '" +
                                  scalarTypeName(initializer.type) +
                                  "' cannot be implicitly promoted to '" +
                                  scalarTypeName(type) + "'");
      }
      MQT_OQ3_TRY_ASSIGN(constant,
                         foldCast(initializer, type, integerWidth, location));
      return declare(location, declaration.identifier,
                     {
                         .kind = SymbolKind::Constant,
                         .type = type,
                         .constant = constant,
                         .integerWidth = integerWidth,
                     });
    }

    MQT_OQ3_TRY_ASSIGN(id, bindScalar(location, declaration.identifier, type,
                                      integerWidth, isInput));
    if (isInput) {
      program.inputs.push_back(id);
      return success();
    }
    if (global) {
      const ProgramOutput output{.kind = OutputKind::Scalar, .symbol = id};
      implicitOutputs.push_back(output);
      if (isOutput) {
        explicitOutputs.push_back(output);
      }
    }
    ScalarDeclarationStatement typed{.scalar = id, .initializer = std::nullopt};
    if (declaration.initializer) {
      MQT_OQ3_TRY_ASSIGN(value, analyzeElementValue(type, integerWidth,
                                                    *declaration.initializer));
      typed.initializer = value;
      recordScalarWrite(id, value);
    }
    MQT_OQ3_TRY_ASSIGN(statement, addStatement(location, typed));
    destination.push_back(statement);
    return success();
  }

  void recordScalarWrite(ScalarId id, ExpressionId value) {
    const auto slot = scalarStateSlots_[id];
    init.scalars[slot] = true;
    if (isInteger(program.scalars[id].type)) {
      affineScalarValues[slot] = buildAffineForm(value)
                                     ? expandAffineScalarValues(value)
                                     : std::nullopt;
    }
  }

  [[nodiscard]] FailureOr<ExpressionId>
  analyzeArrayValue(ArrayId array, SyntaxExpressionId value) {
    const auto& declaration = program.arrays[array];
    return analyzeElementValue(declaration.type, declaration.elementWidth,
                               value);
  }

  [[nodiscard]] FailureOr<ExpressionId>
  analyzeElementValue(ScalarType type, unsigned width,
                      SyntaxExpressionId value) {
    const auto location = syntax.expressions[value].location;
    if (type == ScalarType::Angle) {
      MQT_OQ3_TRY_ASSIGN(
          constant,
          requireConstant(value, location,
                          "angle values require compile-time values"));
      MQT_OQ3_TRY_ASSIGN(converted,
                         convertToFixedAngle(constant, width, location));
      return addConstant(converted);
    }
    if (type == ScalarType::Bool) {
      MQT_OQ3_TRY_ASSIGN(condition, analyzeBoolValue(value));
      return addExpression({
          .kind = ExpressionKind::Condition,
          .type = ScalarType::Bool,
          .condition = condition,
      });
    }
    MQT_OQ3_TRY_ASSIGN(expression, analyzeExpression(value));
    return castExpression(expression, type, location, width);
  }

  [[nodiscard]] bool isRuntimeAngle(ExpressionId value) const {
    const auto& expression = program.expressions[value];
    return (expression.kind == ExpressionKind::ArrayLoad ||
            expression.kind == ExpressionKind::Variable) &&
           expression.type == ScalarType::Angle;
  }

  [[nodiscard]] LogicalResult
  analyzeArrayInitializer(ArrayId array,
                          const SyntaxArrayInitializer& initializer,
                          size_t dimension, std::vector<ExpressionId>& values) {
    const auto& shape = program.arrays[array].shape;
    if (dimension == shape.size()) {
      const auto* value = std::get_if<SyntaxExpressionId>(&initializer.value);
      if (value == nullptr) {
        return fail(initializer.location,
                    "array initializer requires a scalar element");
      }
      MQT_OQ3_TRY_ASSIGN(converted, analyzeArrayValue(array, *value));
      values.push_back(converted);
      return success();
    }
    const auto* elements =
        std::get_if<std::vector<SyntaxArrayInitializer>>(&initializer.value);
    if (elements == nullptr ||
        elements->size() != static_cast<size_t>(shape[dimension])) {
      return fail(
          initializer.location,
          "array initializer length must match each declared dimension");
    }
    for (const auto& element : *elements) {
      if (failed(
              analyzeArrayInitializer(array, element, dimension + 1, values))) {
        return failure();
      }
    }
    return success();
  }

  [[nodiscard]] FailureOr<std::vector<ArraySelection>>
  analyzeArraySelection(ArrayId array, std::optional<SyntaxExpressionId> index,
                        ArrayRef<SyntaxExpressionId> additional,
                        SMLoc location) {
    const auto& shape = program.arrays[array].shape;
    const auto count = index ? additional.size() + 1 : 0;
    if (count > shape.size()) {
      return fail(location,
                  "array element access requires one index per dimension");
    }
    std::vector<ArraySelection> selection;
    for (const auto [dimension, extent] : llvm::enumerate(shape)) {
      if (dimension >= count) {
        ArraySelection whole{
            .offset = addConstant({
                .type = ScalarType::Int,
                .value = int64_t{0},
            }),
            .size = extent,
        };
        if (extent < 0) {
          whole.runtime = ArrayRange{
              .step =
                  addConstant({.type = ScalarType::Int, .value = int64_t{1}}),
          };
        }
        selection.push_back(whole);
        continue;
      }
      const auto id = dimension == 0 ? *index : additional[dimension - 1];
      const auto& expression = syntax.expressions[id];
      if (expression.kind != Expr::Kind::Range) {
        MQT_OQ3_TRY_ASSIGN(offset, analyzeArrayIndex(id, extent, location));
        selection.push_back({.offset = offset});
        continue;
      }
      const auto constant = [&](std::optional<SyntaxExpressionId> bound,
                                int64_t fallback) -> FailureOr<int64_t> {
        if (!bound) {
          return fallback;
        }
        MQT_OQ3_TRY_ASSIGN(value, evaluateConstant(*bound));
        if (!isInteger(value.type) || !asSigned(value)) {
          return fail(location,
                      "array range requires integers that fit in i64");
        }
        return *asSigned(value);
      };
      bool runtime = false;
      for (const auto bound :
           {expression.lhs, expression.rhs, expression.step}) {
        if (bound) {
          MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(*bound));
          runtime |= !isConstant;
        }
      }
      // Explicit nonnegative endpoints have a fixed distance even on a
      // #dim parameter. Negative or omitted endpoints depend on its extent.
      if (!runtime && extent < 0) {
        MQT_OQ3_TRY_ASSIGN(start, constant(expression.lhs, -1));
        MQT_OQ3_TRY_ASSIGN(stop, constant(expression.rhs, -1));
        runtime = start < 0 || stop < 0;
      }
      if (runtime) {
        ArrayRange range;
        if (expression.lhs) {
          MQT_OQ3_TRY_ASSIGN(
              start, analyzeArrayIndex(*expression.lhs, extent, location));
          range.start = start;
        }
        if (expression.rhs) {
          MQT_OQ3_TRY_ASSIGN(
              stop, analyzeArrayIndex(*expression.rhs, extent, location));
          range.stop = stop;
        }
        MQT_OQ3_TRY_ASSIGN(constantStep,
                           expression.step
                               ? isConstantExpression(*expression.step)
                               : FailureOr<bool>(true));
        if (constantStep) {
          MQT_OQ3_TRY_ASSIGN(step, constant(expression.step, 1));
          if (step == 0) {
            return fail(location, "array range step must not be zero");
          }
          range.step = addConstant({.type = ScalarType::Int, .value = step});
        } else {
          MQT_OQ3_TRY_ASSIGN(step, analyzeExpression(*expression.step));
          if (!isInteger(program.expressions[step].type)) {
            return fail(location, "array range step must be an integer");
          }
          range.step = step;
        }
        selection.push_back({.size = -1, .runtime = range});
        continue;
      }
      MQT_OQ3_TRY_ASSIGN(stride, constant(expression.step, 1));
      if (stride == 0) {
        return fail(location, "array range step must not be zero");
      }
      if (extent == 0 && !expression.lhs && !expression.rhs) {
        selection.push_back({
            .offset =
                addConstant({.type = ScalarType::Int, .value = int64_t{0}}),
            .size = 0,
        });
        continue;
      }
      MQT_OQ3_TRY_ASSIGN(start,
                         constant(expression.lhs, stride > 0 ? 0 : extent - 1));
      MQT_OQ3_TRY_ASSIGN(stop,
                         constant(expression.rhs, stride > 0 ? extent - 1 : 0));
      start += start < 0 ? extent : 0;
      stop += stop < 0 ? extent : 0;
      const auto limit =
          extent < 0 ? static_cast<int64_t>(ARRAY_ELEMENT_LIMIT) : extent;
      if (start < 0 || start >= limit || stop < 0 || stop >= limit) {
        return fail(location, "array range is out of bounds");
      }
      if ((stride > 0 && start > stop) || (stride < 0 && start < stop)) {
        return fail(location, "array range must not be empty");
      }
      const auto size = 1 + (stop - start) / stride;
      selection.push_back({
          .offset = addConstant({.type = ScalarType::Int, .value = start}),
          .size = size,
          // A one-element range has no observable stride.
          .stride = size == 1 ? 1 : stride,
      });
    }
    return selection;
  }

  [[nodiscard]] FailureOr<ArrayCopySource>
  analyzeArraySource(const SyntaxExpression& expression, SMLoc location,
                     StringRef diagnostic) {
    const auto* symbol = (expression.kind == Expr::Kind::Identifier ||
                          expression.kind == Expr::Kind::Index ||
                          expression.kind == Expr::Kind::Slice)
                             ? lookup(expression.identifier)
                             : nullptr;
    if (symbol == nullptr || symbol->kind != SymbolKind::Array) {
      return fail(location, diagnostic);
    }
    MQT_OQ3_TRY_ASSIGN(indices, analyzeArraySelection(
                                    symbol->id, expression.lhs,
                                    expression.operands, expression.location));
    return ArrayCopySource{.array = symbol->id, .indices = std::move(indices)};
  }

  [[nodiscard]] static SmallVector<int64_t>
  selectedShape(ArrayRef<ArraySelection> selection) {
    SmallVector<int64_t> result;
    for (const auto& index : selection) {
      if (!index.isScalar()) {
        result.push_back(index.size);
      }
    }
    return result;
  }

  [[nodiscard]] FailureOr<ExpressionId> analyzeSizeOf(SyntaxExpressionId id) {
    if (const auto found = sizeOfExpressions_.find(id);
        found != sizeOfExpressions_.end()) {
      return found->second;
    }
    // The analyzed operands are kept for reuse, so they need real values.
    const llvm::SaveAndRestore evaluated(typeCheckOnly_, false);
    const auto& expression = syntax.expressions[id];
    MQT_OQ3_TRY_ASSIGN(
        source, analyzeArraySource(
                    syntax.expressions[*expression.lhs], expression.location,
                    "sizeof requires an array or subarray argument"));
    SmallVector<size_t> dimensions;
    for (const auto [dimension, index] : llvm::enumerate(source.indices)) {
      if (!index.isScalar()) {
        dimensions.push_back(dimension);
      }
    }
    if (dimensions.empty()) {
      return fail(expression.location,
                  "sizeof requires an array or subarray argument");
    }
    int64_t dimension = 0;
    if (expression.rhs) {
      MQT_OQ3_TRY_ASSIGN(
          value,
          requireConstant(*expression.rhs, expression.location,
                          "sizeof dimension must be a compile-time integer"));
      if (!isInteger(value.type) || !asSigned(value)) {
        return fail(expression.location,
                    "sizeof dimension must be an integer that fits in i64");
      }
      dimension = *asSigned(value);
    }
    if (dimension < 0 || std::cmp_greater_equal(dimension, dimensions.size())) {
      return fail(expression.location, "sizeof dimension is out of bounds");
    }
    const auto sourceDimension = dimensions[dimension];
    const auto& index = source.indices[sourceDimension];
    ExpressionId size = 0;
    if (index.runtime) {
      const auto query = static_cast<uint32_t>(program.arraySizeQueries.size());
      program.arraySizeQueries.push_back({
          .range = *index.runtime,
          .extent = program.arrays[source.array].shape[sourceDimension],
          .array = source.array,
          .dimension = static_cast<uint32_t>(sourceDimension),
      });
      size = addExpression({
          .kind = ExpressionKind::ArraySize,
          .type = ScalarType::Uint,
          .arraySizeQuery = query,
      });
    } else {
      size = addConstant({
          .type = ScalarType::Uint,
          .value = static_cast<uint64_t>(index.size),
      });
    }
    sizeOfExpressions_.try_emplace(id, size);
    return size;
  }

  /// Return false for a dynamic selection or a rejected contiguous run.
  template <typename Visitor>
  [[nodiscard]] bool visitArraySelectionRuns(ArrayId array,
                                             ArrayRef<ArraySelection> selection,
                                             const Visitor& visit) const {
    SmallVector<int64_t> offsets;
    for (const auto& index : selection) {
      if (index.runtime) {
        return false;
      }
      const auto& offset = program.expressions[index.offset];
      if (offset.kind != ExpressionKind::Constant) {
        return false;
      }
      offsets.push_back(std::get<int64_t>(offset.constant));
    }
    const auto& shape = program.arrays[array].shape;
    const auto traverse = [&](auto&& self, size_t dimension,
                              int64_t offset) -> bool {
      const auto& index = selection[dimension];
      const auto first = offset * shape[dimension] + offsets[dimension];
      const auto size = (index.isScalar() ? 1 : index.size);
      if (dimension + 1 == selection.size() && index.stride == 1) {
        return visit(static_cast<unsigned>(first),
                     static_cast<unsigned>(first + size));
      }
      for (int64_t i = 0; i < size; ++i) {
        const auto selected = first + i * index.stride;
        const auto accepted = dimension + 1 == selection.size()
                                  ? visit(static_cast<unsigned>(selected),
                                          static_cast<unsigned>(selected + 1))
                                  : self(self, dimension + 1, selected);
        if (!accepted) {
          return false;
        }
      }
      return true;
    };
    return traverse(traverse, 0, 0);
  }

  [[nodiscard]] bool
  isArraySelectionInitialized(const ArrayCopySource& source) const {
    const auto& initialized = *init.bits[arrayStateSlots_[source.array]];
    return initialized.all() ||
           visitArraySelectionRuns(source.array, source.indices,
                                   [&](unsigned first, unsigned last) {
                                     return initialized.find_first_unset_in(
                                                first, last) == -1;
                                   });
  }

  [[nodiscard]] LogicalResult
  analyzeArrayCopy(ArrayId target, std::vector<ArraySelection> targetIndices,
                   SyntaxExpressionId value, SMLoc location,
                   std::vector<StatementId>& destination) {
    const auto targetShape = selectedShape(targetIndices);
    const auto mismatch = [&] {
      return fail(location,
                  "array copy requires matching shapes and element types");
    };
    const auto& to = program.arrays[target];
    std::vector<ArrayCopySource> sources;
    SmallVector<SyntaxExpressionId> pending{value};
    int64_t extent = 0;
    while (!pending.empty()) {
      const auto& expression = syntax.expressions[pending.pop_back_val()];
      if (expression.kind == Expr::Kind::Concat) {
        pending.push_back(*expression.rhs);
        pending.push_back(*expression.lhs);
        continue;
      }
      MQT_OQ3_TRY_ASSIGN(
          source, analyzeArraySource(
                      expression, location,
                      "array copy requires an array or subarray source"));
      const auto shape = selectedShape(source.indices);
      const auto& from = program.arrays[source.array];
      if (shape.empty() || shape.size() != targetShape.size() ||
          from.type != to.type ||
          (from.elementWidth == 0 ? 64 : from.elementWidth) !=
              (to.elementWidth == 0 ? 64 : to.elementWidth)) {
        return mismatch();
      }
      for (size_t dimension = 1; dimension < shape.size(); ++dimension) {
        if (shape[dimension] >= 0 && targetShape[dimension] >= 0 &&
            shape[dimension] != targetShape[dimension]) {
          return mismatch();
        }
      }
      extent = extent < 0 || shape.front() < 0 ? -1 : extent + shape.front();
      if (std::cmp_greater(extent, ARRAY_ELEMENT_LIMIT)) {
        return mismatch();
      }
      if (!isArraySelectionInitialized(source)) {
        return fail(location, "array copy source has uninitialized elements");
      }
      sources.push_back(std::move(source));
    }
    if (extent >= 0 && targetShape.front() >= 0 &&
        extent != targetShape.front()) {
      return mismatch();
    }
    if (!init.bits[arrayStateSlots_[target]]->all()) {
      BitInitialization* initialized = nullptr;
      std::ignore = visitArraySelectionRuns(
          target, targetIndices, [&](unsigned first, unsigned last) {
            if (initialized == nullptr) {
              initialized = &init.writable(arrayStateSlots_[target]);
            }
            if (last == first + 1) {
              initialized->set(first);
            } else {
              initialized->set(first, last);
            }
            return true;
          });
    }
    MQT_OQ3_TRY_ASSIGN(
        statement,
        addStatement(location, ArrayCopyStatement{
                                   .sources = std::move(sources),
                                   .target = target,
                                   .targetIndices = std::move(targetIndices),
                               }));
    destination.push_back(statement);
    return success();
  }

  [[nodiscard]] LogicalResult
  analyzeArrayDeclaration(SMLoc location,
                          const SyntaxArrayDeclaration& declaration,
                          std::vector<StatementId>& destination, bool global) {
    if (program.openQASM2) {
      return fail(location, "array declarations require OpenQASM 3");
    }
    if (!global) {
      return fail(location, "arrays must be declared at global scope");
    }
    std::vector<int64_t> shape;
    for (const auto dimension : declaration.dimensions) {
      MQT_OQ3_TRY_ASSIGN(
          extent, constantWidth(dimension, location, "array dimension",
                                /*allowEmpty=*/true, ARRAY_ELEMENT_LIMIT));
      shape.push_back(static_cast<int64_t>(extent));
    }
    uint64_t length = llvm::is_contained(shape, 0) ? 0 : 1;
    for (const auto dimension : shape) {
      const auto extent = static_cast<uint64_t>(dimension);
      if (extent != 0 && length > ARRAY_ELEMENT_LIMIT / extent) {
        return fail(location, "array element count exceeds the limit of " +
                                  Twine(ARRAY_ELEMENT_LIMIT));
      }
      length *= extent;
    }
    if (length > ARRAY_ELEMENT_LIMIT - totalArrayElements) {
      return fail(location, "total array elements exceed the limit of " +
                                Twine(ARRAY_ELEMENT_LIMIT));
    }
    totalArrayElements += length;
    const auto type = declaration.kind;
    unsigned width = 0;
    if (type == ScalarType::Angle) {
      MQT_OQ3_TRY_ASSIGN(bits, angleWidth(declaration.elementWidth, location));
      width = bits;
    } else if (declaration.elementWidth) {
      if (type == ScalarType::Bool) {
        return fail(location, "bool array elements do not have a width");
      }
      MQT_OQ3_TRY_ASSIGN(
          bits, bitVectorCastWidth(declaration.elementWidth, location));
      if (type == ScalarType::Float && bits != 64) {
        return fail(location, "float array elements support only width 64");
      }
      width = static_cast<unsigned>(bits);
    }
    const auto id = static_cast<ArrayId>(program.arrays.size());
    program.arrays.push_back({
        .type = type,
        .elementWidth = width,
        .shape = std::move(shape),
        .name = declaration.identifier.str(),
        .location = getSourceLocation(location),
    });
    arrayStateSlots_.push_back(init.bits.size());
    init.bits.push_back(std::make_shared<BitInitialization>(length, false));
    if (failed(declare(location, declaration.identifier,
                       {
                           .kind = SymbolKind::Array,
                           .type = type,
                           .id = id,
                           .constant = std::nullopt,
                       }))) {
      return failure();
    }
    if (declaration.output) {
      explicitOutputs.push_back({.kind = OutputKind::Array, .symbol = id});
    }
    ArrayDeclarationStatement typed{.array = id, .initializer = {}};
    std::optional<SyntaxExpressionId> copySource;
    if (declaration.initializer) {
      if (const auto* value = std::get_if<SyntaxExpressionId>(
              &declaration.initializer->value)) {
        copySource = *value;
      } else {
        typed.initializer.reserve(length);
        if (failed(analyzeArrayInitializer(id, *declaration.initializer, 0,
                                           typed.initializer))) {
          return failure();
        }
      }
    }
    MQT_OQ3_TRY_ASSIGN(statement, addStatement(location, std::move(typed)));
    destination.push_back(statement);
    if (copySource) {
      MQT_OQ3_TRY_ASSIGN(selection,
                         analyzeArraySelection(id, std::nullopt, {}, location));
      if (failed(analyzeArrayCopy(id, std::move(selection), *copySource,
                                  location, destination))) {
        return failure();
      }
    }
    if (declaration.initializer) {
      init.writable(arrayStateSlots_[id]).clear();
    }
    return success();
  }

  [[nodiscard]] FailureOr<ExpressionId>
  analyzeArrayIndex(SyntaxExpressionId source, int64_t length, SMLoc location) {
    if (length >= 0) {
      MQT_OQ3_TRY_ASSIGN(
          constant,
          constantIndex(source, static_cast<uint64_t>(length), location));
      if (constant) {
        if (std::cmp_greater_equal(*constant, length)) {
          return fail(location, "array index is out of bounds");
        }
        return addConstant({
            .type = ScalarType::Int,
            .value = static_cast<int64_t>(*constant),
        });
      }
    }
    MQT_OQ3_TRY_ASSIGN(dynamic, analyzeExpression(source));
    if (!isInteger(program.expressions[dynamic].type)) {
      return fail(location, "array index must be an integer expression");
    }
    return dynamic;
  }

  [[nodiscard]] FailureOr<std::vector<ExpressionId>>
  analyzeArrayIndices(ArrayId array, std::optional<SyntaxExpressionId> index,
                      ArrayRef<SyntaxExpressionId> additional, SMLoc location) {
    if (!index) {
      return fail(location, "array access requires an element index");
    }
    const auto& shape = program.arrays[array].shape;
    const auto count = additional.size() + 1;
    if (count != shape.size()) {
      return fail(location,
                  "array element access requires one index per dimension");
    }
    std::vector<ExpressionId> indices;
    for (size_t dimension = 0; dimension < count; ++dimension) {
      const auto source = dimension == 0 ? *index : additional[dimension - 1];
      const auto length = shape[dimension];
      MQT_OQ3_TRY_ASSIGN(value, analyzeArrayIndex(source, length, location));
      indices.push_back(value);
    }
    return indices;
  }

  [[nodiscard]] std::optional<size_t>
  trackedArrayOffset(ArrayId array, ArrayRef<ExpressionId> indices) const {
    if (init.bits[arrayStateSlots_[array]]->empty()) {
      return std::nullopt;
    }
    size_t offset = 0;
    for (const auto [dimension, index] : llvm::enumerate(indices)) {
      const auto& expression = program.expressions[index];
      if (expression.kind != ExpressionKind::Constant) {
        return std::nullopt;
      }
      offset =
          offset * static_cast<size_t>(program.arrays[array].shape[dimension]) +
          static_cast<size_t>(std::get<int64_t>(expression.constant));
    }
    return offset;
  }

  [[nodiscard]] FailureOr<ExpressionId>
  analyzeArrayLoad(ArrayId array, const SyntaxExpression& expression) {
    if (!activeGate_.empty()) {
      return fail(expression.location,
                  "gate definitions cannot capture array entries");
    }
    MQT_OQ3_TRY_ASSIGN(indices, analyzeArrayIndices(array, expression.lhs,
                                                    expression.operands,
                                                    expression.location));
    const auto& initialized = *init.bits[arrayStateSlots_[array]];
    if (!typeCheckOnly_) {
      if (const auto offset = trackedArrayOffset(array, indices)) {
        if (!initialized[*offset]) {
          return fail(expression.location, "array element is uninitialized");
        }
      } else if (!initialized.all()) {
        return fail(expression.location,
                    "dynamic array index may read an uninitialized element");
      }
    }
    const auto& declaration = program.arrays[array];
    return addExpression({
        .kind = ExpressionKind::ArrayLoad,
        .type = declaration.type,
        .array = array,
        .indices = std::move(indices),
        .integerWidth =
            isInteger(declaration.type) ? declaration.elementWidth : 0,
    });
  }

  [[nodiscard]] std::optional<IndexedWrite>
  indexedBit(const frontend::BitReference& bit) const {
    const auto& expr = program.expressions[*bit.dynamicIndex];
    // Even a loop with unknown bounds can read its own write to c[i].
    if (expr.kind == ExpressionKind::Variable &&
        activeInductions.contains(expr.variable) &&
        !loopVariantScalars.contains(expr.variable)) {
      return IndexedWrite{bit.reg, expr.variable, 1, 0};
    }
    if (!bit.provenInBounds) {
      return std::nullopt;
    }
    const auto form = buildAffineForm(*bit.dynamicIndex);
    if (!form || form->constant < AFFINE_MIN || form->constant > AFFINE_MAX) {
      return std::nullopt;
    }
    std::optional<IndexedWrite> write;
    for (const auto& [scalar, iv] : activeInductions) {
      if (!iv.dimension || form->coefficients[*iv.dimension] == 0) {
        continue;
      }
      const auto& scale = form->coefficients[*iv.dimension];
      if (write || scale < AFFINE_MIN || scale > AFFINE_MAX) {
        return std::nullopt;
      }
      write.emplace(bit.reg, scalar, static_cast<int64_t>(scale),
                    static_cast<int64_t>(form->constant));
    }
    return write;
  }

  struct IndexRange {
    unsigned first;
    unsigned last;
    unsigned step;

    // A step dividing 32 repeats in 32-bit and 64-bit words. Use a mask
    // only when there are fewer mask words than selected bits.
    [[nodiscard]] bool useMask() const {
      return last >= 32 && 32 % step == 0 && last / 32 < (last - first) / step;
    }

    void markPattern(BitInitialization& bits) const {
      const auto pattern =
          llvm::APInt::getSplat(64,
                                llvm::APInt::getOneBitSet(step, first % step))
              .getZExtValue();
      BitInitialization::apply([pattern](auto word) { return word | pattern; },
                               bits, bits);
    }

    [[nodiscard]] BitInitialization mask() const {
      BitInitialization selected(last + 1);
      markPattern(selected);
      selected.reset(0, first);
      return selected;
    }

    void mark(BitInitialization& bits) const {
      if (step == 1) {
        bits.set(first, last + 1);
      } else if (!useMask()) {
        for (unsigned i = first; i <= last; i += step) {
          bits.set(i);
        }
      } else if (first < step && bits.size() - last <= step) {
        // The pattern covers the whole register. Apply it in place.
        markPattern(bits);
      } else {
        bits |= mask();
      }
    }

    [[nodiscard]] bool initialized(const BitInitialization& bits) const {
      if (step == 1) {
        return bits.find_first_unset_in(first, last + 1) == -1;
      }
      if (useMask()) {
        return bits[first] && mask().subsetOf(bits);
      }
      for (unsigned i = first; i <= last; i += step) {
        if (!bits[i]) {
          return false;
        }
      }
      return true;
    }
  };

  [[nodiscard]] std::optional<IndexRange>
  indexRange(const IndexedWrite& write, const Induction& iv) const {
    if (iv.step == 0) {
      return std::nullopt;
    }
    const auto& [reg, scalar, scale, offset] = write;
    const auto width = static_cast<int64_t>(program.registers[reg].width);
    auto first = DynamicAPInt(iv.lower) * scale + offset;
    auto last = DynamicAPInt(iv.upper) * scale + offset;
    const auto stride = abs(DynamicAPInt(iv.step) * scale);
    if (first < 0 && last < 0) {
      first += width;
      last += width;
    }
    const auto [low, high] = std::minmax(first, last);
    if (low < 0 || high >= width) {
      return std::nullopt;
    }
    return IndexRange{
        .first = static_cast<unsigned>(static_cast<int64_t>(low)),
        .last = static_cast<unsigned>(static_cast<int64_t>(high)),
        .step = first == last
                    ? 1U
                    : static_cast<unsigned>(static_cast<int64_t>(stride)),
    };
  }

  [[nodiscard]] bool
  indexedBitInitialized(const frontend::BitReference& bit) const {
    const auto write = indexedBit(bit);
    if (!write) {
      return false;
    }
    if (init.indexedWrites.contains(*write)) {
      return true;
    }
    const auto& [reg, scalar, scale, offset] = *write;
    const auto range = indexRange(*write, activeInductions.lookup(scalar));
    return range && range->initialized(*init.bits[registerStateSlots_[reg]]);
  }

  void markBitInitialized(const frontend::BitReference& target) {
    if (!target.dynamicIndex) {
      markElementInitialized(registerStateSlots_[target.reg], target.index);
    } else if (const auto write = indexedBit(target)) {
      init.indexedWrites.insert(*write);
    }
  }

  [[nodiscard]] LogicalResult
  analyzeAssignment(SMLoc location, const SyntaxAssignment& assignment,
                    std::vector<StatementId>& destination) {
    const auto* symbol = lookup(assignment.target.identifier);
    if (symbol != nullptr && symbol->kind == SymbolKind::Array) {
      const auto array = symbol->id;
      if (program.arrays[array].readonly) {
        return fail(location,
                    "cannot write through a readonly array reference");
      }
      std::vector<ExpressionId> indices;
      std::optional<ExpressionId> compoundLhs;
      llvm::SaveAndRestore lhsScope(assignmentLhs_);
      if (assignment.compoundLhs && assignment.target.index) {
        MQT_OQ3_TRY_ASSIGN(lhs, analyzeExpression(*assignment.compoundLhs));
        compoundLhs = lhs;
        indices = program.expressions[lhs].indices;
        assignmentLhs_ = std::pair(*assignment.compoundLhs, lhs);
      } else {
        MQT_OQ3_TRY_ASSIGN(selection,
                           analyzeArraySelection(
                               array, assignment.target.index,
                               assignment.target.additionalIndices, location));
        if (llvm::any_of(selection,
                         [](const auto& index) { return !index.isScalar(); })) {
          return analyzeArrayCopy(array, std::move(selection), assignment.value,
                                  location, destination);
        }
        for (const auto& index : selection) {
          indices.push_back(index.offset);
        }
      }
      MQT_OQ3_TRY_ASSIGN(value, analyzeArrayValue(array, assignment.value));
      if (const auto offset = trackedArrayOffset(array, indices)) {
        markElementInitialized(arrayStateSlots_[array], *offset);
      }
      MQT_OQ3_TRY_ASSIGN(
          statement, addStatement(location, ArrayAssignmentStatement{
                                                .array = array,
                                                .indices = std::move(indices),
                                                .value = value,
                                                .compoundLhs = compoundLhs,
                                            }));
      destination.push_back(statement);
      return success();
    }
    if (symbol != nullptr && symbol->kind == SymbolKind::Scalar) {
      if (assignment.target.index || assignment.target.slice) {
        return fail(location, "scalar assignments cannot have an index");
      }
      const auto id = symbol->id;
      const auto width = symbol->type == ScalarType::Angle
                             ? symbol->angleWidth
                             : symbol->integerWidth;
      MQT_OQ3_TRY_ASSIGN(
          value, analyzeElementValue(symbol->type, width, assignment.value));
      recordScalarWrite(id, value);
      ++scalarGenerations[scalarStateSlots_[id]];
      MQT_OQ3_TRY_ASSIGN(
          statement, addStatement(location, ScalarAssignmentStatement{
                                                .scalar = id, .value = value}));
      destination.push_back(statement);
      return success();
    }
    if (symbol == nullptr || symbol->kind != SymbolKind::Register ||
        program.registers[symbol->id].kind != RegisterKind::Bit) {
      return fail(location,
                  "cannot assign to '" + assignment.target.identifier + "'");
    }
    const auto targetReg = static_cast<RegisterId>(symbol->id);
    if ((!assignment.target.index || assignment.target.slice) &&
        !program.registers[targetReg].isScalar) {
      auto width = program.registers[targetReg].width;
      SmallVector<frontend::BitReference, 1> selection;
      if (assignment.target.slice) {
        if (failed(resolveBits(assignment.target, selection,
                               /*collapseWholeRegisterSlice=*/true))) {
          return failure();
        }
        if (!selection.empty()) {
          width = selection.size();
        }
      }
      MQT_OQ3_TRY_ASSIGN(bitVector,
                         analyzeBitVectorExpression(assignment.value, width));
      if (selection.empty()) {
        init.writable(registerStateSlots_[targetReg]).set();
      } else {
        for (const auto& target : selection) {
          markBitInitialized(target);
        }
      }
      MQT_OQ3_TRY_ASSIGN(
          statement,
          addStatement(location, BitVectorAssignmentStatement{
                                     .target = targetReg,
                                     .value = bitVector,
                                     .selection = ArrayRef(selection).vec(),
                                 }));
      destination.push_back(statement);
      return success();
    }
    SmallVector<frontend::BitReference, 1> targets;
    if (failed(resolveBits(assignment.target, targets))) {
      return failure();
    }
    if (targets.size() > 1) {
      return fail(
          location,
          "whole-register bit assignment requires a bit-register value");
    }
    MQT_OQ3_TRY_ASSIGN(condition, analyzeBoolValue(assignment.value));
    markBitInitialized(targets.front());
    MQT_OQ3_TRY_ASSIGN(
        statement,
        addStatement(location, BitAssignmentStatement{.target = targets.front(),
                                                      .value = condition}));
    destination.push_back(statement);
    return success();
  }

  [[nodiscard]] FailureOr<RegisterId>
  bindRegister(SMLoc location, StringRef identifier, uint64_t width,
               bool isScalar, bool isQubit, bool initialized) {
    const auto id = static_cast<RegisterId>(program.registers.size());
    const bool zeroInitialize = !isQubit && program.openQASM2;
    program.registers.push_back({
        .kind = isQubit ? RegisterKind::Qubit : RegisterKind::Bit,
        .name = identifier.str(),
        .width = width,
        .isScalar = isScalar,
        .location = getSourceLocation(location),
        .zeroInitialize = zeroInitialize,
        .isQubitParameter = isQubit && !activeSubroutine_.empty(),
    });
    registerStateSlots_.push_back(init.bits.size());
    init.bits.push_back(std::make_shared<BitInitialization>(
        isQubit ? 0 : width, initialized || zeroInitialize));
    if (failed(declare(location, identifier,
                       {
                           .kind = SymbolKind::Register,
                           .id = id,
                           .constant = std::nullopt,
                       }))) {
      return failure();
    }
    return id;
  }

  [[nodiscard]] LogicalResult analyzeRegisterDeclaration(
      SMLoc location, StringRef identifier,
      const std::optional<SyntaxExpressionId> size,
      const std::optional<SyntaxExpressionId> initializer, const bool output,
      const bool isQubit, std::vector<StatementId>& destination,
      const bool global) {
    if (isQubit && !global) {
      return fail(location, "qubits must be declared at global scope");
    }
    if (!isQubit && output && !global) {
      return fail(location, "outputs must be declared at global scope");
    }
    // Quantum register shapes use signed i64. Bit-register expressions and
    // outputs must also fit in an MLIR integer type.
    MQT_OQ3_TRY_ASSIGN(
        width,
        constantWidth(size, location,
                      isQubit ? "qubit register width" : "bit register width",
                      /*allowEmpty=*/false,
                      isQubit ? std::numeric_limits<int64_t>::max()
                              : IntegerType::kMaxWidth));
    MQT_OQ3_TRY_ASSIGN(id, bindRegister(location, identifier, width, !size,
                                        isQubit, /*initialized=*/false));
    if (!isQubit && global) {
      const ProgramOutput programOutput{
          .kind = OutputKind::BitRegister,
          .symbol = id,
      };
      implicitOutputs.push_back(programOutput);
      if (output || program.openQASM2) {
        explicitOutputs.push_back(programOutput);
      }
    }
    MQT_OQ3_TRY_ASSIGN(statement,
                       addStatement(location, DeclarationStatement{.reg = id}));
    destination.push_back(statement);
    if (!isQubit && initializer) {
      return analyzeAssignment(location,
                               SyntaxAssignment{
                                   .target =
                                       BitReference{
                                           .location = location,
                                           .identifier = identifier,
                                           .index = std::nullopt,
                                       },
                                   .value = *initializer,
                               },
                               destination);
    }
    return success();
  }

  [[nodiscard]] LogicalResult analyzeRegisterDeclaration(
      SMLoc location, const SyntaxQubitDeclaration& declaration,
      std::vector<StatementId>& destination, const bool global) {
    return analyzeRegisterDeclaration(location, declaration.identifier,
                                      declaration.size, std::nullopt, false,
                                      true, destination, global);
  }

  [[nodiscard]] LogicalResult analyzeRegisterDeclaration(
      SMLoc location, const SyntaxBitDeclaration& declaration,
      std::vector<StatementId>& destination, const bool global) {
    return analyzeRegisterDeclaration(location, declaration.identifier,
                                      declaration.size, declaration.initializer,
                                      declaration.output, false, destination,
                                      global);
  }

  [[nodiscard]] LogicalResult
  analyzeSubroutineDefinition(SMLoc location,
                              const SyntaxSubroutineDefinition& declaration) {
    if (program.openQASM2) {
      return fail(location, "OpenQASM 2 does not support subroutines");
    }
    if (lookup(declaration.identifier) != nullptr ||
        customGates.contains(declaration.identifier) ||
        subroutines_.contains(declaration.identifier) ||
        builtinConstant(declaration.identifier) ||
        getMathFunctionKind(declaration.identifier) ||
        lookupGate(declaration.identifier) != nullptr) {
      return fail(location, "subroutine name '" + declaration.identifier +
                                "' is already declared or reserved");
    }
    SubroutineDefinition definition{
        .name = declaration.identifier.str(),
        .location = getSourceLocation(location),
    };
    const SyntaxReturn* finalReturn = nullptr;
    if (!declaration.body.empty()) {
      finalReturn = std::get_if<SyntaxReturn>(
          &syntax.statements[declaration.body.back()].data);
    }
    if (declaration.result && (finalReturn == nullptr || !finalReturn->value)) {
      return fail(location,
                  "value-returning subroutine requires a final return value");
    }
    if (!declaration.result && finalReturn != nullptr && finalReturn->value) {
      return fail(location, "void subroutine cannot return a value");
    }
    auto body = ArrayRef(declaration.body);
    if (finalReturn != nullptr) {
      body = body.drop_back();
    }
    if (declaration.result) {
      MQT_OQ3_TRY_ASSIGN(type,
                         analyzeSubroutineType(*declaration.result, location));
      definition.result = SubroutineResult{
          .type = std::move(type),
          .location = getSourceLocation(
              syntax.statements[declaration.body.back()].location),
      };
    }
    const bool entryReachable = reachable;
    const bool entryActive = activePath;
    enterScope();
    activeSubroutine_ = declaration.identifier;
    auto scopeGuard = llvm::scope_exit([&] {
      activeSubroutine_ = {};
      reachable = entryReachable;
      activePath = entryActive;
      leaveScope();
    });
    definition.parameters.reserve(declaration.parameters.size());
    for (const auto& parameter : declaration.parameters) {
      if (parameter.type.qubit) {
        MQT_OQ3_TRY_ASSIGN(width, constantWidth(parameter.type.width, location,
                                                "qubit parameter width"));
        MQT_OQ3_TRY_ASSIGN(id, bindRegister(location, parameter.identifier,
                                            width, !parameter.type.width,
                                            /*isQubit=*/true,
                                            /*initialized=*/true));
        definition.parameters.push_back(
            {.type = {.qubit = true}, .symbol = id});
        continue;
      }
      MQT_OQ3_TRY_ASSIGN(type, analyzeSubroutineType(parameter.type, location));
      uint32_t symbol = 0;
      if (type.array) {
        symbol = static_cast<ArrayId>(program.arrays.size());
        program.arrays.push_back({
            .type = type.scalar,
            .elementWidth = type.width,
            .shape = type.array->shape,
            .name = parameter.identifier.str(),
            .location = getSourceLocation(location),
            .readonly = type.array->readonly,
        });
        arrayStateSlots_.push_back(init.bits.size());
        init.bits.push_back(std::make_shared<BitInitialization>());
        if (failed(declare(location, parameter.identifier,
                           {
                               .kind = SymbolKind::Array,
                               .type = type.scalar,
                               .id = symbol,
                           }))) {
          return failure();
        }
      } else if (type.bitVector) {
        MQT_OQ3_TRY_ASSIGN(id, bindRegister(location, parameter.identifier,
                                            type.width, type.scalarBit,
                                            /*isQubit=*/false,
                                            /*initialized=*/true));
        symbol = id;
      } else {
        MQT_OQ3_TRY_ASSIGN(
            id, bindScalar(location, parameter.identifier, type.scalar,
                           isInteger(type.scalar) && parameter.type.width
                               ? type.width
                               : 0,
                           /*initialized=*/true));
        symbol = id;
      }
      definition.parameters.push_back(
          {.type = std::move(type), .symbol = symbol});
    }
    if (failed(analyzeBody(body, definition.body, false))) {
      return failure();
    }
    if (definition.result) {
      MQT_OQ3_TRY_ASSIGN(
          value,
          analyzeSubroutineValue(*finalReturn->value, definition.result->type));
      definition.result->value = value;
    }
    // A break or continue can hide a call even in a nested block.
    for (const auto& expression :
         ArrayRef(syntax.expressions)
             .slice(declaration.firstExpression, declaration.expressionCount)) {
      if (expression.kind == Expr::Kind::Call &&
          failed(resolveSubroutine(expression))) {
        return failure();
      }
    }
    subroutines_.try_emplace(declaration.identifier,
                             static_cast<uint32_t>(program.subroutines.size()));
    program.subroutines.push_back(std::move(definition));
    return success();
  }

  [[nodiscard]] FailureOr<SubroutineType>
  analyzeSubroutineType(const SyntaxSubroutineType& syntaxType,
                        SMLoc location) {
    SubroutineType type{
        .bitVector = syntaxType.bitVector,
        .scalarBit = syntaxType.bitVector && !syntaxType.width,
        .scalar = syntaxType.scalar,
    };
    if (syntaxType.readonly) {
      type.array = SubroutineArrayType{.readonly = *syntaxType.readonly};
      if (syntaxType.rank) {
        MQT_OQ3_TRY_ASSIGN(rank,
                           constantWidth(syntaxType.rank, location,
                                         "array reference rank", false, 7));
        type.array->shape.assign(rank, -1);
      } else {
        for (const auto dimension : syntaxType.dimensions) {
          MQT_OQ3_TRY_ASSIGN(extent, constantWidth(dimension, location,
                                                   "array dimension", true,
                                                   ARRAY_ELEMENT_LIMIT));
          type.array->shape.push_back(static_cast<int64_t>(extent));
        }
      }
    }
    if (type.bitVector) {
      MQT_OQ3_TRY_ASSIGN(width, constantWidth(syntaxType.width, location,
                                              "bit parameter width", false,
                                              IntegerType::kMaxWidth));
      type.width = static_cast<unsigned>(width);
    } else if (type.scalar == ScalarType::Bool) {
      if (syntaxType.width) {
        return fail(location, "bool subroutine types do not have a width");
      }
      type.width = 1;
    } else if (isInteger(type.scalar)) {
      MQT_OQ3_TRY_ASSIGN(width, bitVectorCastWidth(syntaxType.width, location));
      type.width = static_cast<unsigned>(width);
    } else if (type.scalar == ScalarType::Float) {
      type.width = 64;
      if (syntaxType.width) {
        MQT_OQ3_TRY_ASSIGN(width, constantWidth(syntaxType.width, location));
        if (width != 64) {
          return fail(location, "float subroutine types require width 64");
        }
      }
    } else if (type.array && type.scalar == ScalarType::Angle) {
      MQT_OQ3_TRY_ASSIGN(width, angleWidth(syntaxType.width, location));
      type.width = width;
    } else {
      return fail(location, "runtime angle subroutine types are not supported");
    }
    return type;
  }

  [[nodiscard]] FailureOr<ArrayCopySource>
  analyzeArrayArgument(SyntaxExpressionId expression,
                       const SubroutineType& type) {
    const auto location = syntax.expressions[expression].location;
    MQT_OQ3_TRY_ASSIGN(
        source, analyzeArraySource(
                    syntax.expressions[expression], location,
                    "array reference argument requires an array or slice"));
    const auto& declaration = program.arrays[source.array];
    const auto shape = selectedShape(source.indices);
    if (declaration.type != type.scalar ||
        (type.scalar != ScalarType::Bool &&
         (declaration.elementWidth == 0 ? 64 : declaration.elementWidth) !=
             type.width) ||
        shape.size() != type.array->shape.size()) {
      return fail(
          location,
          "array argument must match the parameter element type and rank");
    }
    for (const auto [actual, expected] :
         llvm::zip_equal(shape, type.array->shape)) {
      if (expected >= 0 && actual != expected) {
        return fail(location, "array argument must match the parameter shape");
      }
    }
    if (!type.array->readonly && declaration.readonly) {
      return fail(location,
                  "readonly array cannot bind to a mutable parameter");
    }
    if (!typeCheckOnly_ && !isArraySelectionInitialized(source)) {
      return fail(location, "array argument has uninitialized elements");
    }
    return source;
  }

  [[nodiscard]] FailureOr<uint32_t>
  analyzeSubroutineValue(SyntaxExpressionId expression,
                         const SubroutineType& type) {
    if (type.bitVector) {
      if (type.scalarBit) {
        MQT_OQ3_TRY_ASSIGN(
            scalar, analyzeElementValue(ScalarType::Bool, 0, expression));
        return addBitVectorExpression({
            .kind = BitVectorExpressionKind::ScalarCast,
            .width = 1,
            .scalar = scalar,
        });
      }
      return analyzeBitVectorExpression(expression, type.width);
    }
    return analyzeElementValue(
        type.scalar, isInteger(type.scalar) ? type.width : 0, expression);
  }

  [[nodiscard]] bool arrayArgumentsDisjoint(const ArrayCopySource& lhs,
                                            const ArrayCopySource& rhs) const {
    if (lhs.array != rhs.array) {
      return true;
    }
    for (const auto& [left, right] :
         llvm::zip_equal(lhs.indices, rhs.indices)) {
      if (left.size == 0 || right.size == 0) {
        return true;
      }
      if (left.runtime || right.runtime) {
        continue;
      }
      const auto& leftOffset = program.expressions[left.offset];
      const auto& rightOffset = program.expressions[right.offset];
      if (leftOffset.kind != ExpressionKind::Constant ||
          rightOffset.kind != ExpressionKind::Constant) {
        continue;
      }
      const auto* leftConstant = std::get_if<int64_t>(&leftOffset.constant);
      const auto* rightConstant = std::get_if<int64_t>(&rightOffset.constant);
      if (leftConstant == nullptr || rightConstant == nullptr) {
        continue;
      }
      if (areDisjoint(
              {
                  .offset = *leftConstant,
                  .size = left.isScalar() ? 1 : left.size,
                  .stride = left.stride,
              },
              {
                  .offset = *rightConstant,
                  .size = right.isScalar() ? 1 : right.size,
                  .stride = right.stride,
              })) {
        return true;
      }
    }
    return false;
  }

  /// Check register identity without expanding registers into qubits.
  [[nodiscard]] LogicalResult
  analyzeQuantumArguments(const SyntaxExpression& expression,
                          const SubroutineDefinition& definition,
                          SubroutineCall& call) {
    llvm::SmallDenseSet<RegisterId> registers;
    SmallVector<QubitReference> scalars;
    for (const auto [argument, parameter] :
         llvm::zip_equal(expression.operands, definition.parameters)) {
      const auto& actual = syntax.expressions[argument];
      const auto& expected = program.registers[parameter.symbol];
      const auto* symbol = lookup(actual.identifier);
      const bool namedRegister =
          symbol != nullptr && symbol->kind == SymbolKind::Register &&
          program.registers[symbol->id].kind == RegisterKind::Qubit &&
          !program.registers[symbol->id].isScalar;
      if (!expected.isScalar) {
        if (actual.kind == Expr::Kind::Identifier && symbol == nullptr) {
          return fail(actual.location,
                      "unknown qubit register '" + actual.identifier + "'");
        }
        if (actual.kind != Expr::Kind::Identifier || !namedRegister) {
          return fail(actual.location,
                      "expected a whole qubit register argument");
        }
        if (program.registers[symbol->id].width != expected.width) {
          return fail(actual.location,
                      "qubit register argument has the wrong width");
        }
        if (!registers.insert(symbol->id).second) {
          return fail(actual.location, "duplicate qubit register argument");
        }
        call.arguments.emplace_back(QubitReference{.symbol = symbol->id});
        continue;
      }
      Operand operand{
          .location = actual.location,
          .identifier = actual.identifier,
      };
      if (actual.kind == Expr::Kind::HardwareQubit) {
        operand.hardwareQubit = actual.integer;
      } else if (actual.kind == Expr::Kind::Index && actual.operands.empty()) {
        operand.index = actual.lhs;
      } else if (actual.kind != Expr::Kind::Identifier || namedRegister) {
        return fail(actual.location, "expected a scalar qubit argument");
      }
      const auto first = scalars.size();
      if (failed(resolveQubitOperand(operand, scalars))) {
        return failure();
      }
      if (scalars.size() != first + 1) {
        return fail(actual.location, "expected a scalar qubit argument");
      }
      call.arguments.emplace_back(scalars.back());
    }
    size_t comparisons = 0;
    if (!gateOperandsAreDistinct(scalars, comparisons) ||
        llvm::any_of(scalars, [&](const QubitReference& qubit) {
          return qubit.kind == QubitReferenceKind::Register &&
                 registers.contains(qubit.symbol);
        })) {
      return fail(expression.location,
                  "quantum arguments must be provably disjoint");
    }
    return success();
  }

  [[nodiscard]] FailureOr<uint32_t>
  resolveSubroutine(const SyntaxExpression& expression) {
    if (expression.identifier == activeSubroutine_) {
      return fail(expression.location,
                  "recursive subroutine calls are not supported");
    }
    const auto found = subroutines_.find(expression.identifier);
    if (found == subroutines_.end()) {
      return fail(expression.location, "unknown subroutine '" +
                                           expression.identifier +
                                           "'; definitions must precede calls");
    }
    return found->second;
  }

  [[nodiscard]] FailureOr<SubroutineCallId>
  analyzeSubroutineCall(const SyntaxExpression& expression) {
    if (lookup(expression.identifier) != nullptr) {
      return fail(expression.location, "identifier '" + expression.identifier +
                                           "' is not a subroutine");
    }
    MQT_OQ3_TRY_ASSIGN(callee, resolveSubroutine(expression));
    const auto& definition = program.subroutines[callee];
    if (expression.operands.size() != definition.parameters.size()) {
      return fail(expression.location,
                  "subroutine argument count does not match its definition");
    }
    SubroutineCall call{
        .callee = callee,
        .location = getSourceLocation(expression.location),
    };
    call.arguments.reserve(expression.operands.size());
    if (!definition.parameters.empty() &&
        definition.parameters.front().type.qubit) {
      if (failed(analyzeQuantumArguments(expression, definition, call))) {
        return failure();
      }
    } else {
      for (const auto [argument, parameter] :
           llvm::zip_equal(expression.operands, definition.parameters)) {
        if (!parameter.type.array) {
          MQT_OQ3_TRY_ASSIGN(value,
                             analyzeSubroutineValue(argument, parameter.type));
          call.arguments.emplace_back(value);
          continue;
        }
        MQT_OQ3_TRY_ASSIGN(source,
                           analyzeArrayArgument(argument, parameter.type));
        for (const auto [index, previous] : llvm::enumerate(call.arguments)) {
          if (const auto* other = std::get_if<ArrayCopySource>(&previous);
              other != nullptr &&
              (!parameter.type.array->readonly ||
               !definition.parameters[index].type.array->readonly) &&
              !arrayArgumentsDisjoint(source, *other)) {
            return fail(expression.location,
                        "mutable array arguments must be provably disjoint "
                        "from other array arguments");
          }
        }
        call.arguments.emplace_back(std::move(source));
      }
    }
    const auto id = static_cast<SubroutineCallId>(program.calls.size());
    program.calls.push_back(std::move(call));
    return id;
  }

  [[nodiscard]] LogicalResult
  analyzeGateDefinition(SMLoc location,
                        const SyntaxGateDefinition& declaration) {
    if (declaration.opaque && !program.openQASM2) {
      return fail(location, "opaque declarations require OpenQASM 2");
    }
    if (customGates.contains(declaration.identifier) ||
        subroutines_.contains(declaration.identifier) ||
        lookup(declaration.identifier) != nullptr) {
      return fail(location,
                  "gate '" + declaration.identifier + "' is already declared");
    }
    if (const auto* catalog = lookupGate(declaration.identifier);
        catalog != nullptr &&
        (declaration.opaque ? isGateDeclared(*catalog)
                            : isGateAvailable(*catalog))) {
      // OpenQASM 2 programs often repeat standard library gate definitions
      // (e.g. `gate sx`). Prefer the standard-library entry and skip the
      // duplicate body to avoid later inlining overhead.
      if (program.openQASM2 && !declaration.opaque) {
        return success();
      }
      // MQT-compatible OpenQASM 3 may carry portable definitions for gates
      // that the compatibility catalog lowers directly. Prefer the native
      // lowering when the declaration has the catalog signature. Strict mode
      // does not make compatibility entries available and analyzes the body as
      // an ordinary custom gate.
      if (!declaration.opaque &&
          catalog->availability == GateAvailability::Compatibility) {
        if (declaration.parameters.size() != catalog->parameterCount ||
            declaration.qubits.size() != catalog->qubitCount()) {
          return fail(location,
                      "gate '" + declaration.identifier +
                          "' does not match its compatibility signature");
        }
        return success();
      }
      // Implicit compatibility availability does not declare a library gate.
      if (isGateDeclared(*catalog)) {
        return fail(location, "gate '" + declaration.identifier +
                                  "' is already declared");
      }
    }
    customGates[declaration.identifier] =
        static_cast<GateId>(program.gates.size());
    GateDefinition definition{
        .opaque = declaration.opaque,
        .name = declaration.identifier.str(),
        .parameterCount = declaration.parameters.size(),
        .qubitCount = declaration.qubits.size(),
        .body = {},
        .location = getSourceLocation(location),
    };
    enterScope();
    auto scopeGuard = llvm::scope_exit([&] { leaveScope(); });
    for (const auto [index, parameter] :
         llvm::enumerate(declaration.parameters)) {
      if (failed(declare(location, parameter,
                         {
                             .kind = SymbolKind::GateParameter,
                             .type = program.openQASM2 ? ScalarType::Float
                                                       : ScalarType::Angle,
                             .id = static_cast<uint32_t>(index),
                             .constant = std::nullopt,
                         }))) {
        return failure();
      }
    }
    for (const auto [index, qubit] : llvm::enumerate(declaration.qubits)) {
      if (failed(declare(location, qubit,
                         {
                             .kind = SymbolKind::GateQubit,
                             .id = static_cast<uint32_t>(index),
                             .constant = std::nullopt,
                         }))) {
        return failure();
      }
    }
    activeGate_ = declaration.identifier;
    const auto bodyResult =
        analyzeBody(declaration.body, definition.body, /*global=*/false);
    activeGate_ = {};
    if (failed(bodyResult)) {
      return failure();
    }
    program.gates.push_back(std::move(definition));
    return success();
  }

  [[nodiscard]] FailureOr<StatementId>
  analyzeMeasurement(SMLoc location, const SyntaxMeasurement& measurement) {
    SmallVector<QubitReference, 1> qubits;
    if (failed(resolveQubitOperand(measurement.source, qubits))) {
      return failure();
    }
    if (!measurement.target) {
      return addStatement(location, MeasurementStatement{
                                        .targets = {},
                                        .qubits = ArrayRef(qubits).vec(),
                                    });
    }
    const auto* destination = lookup(measurement.target->identifier);
    if (destination != nullptr && destination->kind == SymbolKind::Scalar) {
      if (destination->type == ScalarType::Bool) {
        return fail(
            location,
            "measurement results have type 'bit' and cannot be assigned to "
            "'bool' without an explicit cast");
      }
      return fail(location,
                  "measurement assignment requires a bit-register destination");
    }
    SmallVector<frontend::BitReference, 1> targets;
    if (failed(resolveBits(*measurement.target, targets))) {
      return failure();
    }
    if (targets.size() != qubits.size()) {
      return fail(
          location,
          "measurement target and qubit operand must have the same width");
    }
    for (const auto& target : targets) {
      markBitInitialized(target);
    }
    return addStatement(location, MeasurementStatement{
                                      .targets = ArrayRef(targets).vec(),
                                      .qubits = ArrayRef(qubits).vec(),
                                  });
  }

  [[nodiscard]] FailureOr<StatementId> analyzeReset(SMLoc location,
                                                    const SyntaxReset& reset) {
    SmallVector<QubitReference, 1> qubits;
    if (failed(resolveQubitOperand(reset.operand, qubits))) {
      return failure();
    }
    return addStatement(location,
                        ResetStatement{.qubits = ArrayRef(qubits).vec()});
  }

  [[nodiscard]] FailureOr<StatementId>
  analyzeBarrier(SMLoc location, const SyntaxBarrier& barrier) {
    std::vector<QubitReference> qubits;
    if (barrier.operands.empty()) {
      const bool inSubroutine = !activeSubroutine_.empty();
      for (const auto [registerId, declaration] :
           llvm::enumerate(program.registers)) {
        if (declaration.kind != RegisterKind::Qubit ||
            declaration.isQubitParameter != inSubroutine ||
            registerStateSlots_[registerId] ==
                std::numeric_limits<size_t>::max()) {
          continue;
        }
        if (failed(checkRegisterExpansion(qubits.size() + declaration.width,
                                          location))) {
          return failure();
        }
        for (uint64_t index = 0; index < declaration.width; ++index) {
          qubits.push_back({
              .kind = QubitReferenceKind::Register,
              .symbol = static_cast<RegisterId>(registerId),
              .index = index,
              .provenIndex = std::nullopt,
          });
        }
      }
      if (!inSubroutine) {
        if (failed(checkRegisterExpansion(qubits.size() + hardwareQubits.size(),
                                          location))) {
          return failure();
        }
        for (const auto index : hardwareQubits) {
          qubits.push_back({
              .kind = QubitReferenceKind::Hardware,
              .index = index,
              .provenIndex = std::nullopt,
          });
        }
      }
    }
    for (const auto& operand : barrier.operands) {
      SmallVector<QubitReference, 1> selection;
      if (failed(resolveQubitOperand(operand, selection))) {
        return failure();
      }
      if (failed(checkRegisterExpansion(qubits.size() + selection.size(),
                                        location))) {
        return failure();
      }
      qubits.insert(qubits.end(), selection.begin(), selection.end());
    }

    if (barrier.operands.size() > 1) {
      llvm::DenseSet<std::pair<RegisterId, uint64_t>> staticRegisterQubits;
      llvm::DenseSet<std::pair<RegisterId, ExpressionId>> provenRegisterQubits;
      llvm::DenseSet<uint32_t> gateArguments;
      llvm::DenseSet<uint64_t> hardwareQubitOperands;
      llvm::DenseMap<RegisterId, size_t> staticRegisterQubitCounts;

      for (const auto& qubit : qubits) {
        bool inserted = false;
        switch (qubit.kind) {
        case QubitReferenceKind::Register:
          if (qubit.provenIndex) {
            inserted =
                provenRegisterQubits.insert({qubit.symbol, *qubit.provenIndex})
                    .second;
          } else {
            inserted =
                staticRegisterQubits.insert({qubit.symbol, qubit.index}).second;
            if (inserted) {
              ++staticRegisterQubitCounts[qubit.symbol];
            }
          }
          break;
        case QubitReferenceKind::GateArgument:
          inserted = gateArguments.insert(qubit.symbol).second;
          break;
        case QubitReferenceKind::Hardware:
          inserted = hardwareQubitOperands.insert(qubit.index).second;
          break;
        }
        if (!inserted) {
          return fail(
              location,
              "barrier operands must not reference the same qubit more than "
              "once");
        }
      }

      for (const auto& provenRegisterQubit : provenRegisterQubits) {
        const auto reg = provenRegisterQubit.first;
        if (staticRegisterQubitCounts.lookup(reg) ==
            program.registers.at(reg).width) {
          return fail(
              location,
              "barrier operands must not reference the same qubit more than "
              "once");
        }
      }

      if (!provenRegisterQubits.empty()) {
        size_t affineComparisons = 0;
        if (!affineOperandsAreDistinct(qubits, affineComparisons)) {
          return fail(location, "cannot prove that barrier operands "
                                "reference distinct qubits");
        }
      }
    }

    return addStatement(location,
                        BarrierStatement{.qubits = std::move(qubits)});
  }

  [[nodiscard]] FailureOr<StatementId> analyzeIf(SMLoc location,
                                                 const SyntaxIf& conditional) {
    MQT_OQ3_TRY_ASSIGN(condition, analyzeCondition(conditional.condition));
    IfStatement result{
        .condition = condition,
        .thenStatements = {},
        .elseStatements = {},
    };
    auto knownCondition = constantCondition(condition);
    // An exported range guard can be true for every outer iteration.
    const auto& test = program.conditions[condition];
    if (!activeInductions.empty() && test.kind == ConditionKind::Comparison &&
        test.comparison == ComparisonKind::Less) {
      const auto lhs = buildAffineForm(test.comparisonLhs);
      const auto rhs = buildAffineForm(test.comparisonRhs);
      if (lhs && rhs &&
          provesBound(addAffineForms(*rhs, negateAffineForm(*lhs)), Bound::LB,
                      1)) {
        knownCondition = true;
      }
    }
    const bool entryReachable = reachable;
    const bool entryActive = activePath;
    activePath = entryActive && (!knownCondition || *knownCondition);
    reachable = entryReachable;
    const auto before = snapshot();
    enterScope();
    const auto thenResult =
        analyzeBody(conditional.thenStatements, result.thenStatements,
                    /*global=*/false);
    leaveScope();
    if (failed(thenResult)) {
      return failure();
    }
    const bool thenReachable =
        reachable && (!knownCondition || *knownCondition);
    const auto afterThen = snapshot();
    restore(before);
    activePath = entryActive && (!knownCondition || !*knownCondition);
    reachable = entryReachable;
    enterScope();
    const auto elseResult =
        analyzeBody(conditional.elseStatements, result.elseStatements,
                    /*global=*/false);
    leaveScope();
    if (failed(elseResult)) {
      return failure();
    }
    const bool elseReachable =
        reachable && (!knownCondition || !*knownCondition);
    activePath = entryActive;
    reachable = thenReachable || elseReachable;

    if (knownCondition ? *knownCondition : thenReachable && !elseReachable) {
      restore(afterThen);
    } else if (!knownCondition && thenReachable == elseReachable) {
      joinFlow(afterThen, before.scalarGenerations);
    }
    return addStatement(location, std::move(result));
  }

  [[nodiscard]] FailureOr<StatementId> analyzeFor(SMLoc location,
                                                  const SyntaxFor& loop) {
    const auto type = loop.type;
    unsigned integerWidth = 0;
    unsigned angleBits = 0;
    if (isInteger(type) && loop.width) {
      MQT_OQ3_TRY_ASSIGN(width, bitVectorCastWidth(loop.width, location));
      integerWidth = static_cast<unsigned>(width);
    } else if (type == ScalarType::Angle) {
      MQT_OQ3_TRY_ASSIGN(width, angleWidth(loop.width, location));
      angleBits = width;
    } else if (type == ScalarType::Float && loop.width) {
      MQT_OQ3_TRY_ASSIGN(width,
                         constantWidth(loop.width, location, "float width"));
      if (width != 64) {
        return fail(location, "only float[64] is supported");
      }
    }
    ForStatement result;
    std::optional<AffineForm> startForm, stopForm;
    std::optional<bool> nonempty;
    Induction induction;
    if (loop.iterable) {
      if (!activeGate_.empty()) {
        return fail(location, "gate definitions cannot capture arrays");
      }
      MQT_OQ3_TRY_ASSIGN(
          source,
          analyzeArraySource(
              syntax.expressions[*loop.iterable], location,
              "for-loop iterable must be a one-dimensional array or slice"));
      const auto rank = llvm::count_if(
          source.indices, [](const auto& index) { return !index.isScalar(); });
      if (rank != 1) {
        return fail(
            location,
            "for-loop iterable must be a one-dimensional array or slice");
      }
      for (const auto& index : source.indices) {
        if (!index.isScalar() && index.size >= 0) {
          nonempty = index.size != 0;
        }
      }
      const auto& declaration = program.arrays[source.array];
      if (!canImplicitlyConvert(declaration.type, type) ||
          (type == ScalarType::Angle &&
           (declaration.type != ScalarType::Angle ||
            declaration.elementWidth > angleBits))) {
        return fail(
            location,
            "array elements cannot be converted to the loop variable type");
      }
      if (!isArraySelectionInitialized(source)) {
        return fail(location, "for-loop iterable has uninitialized elements");
      }
      result.iterable = std::move(source);
    } else {
      if (!isInteger(type) || loop.width) {
        return fail(location,
                    "for-loop ranges require an unsized int or uint variable");
      }
      MQT_OQ3_TRY_ASSIGN(start, analyzeExpression(loop.start));
      MQT_OQ3_TRY_ASSIGN(step, analyzeExpression(loop.step));
      MQT_OQ3_TRY_ASSIGN(stop, analyzeExpression(loop.stop));
      result.start = start;
      result.step = step;
      result.stop = stop;
      for (auto* expression : {&result.start, &result.step, &result.stop}) {
        if (!isInteger(program.expressions[*expression].type)) {
          return fail(location, "for-loop ranges require integer expressions");
        }
        MQT_OQ3_TRY_ASSIGN(promoted,
                           promoteIntegerExpression(*expression, location));
        *expression = promoted;
      }
      const auto& first = program.expressions[result.start];
      const auto& last = program.expressions[result.stop];
      const bool unsignedEndpoints =
          first.type == ScalarType::Uint || last.type == ScalarType::Uint;
      const auto rangeForm = [&](ExpressionId id) -> std::optional<AffineForm> {
        const auto& expr = program.expressions[id];
        return expr.kind == ExpressionKind::Constant ? integerForm(expr)
                                                     : buildAffineForm(id);
      };
      startForm = rangeForm(result.start);
      const auto stepForm = rangeForm(result.step);
      stopForm = rangeForm(result.stop);
      const bool affineEndpoints =
          startForm && stopForm &&
          (!unsignedEndpoints || (provesBound(*startForm, Bound::LB, 0) &&
                                  provesBound(*stopForm, Bound::LB, 0)));
      // Preserve mixed endpoint promotion when folding scalar aliases.
      const auto constant =
          [&](ExpressionId& id, const std::optional<AffineForm>& form,
              bool promoteUnsigned = false) -> std::optional<DynamicAPInt> {
        if (program.expressions[id].kind != ExpressionKind::Constant) {
          if (!affineEndpoints || !form || !isAffineConstant(*form)) {
            return std::nullopt;
          }
          id = addConstant({
              .type = ScalarType::Int,
              .value = static_cast<int64_t>(form->constant),
          });
        }
        if (form && (!promoteUnsigned || form->constant >= 0)) {
          return form->constant;
        }
        // Zero-extend unsigned values outside the signed affine model.
        return DynamicAPInt(
            APInt(65, unsignedBits(scalarConstant(program.expressions[id]))));
      };
      const auto begin = constant(result.start, startForm, unsignedEndpoints);
      const auto end = constant(result.stop, stopForm, unsignedEndpoints);
      const auto delta = constant(result.step, stepForm);
      if (stepForm && isAffineConstant(*stepForm) && stepForm->constant == 0) {
        return fail(location, "for-loop range step must not be zero");
      }
      if (begin && end && delta) {
        nonempty = *delta > 0 ? *begin <= *end : *begin >= *end;
        const auto count =
            *nonempty ? (*end - *begin) / *delta + 1 : DynamicAPInt(0);
        if (count <= AFFINE_MAX) {
          result.tripCount = static_cast<int64_t>(count);
        }
        if (*nonempty && affineEndpoints && stepForm) {
          const auto offset = (count - 1) * *delta;
          const auto visited = *begin + offset;
          induction.lower = static_cast<int64_t>(std::min(*begin, visited));
          induction.upper = static_cast<int64_t>(std::max(*begin, visited));
          if (type == ScalarType::Int || induction.lower >= 0) {
            induction.step = static_cast<int64_t>(*delta);
            result.provenRange =
                *delta < 0 && result.tripCount && offset >= AFFINE_MIN;
          }
        }
      }
      if (affineEndpoints && delta && *delta > 0 && stepForm &&
          provesBound(*stopForm, Bound::UB,
                      AFFINE_MAX - static_cast<int64_t>(*delta))) {
        result.provenRange = true;
        if (!nonempty) {
          result.start = *expandAffineScalarValues(result.start);
          result.stop = *expandAffineScalarValues(result.stop);
          const auto distance =
              addAffineForms(*stopForm, negateAffineForm(*startForm));
          if (provesBound(distance, Bound::LB, 0)) {
            nonempty = true;
          }
        }
      }
    }

    const auto before = nonempty == true
                            ? FlowState{.scalarGenerations = scalarGenerations}
                            : snapshot();
    enterScope();
    const auto bound = bindScalar(
        location, loop.inductionVariable, type, integerWidth,
        /*initialized=*/true,
        activeGate_.empty() ? SymbolKind::Scalar : SymbolKind::GateLocalScalar,
        angleBits);
    if (failed(bound)) {
      leaveScope();
      return failure();
    }
    const auto scalar = *bound;
    result.inductionVariable = scalar;
    const auto outerBounds = dependentBounds.size();
    const auto outerLoopVariantScalars = loopVariantScalars;
    llvm::DenseSet<StringRef> blockLocalScalars;
    collectLoopMutations(loop.body, loopVariantScalars, blockLocalScalars);
    if (result.provenRange) {
      induction.dimension = activeInductions.size();
      if (induction.step == 0) {
        auto lower = negateAffineForm(*startForm);
        lower.coefficients.emplace_back(1);
        stopForm->coefficients.emplace_back(-1);
        dependentBounds.push_back(std::move(lower));
        dependentBounds.push_back(std::move(*stopForm));
      }
    }
    activeInductions.try_emplace(scalar, induction);
    const auto indicesBefore = dynamicQubitIndices_;
    const bool entryReachable = reachable;
    loopExits.push_back({.scope = scopes.size() - 1, .isWhile = false});
    const auto bodyResult =
        analyzeBody(loop.body, result.body, /*global=*/false);
    result.indexesQubits = dynamicQubitIndices_ != indicesBefore;
    const bool fallsThrough = reachable;
    auto exits = loopExits.pop_back_val();
    reachable = entryReachable;
    activeInductions.erase(scalar);
    dependentBounds.truncate(outerBounds);
    loopVariantScalars = outerLoopVariantScalars;
    leaveScope();
    if (failed(bodyResult)) {
      return failure();
    }
    if (nonempty == false) {
      restore(before);
      return addStatement(location, std::move(result));
    }
    forgetLoopAssignments(before.scalarGenerations, exits);
    if (!nonempty) {
      init.intersect(before.init);
    } else {
      if (exits.common) {
        if (fallsThrough) {
          init.intersect(*exits.common);
        } else {
          init = std::move(*exits.common);
        }
      }
      init.indexedWrites.remove_if([&](const IndexedWrite& write) {
        const auto& [reg, index, scale, offset] = write;
        const auto slot = registerStateSlots_[reg];
        if (slot >= init.bits.size()) {
          return true; // Local to the loop.
        }
        if (index != scalar) {
          return false;
        }
        // A break can skip later iterations even if it follows a write.
        if (!exits.hasBreak) {
          if (const auto range = indexRange(write, induction)) {
            range->mark(init.writable(slot));
          }
        }
        return true;
      });
    }
    return addStatement(location, std::move(result));
  }

  [[nodiscard]] FailureOr<StatementId> analyzeWhile(SMLoc location,
                                                    const SyntaxWhile& loop) {
    MQT_OQ3_TRY_ASSIGN(condition, analyzeCondition(loop.condition));
    WhileStatement result{
        .condition = condition,
        .body = {},
    };
    const auto before = snapshot();
    enterScope();
    const auto outerLoopVariantScalars = loopVariantScalars;
    llvm::DenseSet<StringRef> blockLocalScalars;
    collectLoopMutations(loop.body, loopVariantScalars, blockLocalScalars);
    const bool entryReachable = reachable;
    loopExits.push_back({.scope = scopes.size() - 1, .isWhile = true});
    const auto bodyResult =
        analyzeBody(loop.body, result.body, /*global=*/false);
    auto exits = loopExits.pop_back_val();
    reachable = entryReachable;
    loopVariantScalars = outerLoopVariantScalars;
    leaveScope();
    if (failed(bodyResult)) {
      return failure();
    }
    forgetLoopAssignments(before.scalarGenerations, exits);
    if (constantCondition(condition) == true && exits.common) {
      init = std::move(*exits.common);
    } else {
      init.intersect(before.init);
    }
    return addStatement(location, std::move(result));
  }

  [[nodiscard]] FailureOr<StatementId>
  analyzeSwitch(SMLoc location, const SyntaxSwitch& switchSyntax) {
    MQT_OQ3_TRY_ASSIGN(control, analyzeExpression(switchSyntax.control));
    SwitchStatement result{
        .control = control,
        .cases = {},
        .defaultStatements = {},
    };
    const bool entryReachable = reachable;
    if (!isInteger(program.expressions[result.control].type)) {
      return fail(location, "switch control expression must have integer type");
    }

    llvm::SmallDenseSet<int64_t> labels;
    const auto before = snapshot();
    std::optional<FlowState> merged;
    const auto analyzeBranch =
        [&](const ArrayRef<SyntaxStatementId> syntaxStatements,
            std::vector<StatementId>& statements) -> LogicalResult {
      restore(before);
      reachable = entryReachable;
      enterScope();
      const auto branchResult =
          analyzeBody(syntaxStatements, statements, /*global=*/false);
      leaveScope();
      if (failed(branchResult)) {
        return failure();
      }
      if (!reachable) {
        return success();
      }
      if (merged) {
        joinFlow(*merged, before.scalarGenerations);
      }
      merged = snapshot();
      return success();
    };

    result.cases.reserve(switchSyntax.cases.size());
    for (const auto& syntaxCase : switchSyntax.cases) {
      SwitchCase switchCase;
      switchCase.labels.reserve(syntaxCase.labels.size());
      for (const auto labelExpression : syntaxCase.labels) {
        MQT_OQ3_TRY_ASSIGN(
            label,
            requireConstant(
                labelExpression, syntax.expressions[labelExpression].location,
                "switch case labels must be constant integer expressions"));
        if (!isInteger(label.type)) {
          return fail(syntax.expressions[labelExpression].location,
                      "switch case labels must have integer type");
        }
        if (label.type == ScalarType::Uint &&
            std::get<uint64_t>(label.value) >
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          return fail(syntax.expressions[labelExpression].location,
                      "switch case label does not fit in signed i64");
        }
        const auto value = asSigned(label);
        assert(value.has_value() && "label range checked above");
        if (!labels.insert(*value).second) {
          return fail(syntax.expressions[labelExpression].location,
                      "duplicate switch case label");
        }
        switchCase.labels.push_back(*value);
      }
      if (failed(analyzeBranch(syntaxCase.body, switchCase.body))) {
        return failure();
      }
      result.cases.push_back(std::move(switchCase));
    }
    if (failed(analyzeBranch(switchSyntax.defaultStatements,
                             result.defaultStatements))) {
      return failure();
    }

    reachable = merged.has_value();
    if (merged) {
      restore(*merged);
    }
    return addStatement(location, std::move(result));
  }

  [[nodiscard]] static ComparisonKind comparisonKind(const Expr::Kind kind) {
    switch (kind) {
    case Expr::Kind::Equal:
      return ComparisonKind::Equal;
    case Expr::Kind::NotEqual:
      return ComparisonKind::NotEqual;
    case Expr::Kind::Less:
      return ComparisonKind::Less;
    case Expr::Kind::LessEqual:
      return ComparisonKind::LessEqual;
    case Expr::Kind::Greater:
      return ComparisonKind::Greater;
    case Expr::Kind::GreaterEqual:
      return ComparisonKind::GreaterEqual;
    default:
      llvm_unreachable("not a comparison expression");
    }
  }

  [[nodiscard]] static ComparisonKind
  swapComparison(const ComparisonKind comparison) {
    switch (comparison) {
    case ComparisonKind::Equal:
    case ComparisonKind::NotEqual:
      return comparison;
    case ComparisonKind::Less:
      return ComparisonKind::Greater;
    case ComparisonKind::LessEqual:
      return ComparisonKind::GreaterEqual;
    case ComparisonKind::Greater:
      return ComparisonKind::Less;
    case ComparisonKind::GreaterEqual:
      return ComparisonKind::LessEqual;
    }
    llvm_unreachable("unknown comparison");
  }

  /// Analyze a condition; `logicalOperator` is the `!`, `&&` or `||` whose
  /// operand it is, which reports a non-bool scalar operand.
  [[nodiscard]] FailureOr<ConditionId>
  analyzeCondition(const SyntaxExpressionId syntaxId,
                   const SyntaxExpression* logicalOperator = nullptr) {
    const auto& condition = syntax.expressions[syntaxId];
    const auto nonBool = [&](SMLoc location, const Twine& message) {
      if (logicalOperator != nullptr) {
        return fail(logicalOperator->location,
                    logicalOperandError(logicalOperator->kind));
      }
      return fail(location, message);
    };
    ConditionExpression typed{};
    MQT_OQ3_TRY_ASSIGN(constant, constantValue(syntaxId));
    if (constant) {
      if (constant->type != ScalarType::Bool) {
        return nonBool(condition.location, "condition must have bool type");
      }
      typed.kind = ConditionKind::Literal;
      typed.literal = std::get<bool>(constant->value);
      return addCondition(typed);
    }
    switch (condition.kind) {
    case Expr::Kind::BitAnd:
    case Expr::Kind::BitOr:
    case Expr::Kind::BitXor:
    case Expr::Kind::BitNot:
    case Expr::Kind::Call: {
      MQT_OQ3_TRY_ASSIGN(value, analyzeExpression(syntaxId));
      if (program.expressions[value].type != ScalarType::Bool) {
        return nonBool(condition.location, "condition must have bool type");
      }
      typed.kind = ConditionKind::Comparison;
      typed.comparisonLhs = value;
      typed.comparisonRhs =
          addConstant({.type = ScalarType::Bool, .value = false});
      typed.comparison = ComparisonKind::NotEqual;
      break;
    }
    case Expr::Kind::BoolCast:
      if (condition.lhs) {
        return fail(condition.location, "bool casts do not have a width");
      }
      return analyzeBoolValue(*condition.rhs);
    case Expr::Kind::BitString:
    case Expr::Kind::BitCast:
      return fail(condition.location,
                  "bit registers require an explicit comparison");
    case Expr::Kind::Identifier:
    case Expr::Kind::Index: {
      const auto* symbol = lookup(condition.identifier);
      if (condition.kind == Expr::Kind::Identifier) {
        if (symbol == nullptr) {
          return fail(condition.location, "unknown condition identifier '" +
                                              condition.identifier + "'");
        }
        if (symbol->kind == SymbolKind::Scalar &&
            symbol->type == ScalarType::Bool) {
          if (!typeCheckOnly_ && !init.scalars[scalarStateSlots_[symbol->id]]) {
            return fail(condition.location, "scalar '" + condition.identifier +
                                                "' is uninitialized");
          }
          typed.kind = ConditionKind::Scalar;
          typed.scalar = symbol->id;
          break;
        }
        if (symbol->kind != SymbolKind::Register ||
            program.registers[symbol->id].kind != RegisterKind::Bit) {
          const auto message = ("identifier '" + condition.identifier +
                                "' is not bool or a classical bit")
                                   .str();
          return symbol->kind == SymbolKind::Scalar
                     ? nonBool(condition.location, message)
                     : fail(condition.location, message);
        }
      } else if (symbol != nullptr && symbol->kind == SymbolKind::Array) {
        if (symbol->type != ScalarType::Bool) {
          return nonBool(condition.location, "condition must have bool type");
        }
        MQT_OQ3_TRY_ASSIGN(value, analyzeArrayLoad(symbol->id, condition));
        typed.kind = ConditionKind::Comparison;
        typed.comparisonLhs = value;
        typed.comparisonRhs =
            addConstant({.type = ScalarType::Bool, .value = true});
        break;
      }
      SmallVector<frontend::BitReference, 1> bits;
      if (failed(resolveBits(
              {
                  .location = condition.location,
                  .identifier = condition.identifier,
                  .index = condition.lhs,
                  .additionalIndices = condition.operands,
              },
              bits))) {
        return failure();
      }
      if (bits.size() != 1) {
        return fail(condition.location,
                    "condition must select exactly one classical bit");
      }
      if (failed(ensureBitInitialized(bits.front(), condition.location))) {
        return failure();
      }
      typed.kind = ConditionKind::Bit;
      typed.bit = bits.front();
      break;
    }
    case Expr::Kind::Not: {
      MQT_OQ3_TRY_ASSIGN(lhs, analyzeCondition(*condition.lhs, &condition));
      if (auto literal = constantCondition(lhs)) {
        typed.kind = ConditionKind::Literal;
        typed.literal = !*literal;
      } else {
        typed.kind = ConditionKind::Not;
        typed.lhs = lhs;
      }
      break;
    }
    case Expr::Kind::And:
    case Expr::Kind::Or: {
      typed.kind = condition.kind == Expr::Kind::And ? ConditionKind::And
                                                     : ConditionKind::Or;
      MQT_OQ3_TRY_ASSIGN(lhs, analyzeCondition(*condition.lhs, &condition));
      const auto left = constantCondition(lhs);
      const bool skipped = left == (condition.kind == Expr::Kind::Or);
      const llvm::SaveAndRestore typeCheckOnly(typeCheckOnly_,
                                               typeCheckOnly_ || skipped);
      MQT_OQ3_TRY_ASSIGN(rhs, analyzeCondition(*condition.rhs, &condition));
      if (left) {
        return skipped ? lhs : rhs;
      }
      typed.rhs = rhs;
      typed.lhs = lhs;
      break;
    }
    case Expr::Kind::Equal:
    case Expr::Kind::NotEqual:
    case Expr::Kind::Less:
    case Expr::Kind::LessEqual:
    case Expr::Kind::Greater:
    case Expr::Kind::GreaterEqual: {
      typed.comparison = comparisonKind(condition.kind);
      for (const bool swapped : {false, true}) {
        const auto& operand =
            syntax.expressions[swapped ? *condition.rhs : *condition.lhs];
        if (operand.kind != Expr::Kind::Identifier) {
          continue;
        }
        const auto* symbol = lookup(operand.identifier);
        if (symbol == nullptr || symbol->kind != SymbolKind::Register ||
            program.registers[symbol->id].kind != RegisterKind::Bit) {
          continue;
        }
        const auto other = swapped ? *condition.lhs : *condition.rhs;
        MQT_OQ3_TRY_ASSIGN(isConstant, isConstantExpression(other));
        if (!isConstant) {
          break;
        }
        const auto& constantSyntax = syntax.expressions[other];
        const auto registerComparison =
            swapped ? swapComparison(typed.comparison) : typed.comparison;
        const auto regId = static_cast<RegisterId>(symbol->id);
        if (failed(checkBitRegisterScope(regId, condition.location))) {
          return failure();
        }
        const auto width = program.registers[regId].width;
        if (!ensureBitsInitialized(regId)) {
          return fail(condition.location,
                      "classical condition bit has not been initialized");
        }
        llvm::APInt expectedBits;
        if (constantSyntax.kind == Expr::Kind::Int &&
            !constantSyntax.wideInteger().empty()) {
          expectedBits = parseWideInteger(constantSyntax.wideInteger());
        } else {
          MQT_OQ3_TRY_ASSIGN(expected, evaluateConstant(other));
          if (!isInteger(expected.type) ||
              (!typeCheckOnly_ && !fitsUnsigned(expected.value, 64))) {
            return fail(
                condition.location,
                "classical register conditions require an unsigned integer");
          }
          expectedBits = llvm::APInt(/*numBits=*/64, unsignedBits(expected));
        }
        if (expectedBits.getActiveBits() > width) {
          const bool result = registerComparison == ComparisonKind::NotEqual ||
                              registerComparison == ComparisonKind::Less ||
                              registerComparison == ComparisonKind::LessEqual;
          return addCondition({
              .kind = ConditionKind::Literal,
              .literal = result,
              .bit = {},
          });
        }
        expectedBits = expectedBits.zextOrTrunc(static_cast<unsigned>(width));
        const auto reg = addBitVectorExpression({
            .kind = BitVectorExpressionKind::Register,
            .width = width,
            .reg = regId,
        });
        const auto expected = addBitVectorExpression({
            .kind = BitVectorExpressionKind::Constant,
            .width = width,
            .constant = std::move(expectedBits),
        });
        return addCondition({
            .kind = ConditionKind::BitVectorComparison,
            .bit = {},
            .bitVectorComparisonLhs = reg,
            .bitVectorComparisonRhs = expected,
            .comparison = registerComparison,
        });
      }
      const bool leftVector = isBitVectorExpression(*condition.lhs);
      if (leftVector || isBitVectorExpression(*condition.rhs)) {
        // Infer the width from the vector, preserving operand order.
        MQT_OQ3_TRY_ASSIGN(vector,
                           analyzeBitVectorExpression(
                               leftVector ? *condition.lhs : *condition.rhs));
        MQT_OQ3_TRY_ASSIGN(other,
                           analyzeBitVectorExpression(
                               leftVector ? *condition.rhs : *condition.lhs,
                               program.bitVectorExpressions[vector].width));
        typed.kind = ConditionKind::BitVectorComparison;
        typed.bitVectorComparisonLhs = leftVector ? vector : other;
        typed.bitVectorComparisonRhs = leftVector ? other : vector;
        break;
      }
      typed.kind = ConditionKind::Comparison;
      MQT_OQ3_TRY_ASSIGN(comparisonLhs, analyzeExpression(*condition.lhs));
      MQT_OQ3_TRY_ASSIGN(comparisonRhs, analyzeExpression(*condition.rhs));
      typed.comparisonLhs = comparisonLhs;
      typed.comparisonRhs = comparisonRhs;
      const auto& lhs = program.expressions[comparisonLhs];
      const auto& rhs = program.expressions[comparisonRhs];
      if ((isRuntimeAngle(comparisonLhs) && rhs.type != ScalarType::Angle) ||
          (isRuntimeAngle(comparisonRhs) && lhs.type != ScalarType::Angle)) {
        return fail(condition.location,
                    "cast runtime angles to float for mixed-type comparisons");
      }
      MQT_OQ3_TRY_ASSIGN(
          type, comparisonType(typed.comparison, lhs, rhs, condition.location));
      if (type != ScalarType::Angle && lhs.kind == ExpressionKind::Constant &&
          rhs.kind == ExpressionKind::Constant) {
        typed.kind = ConditionKind::Literal;
        typed.literal = foldCompare(typed.comparison, type, scalarConstant(lhs),
                                    scalarConstant(rhs));
      } else if (type != ScalarType::Bool) {
        MQT_OQ3_TRY_ASSIGN(
            convertedLhs,
            castExpression(typed.comparisonLhs, type,
                           syntax.expressions[*condition.lhs].location));
        MQT_OQ3_TRY_ASSIGN(
            convertedRhs,
            castExpression(typed.comparisonRhs, type,
                           syntax.expressions[*condition.rhs].location));
        typed.comparisonLhs = convertedLhs;
        typed.comparisonRhs = convertedRhs;
      }
      break;
    }
    default:
      return nonBool(condition.location, "condition must have bool type");
    }
    return addCondition(typed);
  }

  [[nodiscard]] LogicalResult
  analyzeGateApplication(const SyntaxGateCall& call,
                         std::vector<StatementId>& destination) {
    auto callee = call.identifier;
    if (subroutines_.contains(callee)) {
      return fail(call.location,
                  call.modifiers.empty()
                      ? "subroutine arguments must be enclosed in parentheses"
                      : "gate modifiers cannot be applied to subroutines");
    }
    const GateCatalogEntry* standard = lookupGate(callee);
    auto custom = customGates.find(callee);
    uint64_t compatibilityControls = 0;
    if (standard == nullptr && custom == customGates.end() &&
        program.openQASM2) {
      auto stripped = callee;
      while (stripped.consume_front("c")) {
        ++compatibilityControls;
      }
      standard = lookupGate(stripped);
      custom = customGates.find(stripped);
      if (standard != nullptr || custom != customGates.end()) {
        callee = stripped;
      }
    }
    if (standard != nullptr && !isGateAvailable(*standard)) {
      standard = nullptr;
    }
    // Explicit definitions take precedence over implicit catalog availability.
    if (custom != customGates.end()) {
      standard = nullptr;
    }
    if (custom != customGates.end() && callee == activeGate_) {
      return fail(call.location,
                  "recursive custom gate definition involving '" + callee +
                      "'");
    }
    if (standard == nullptr && custom == customGates.end()) {
      return fail(call.location, "No OpenQASM definition found for gate '" +
                                     call.identifier + "'.");
    }

    const auto parameterCount =
        standard != nullptr ? standard->parameterCount
                            : program.gates[custom->second].parameterCount;
    if (parameterCount != call.parameters.size()) {
      return fail(call.location, "Invalid number of parameters for gate '" +
                                     call.identifier + "'.");
    }
    std::vector<ExpressionId> parameters;
    parameters.reserve(call.parameters.size());
    for (const auto expression : call.parameters) {
      MQT_OQ3_TRY_ASSIGN(parameter, analyzeExpression(expression));
      auto& value = program.expressions[parameter];
      if (value.type == ScalarType::Bool) {
        return fail(call.location,
                    "gate parameters require numeric expressions");
      }
      const auto target =
          program.openQASM2 ? ScalarType::Float : ScalarType::Angle;
      // A folded float already holds the gate angle in radians.
      if (value.kind == ExpressionKind::Constant &&
          value.type == ScalarType::Float) {
        value.type = target;
        parameters.push_back(parameter);
        continue;
      }
      MQT_OQ3_TRY_ASSIGN(
          convertedParameter,
          castExpression(parameter, target,
                         syntax.expressions[expression].location));
      parameters.push_back(convertedParameter);
    }

    std::vector<GateModifier> modifiers;
    size_t addedControls = compatibilityControls;
    if (addedControls > call.operands.size()) {
      return fail(call.location, "Invalid number of qubit operands for gate '" +
                                     call.identifier + "'.");
    }
    for (const auto& modifier : call.modifiers) {
      std::optional<ExpressionId> operand;
      switch (modifier.kind) {
      case ModifierKind::Inv:
        break;
      case ModifierKind::Pow: {
        if (!modifier.argument) {
          return fail(call.location, "pow modifier requires an argument");
        }
        MQT_OQ3_TRY_ASSIGN(power, analyzeExpression(*modifier.argument));
        const auto type = program.expressions[power].type;
        if (type == ScalarType::Bool || type == ScalarType::Angle) {
          return fail(call.location,
                      "pow modifier requires a numeric argument");
        }
        operand = power;
        break;
      }
      case ModifierKind::Ctrl:
      case ModifierKind::NegCtrl: {
        uint64_t count = 1;
        if (modifier.argument) {
          MQT_OQ3_TRY_ASSIGN(
              constant,
              requireConstant(*modifier.argument, call.location,
                              "gate control count must be a constant integer"));
          const auto signedCount =
              isInteger(constant.type) ? asSigned(constant) : std::nullopt;
          if (!signedCount || *signedCount <= 0) {
            return fail(call.location, "gate control count must be positive");
          }
          count = static_cast<uint64_t>(*signedCount);
          operand = addConstant(
              {.type = ScalarType::Int, .value = static_cast<int64_t>(count)});
        }
        if (count > call.operands.size() - addedControls) {
          return fail(call.location,
                      "Invalid number of qubit operands for gate '" +
                          call.identifier + "'.");
        }
        addedControls += static_cast<size_t>(count);
        break;
      }
      }
      modifiers.push_back({.kind = modifier.kind, .operand = operand});
    }
    if (compatibilityControls != 0) {
      modifiers.insert(
          modifiers.begin(),
          {
              .kind = ModifierKind::Ctrl,
              .operand = addConstant({
                  .type = ScalarType::Int,
                  .value = static_cast<int64_t>(compatibilityControls),
              }),
          });
    }

    const auto baseOperandCount = call.operands.size() - addedControls;
    const auto qubitCount = standard != nullptr
                                ? standard->qubitCount()
                                : program.gates[custom->second].qubitCount;
    const bool variadic = standard != nullptr && standard->variadicControls;
    if (variadic ? baseOperandCount < qubitCount
                 : baseOperandCount != qubitCount) {
      return fail(call.location, "Invalid number of qubit operands for gate '" +
                                     call.identifier + "'.");
    }

    size_t emittedOperandCount = call.operands.size();
    if (variadic) {
      size_t activeBaseOperands = baseOperandCount;
      if (standard->name == "mcx_vchain") {
        if (baseOperandCount < 5) {
          return fail(call.location,
                      "mcx_vchain requires controls, a target, and ancillas");
        }
        const auto ancillas = ((baseOperandCount + 1) / 2) - 2;
        activeBaseOperands -= ancillas;
      } else if (standard->name == "mcx_recursive" && baseOperandCount > 5) {
        --activeBaseOperands;
      }
      if (activeBaseOperands <= standard->targetCount) {
        return fail(call.location, "Invalid number of controls for gate '" +
                                       call.identifier + "'.");
      }
      const auto intrinsicControls = activeBaseOperands - standard->targetCount;
      modifiers.push_back({
          .kind = ModifierKind::Ctrl,
          .operand = addConstant({
              .type = ScalarType::Int,
              .value = static_cast<int64_t>(intrinsicControls),
          }),
      });
      standard = lookupGate(canonicalGateName(standard->gate));
      assert(standard && "variadic gate requires a catalog primitive");
      emittedOperandCount = addedControls + activeBaseOperands;
    }

    SmallVector<SmallVector<QubitReference, 1>, 3> selections;
    std::optional<size_t> registerWidth;
    for (const auto& operand : call.operands) {
      auto& selection = selections.emplace_back();
      if (failed(resolveQubitOperand(operand, selection))) {
        return failure();
      }
      // Registers and slices are nonempty, even when they have only one lane.
      const auto& first = selection.front();
      const bool registerOperand = !operand.index &&
                                   first.kind == QubitReferenceKind::Register &&
                                   !program.registers[first.symbol].isScalar;
      if (registerOperand) {
        if (registerWidth && *registerWidth != selection.size()) {
          return fail(call.location,
                      "all broadcasting operands must have the same width");
        }
        registerWidth = selection.size();
      }
    }

    const auto broadcastWidth = registerWidth.value_or(1);
    Statement statement{
        .data =
            GateApplication{
                .callee = standard != nullptr ? GateCallee{standard}
                                              : GateCallee{custom->second},
                .parameters = std::move(parameters),
                .qubits = {},
                .modifiers = std::move(modifiers),
            },
        .location = getSourceLocation(call.location),
    };
    auto& qubits = std::get<GateApplication>(statement.data).qubits;
    qubits.reserve(emittedOperandCount);
    size_t affineComparisons = 0;
    for (size_t index = 0; index < broadcastWidth; ++index) {
      qubits.clear();
      for (const auto& selection :
           ArrayRef(selections).take_front(emittedOperandCount)) {
        qubits.push_back(selection[selection.size() == 1 ? 0 : index]);
      }
      if (!gateOperandsAreDistinct(qubits, affineComparisons)) {
        return fail(
            call.location,
            "cannot prove that gate operands reference distinct qubits");
      }
      // Only intermediate lanes need a copy. Move the final lane below.
      if (index + 1 == broadcastWidth) {
        break;
      }
      MQT_OQ3_TRY_ASSIGN(id, addStatement(statement));
      destination.push_back(id);
    }
    MQT_OQ3_TRY_ASSIGN(last, addStatement(std::move(statement)));
    destination.push_back(last);
    return success();
  }

  [[nodiscard]] bool gateOperandsAreDistinct(ArrayRef<QubitReference> qubits,
                                             size_t& affineComparisons) const {
    if (qubits.size() < 2) {
      return true;
    }
    if (qubits.size() == 2) {
      return proveDistinct(qubits.front(), qubits.back(), affineComparisons);
    }
    llvm::SmallDenseSet<std::tuple<QubitReferenceKind, uint32_t, uint64_t>, 8>
        seen;
    bool hasAffineOperand = false;
    for (const auto& qubit : qubits) {
      if (qubit.provenIndex) {
        hasAffineOperand = true;
      } else if (!seen.insert({qubit.kind, qubit.symbol, qubit.index}).second) {
        return false;
      }
    }
    return !hasAffineOperand ||
           affineOperandsAreDistinct(qubits, affineComparisons);
  }

  [[nodiscard]] bool
  affineOperandsAreDistinct(ArrayRef<QubitReference> qubits,
                            size_t& affineComparisons) const {
    llvm::DenseMap<RegisterId, SmallVector<const QubitReference*>> byRegister;
    for (const auto& qubit : qubits) {
      if (qubit.kind == QubitReferenceKind::Register) {
        byRegister[qubit.symbol].push_back(&qubit);
      }
    }
    for (const auto& qubit : qubits) {
      if (!qubit.provenIndex) {
        continue;
      }
      for (const auto* other : byRegister[qubit.symbol]) {
        if (other == &qubit || (other->provenIndex && other < &qubit)) {
          continue;
        }
        if (!proveDistinct(*other, qubit, affineComparisons)) {
          return false;
        }
      }
    }
    return true;
  }

  /// Appends the qubits selected by @p operand to @p selection.
  [[nodiscard]] LogicalResult
  resolveQubitOperand(const Operand& operand,
                      SmallVectorImpl<QubitReference>& selection) {
    if (operand.hardwareQubit) {
      if (!activeSubroutine_.empty()) {
        return fail(operand.location,
                    "pass physical qubits as subroutine arguments");
      }
      if (!activeGate_.empty()) {
        return fail(operand.location,
                    "hardware qubits are not allowed in gate definitions");
      }
      hardwareQubits.insert(*operand.hardwareQubit);
      selection.push_back({
          .kind = QubitReferenceKind::Hardware,
          .index = *operand.hardwareQubit,
          .provenIndex = std::nullopt,
      });
      return success();
    }
    const auto* symbol = lookup(operand.identifier);
    if (!activeGate_.empty()) {
      if (symbol == nullptr || symbol->kind != SymbolKind::GateQubit) {
        return fail(operand.location,
                    "unknown gate-local qubit '" + operand.identifier + "'");
      }
      if (operand.index || operand.slice) {
        return fail(operand.location, "gate-local qubits cannot be indexed");
      }
      selection.push_back({
          .kind = QubitReferenceKind::GateArgument,
          .symbol = symbol->id,
          .provenIndex = std::nullopt,
      });
      return success();
    }
    if (symbol != nullptr && symbol->kind == SymbolKind::Alias) {
      const auto& refs = program.aliases[symbol->id].members;
      if (operand.slice) {
        MQT_OQ3_TRY_ASSIGN(
            indices,
            resolveSliceIndices(*operand.slice, refs.size(), operand.location));
        for (auto index : indices) {
          const auto& expr = program.expressions[index];
          if (expr.kind != ExpressionKind::Constant) {
            return fail(operand.location,
                        "alias indices must be statically known");
          }
          selection.push_back(
              refs[static_cast<size_t>(std::get<int64_t>(expr.constant))]);
        }
      } else if (operand.index) {
        MQT_OQ3_TRY_ASSIGN(index, constantIndex(*operand.index, refs.size(),
                                                operand.location));
        if (!index || *index >= refs.size()) {
          return fail(operand.location,
                      "expected a constant in-bounds alias index");
        }
        selection.push_back(refs[*index]);
      } else {
        llvm::append_range(selection, refs);
      }
      return success();
    }
    if (symbol == nullptr || symbol->kind != SymbolKind::Register ||
        program.registers[symbol->id].kind != RegisterKind::Qubit) {
      return fail(operand.location,
                  "unknown qubit register '" + operand.identifier + "'");
    }
    const auto reg = static_cast<RegisterId>(symbol->id);
    const auto width = program.registers[reg].width;
    if (operand.slice && program.registers[reg].isScalar) {
      return fail(operand.location, "cannot slice a scalar qubit");
    }
    const auto makeReference = [&](ExpressionId index) {
      QubitReference result{.symbol = reg};
      const auto& expression = program.expressions[index];
      if (expression.kind == ExpressionKind::Constant) {
        result.index =
            static_cast<uint64_t>(std::get<int64_t>(expression.constant));
      } else {
        ++dynamicQubitIndices_;
        result.provenIndex = index;
      }
      return result;
    };
    if (operand.slice) {
      MQT_OQ3_TRY_ASSIGN(indices, resolveSliceIndices(*operand.slice, width,
                                                      operand.location));
      for (const auto index : indices) {
        selection.push_back(makeReference(index));
      }
      return success();
    }
    if (!operand.index) {
      if (failed(checkRegisterExpansion(width, operand.location))) {
        return failure();
      }
      selection.reserve(selection.size() + width);
      for (uint64_t index = 0; index < width; ++index) {
        selection.push_back({
            .kind = QubitReferenceKind::Register,
            .symbol = reg,
            .index = index,
            .provenIndex = std::nullopt,
        });
      }
      return success();
    }
    MQT_OQ3_TRY_ASSIGN(constant,
                       constantIndex(*operand.index, width, operand.location));
    if (constant) {
      if (*constant >= width) {
        return fail(operand.location,
                    "cannot prove that qubit index is in bounds");
      }
      selection.push_back({
          .kind = QubitReferenceKind::Register,
          .symbol = reg,
          .index = *constant,
          .provenIndex = std::nullopt,
      });
      return success();
    }
    MQT_OQ3_TRY_ASSIGN(index, analyzeExpression(*operand.index));
    if (!isInteger(program.expressions[index].type)) {
      return fail(operand.location,
                  "qubit index must be an integer expression");
    }
    const auto normalized = normalizeProvenIndex(index, width);
    if (!normalized) {
      return fail(operand.location,
                  "cannot prove that qubit index is in bounds");
    }
    selection.push_back(makeReference(*normalized));
    return success();
  }

  [[nodiscard]] LogicalResult checkBitRegisterScope(RegisterId reg,
                                                    SMLoc location) const {
    if (!activeGate_.empty()) {
      return fail(location,
                  "gate definitions cannot capture outer bit register '" +
                      program.registers[reg].name + "'");
    }
    return success();
  }

  /// Appends the classical bits selected by @p reference to @p bits.
  [[nodiscard]] LogicalResult
  resolveBits(const BitReference& reference,
              SmallVectorImpl<frontend::BitReference>& bits,
              bool collapseWholeRegisterSlice = false) {
    if (!reference.additionalIndices.empty()) {
      return fail(reference.location, "only arrays support multiple indices");
    }
    const auto* symbol = lookup(reference.identifier);
    if (symbol == nullptr || symbol->kind != SymbolKind::Register ||
        program.registers[symbol->id].kind == RegisterKind::Qubit) {
      return fail(reference.location,
                  "unknown classical register '" + reference.identifier + "'");
    }
    const auto reg = static_cast<RegisterId>(symbol->id);
    if (failed(checkBitRegisterScope(reg, reference.location))) {
      return failure();
    }
    const auto width = program.registers[reg].width;
    if (reference.slice && program.registers[reg].isScalar) {
      return fail(reference.location, "cannot slice a scalar bit");
    }
    const auto makeReference = [&](ExpressionId index) {
      frontend::BitReference result{.reg = reg};
      const auto& expression = program.expressions[index];
      if (expression.kind == ExpressionKind::Constant) {
        result.index =
            static_cast<uint64_t>(std::get<int64_t>(expression.constant));
      } else {
        result.dynamicIndex = index;
        result.provenInBounds = true;
      }
      return result;
    };
    if (reference.slice) {
      MQT_OQ3_TRY_ASSIGN(indices,
                         resolveSliceIndices(*reference.slice, width,
                                             reference.location,
                                             collapseWholeRegisterSlice));
      for (const auto index : indices) {
        bits.push_back(makeReference(index));
      }
      return success();
    }
    if (!reference.index) {
      bits.reserve(bits.size() + width);
      for (uint64_t index = 0; index < width; ++index) {
        bits.push_back({
            .reg = reg,
            .index = index,
            .dynamicIndex = std::nullopt,
        });
      }
      return success();
    }
    MQT_OQ3_TRY_ASSIGN(
        constant, constantIndex(*reference.index, width, reference.location));
    if (constant) {
      if (*constant >= width) {
        return fail(reference.location, "classical bit index is out of bounds");
      }
      bits.push_back(
          {.reg = reg, .index = *constant, .dynamicIndex = std::nullopt});
      return success();
    }
    MQT_OQ3_TRY_ASSIGN(dynamic, analyzeExpression(*reference.index));
    if (!isInteger(program.expressions[dynamic].type)) {
      return fail(reference.location,
                  "classical bit index must be an integer expression");
    }
    if (const auto normalized = normalizeProvenIndex(dynamic, width)) {
      bits.push_back(makeReference(*normalized));
      return success();
    }
    bits.push_back({.reg = reg, .dynamicIndex = dynamic});
    return success();
  }

  [[nodiscard]] bool
  ensureBitsInitialized(RegisterId reg,
                        std::optional<uint64_t> index = std::nullopt) {
    auto& declaration = program.registers[reg];
    const auto& written = *init.bits[registerStateSlots_[reg]];
    if (typeCheckOnly_ || declaration.zeroInitialize ||
        (index ? written[*index] : written.all())) {
      return true;
    }
    // Materialize the compatibility default only if an unwritten bit is read.
    declaration.zeroInitialize = gatePolicy == GatePolicy::MQTCompatibility;
    return declaration.zeroInitialize;
  }

  [[nodiscard]] LogicalResult
  ensureBitInitialized(const frontend::BitReference& bit, SMLoc location) {
    if (bit.dynamicIndex) {
      if (typeCheckOnly_ || program.registers[bit.reg].zeroInitialize ||
          indexedBitInitialized(bit) || ensureBitsInitialized(bit.reg)) {
        return success();
      }
      return fail(location,
                  "dynamic classical index may read an uninitialized bit");
    }
    if (!ensureBitsInitialized(bit.reg, bit.index)) {
      return fail(location, "classical condition bit has not been initialized");
    }
    return success();
  }

  [[nodiscard]] LogicalResult finalizeOutputs() {
    program.outputs =
        explicitOutputs.empty() ? implicitOutputs : explicitOutputs;
    for (const auto output : program.outputs) {
      if (output.kind == OutputKind::Array) {
        const auto& array = program.arrays[output.symbol];
        if (!init.bits[arrayStateSlots_[output.symbol]]->all()) {
          return fail(array.location, "Output array '" + array.name +
                                          "' is not fully initialized.");
        }
        continue;
      }
      if (output.kind == OutputKind::Scalar) {
        if (!init.scalars[scalarStateSlots_[output.symbol]]) {
          return fail(program.scalars[output.symbol].location,
                      "Output scalar '" + program.scalars[output.symbol].name +
                          "' is not initialized.");
        }
        continue;
      }
      const auto reg = static_cast<RegisterId>(output.symbol);
      if (!ensureBitsInitialized(reg)) {
        return fail(program.registers[reg].location,
                    "Output register '" + program.registers[reg].name +
                        "' is not fully initialized.");
      }
    }
    return success();
  }
};

#undef MQT_OQ3_TRY_ASSIGN

} // namespace

SourceLocation
SourceLocationResolver::resolve(llvm::SMLoc location,
                                std::optional<SyntaxIncludeContextId> context) {
  const auto bufferId =
      location.isValid() ? sources_.FindBufferContainingLoc(location) : 0;
  if (bufferId == 0 && !context) {
    return {};
  }
  SourceLocation result{.file = getFile(bufferId, context)};
  if (bufferId != 0) {
    std::tie(result.line, result.column) =
        sources_.getLineAndColumn(location, bufferId);
  }
  return result;
}

std::shared_ptr<const SourceFile>
SourceLocationResolver::getFile(unsigned bufferId,
                                std::optional<SyntaxIncludeContextId> context) {
  const auto key = std::pair(
      context.value_or(std::numeric_limits<SyntaxIncludeContextId>::max()),
      bufferId);
  if (const auto it = files_.find(key); it != files_.end()) {
    return it->second;
  }
  auto file = std::make_shared<SourceFile>();
  file->name =
      bufferId == 0
          ? "<input>"
          : sources_.getMemoryBuffer(bufferId)->getBufferIdentifier().str();
  if (context) {
    // A textual include expands a shared buffer once per include site.
    const auto& include = includeContexts_[*context];
    file->includedFrom = resolve(include.location, include.parent);
  } else if (bufferId != 0) {
    if (auto site = resolve(sources_.getParentIncludeLoc(bufferId));
        site.file) {
      file->includedFrom = std::move(site);
    }
  }
  return files_[key] = std::move(file);
}

AnalysisResult analyzeSyntaxProgram(const SyntaxProgram& syntax,
                                    const llvm::SourceMgr& sources,
                                    GatePolicy gatePolicy) {
  return SemanticAnalyzer(syntax, sources, gatePolicy).run();
}

} // namespace mlir::openqasm::frontend::detail
