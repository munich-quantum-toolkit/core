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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Value.h"

#include "llvm/ADT/StringRef.h"

#include <array>

namespace mlir {
class RewritePatternSet;
namespace mqt {

/// Expand bounded integer rotations and population count for targets without
/// them.
void populateIntegerExpansionPatterns(RewritePatternSet& patterns);

/// Pack `i1` bits, least significant first, into one integer of that width.
/// Return a null value when the input has no bits.
Value buildPackedBits(OpBuilder& builder, Location location,
                      ArrayRef<Value> bits);

/// Append the bits of an integer value, least significant first, as `i1`.
void buildSplitBits(OpBuilder& builder, Location location, Value value,
                    SmallVectorImpl<Value>& bits);

/// Maps signed ordering to the corresponding unsigned predicate.
inline arith::CmpIPredicate unsignedPredicate(arith::CmpIPredicate predicate) {
  switch (predicate) {
  case arith::CmpIPredicate::slt:
    return arith::CmpIPredicate::ult;
  case arith::CmpIPredicate::sle:
    return arith::CmpIPredicate::ule;
  case arith::CmpIPredicate::sgt:
    return arith::CmpIPredicate::ugt;
  case arith::CmpIPredicate::sge:
    return arith::CmpIPredicate::uge;
  default:
    return predicate;
  }
}

/// Comparisons shared by classical expression importers.
template <typename Kind> struct Comparison {
  Kind kind;
  llvm::StringLiteral symbol;
  arith::CmpIPredicate integer;
  arith::CmpFPredicate floating;

  [[nodiscard]] bool matches(arith::CmpIPredicate predicate) const {
    return integer == predicate || unsignedPredicate(integer) == predicate;
  }
  [[nodiscard]] bool matches(arith::CmpFPredicate predicate) const {
    return floating == predicate;
  }
};

template <typename Kind>
inline constexpr auto COMPARISONS = std::to_array<Comparison<Kind>>({
    {Kind::Equal, "==", arith::CmpIPredicate::eq, arith::CmpFPredicate::OEQ},
    {Kind::NotEqual, "!=", arith::CmpIPredicate::ne, arith::CmpFPredicate::UNE},
    {Kind::Less, "<", arith::CmpIPredicate::slt, arith::CmpFPredicate::OLT},
    {Kind::LessEqual, "<=", arith::CmpIPredicate::sle,
     arith::CmpFPredicate::OLE},
    {Kind::Greater, ">", arith::CmpIPredicate::sgt, arith::CmpFPredicate::OGT},
    {Kind::GreaterEqual, ">=", arith::CmpIPredicate::sge,
     arith::CmpFPredicate::OGE},
});

/// Return null for predicates without a source-language comparison.
template <typename Kind, typename Predicate>
[[nodiscard]] const Comparison<Kind>* findComparison(Predicate predicate) {
  for (const auto& entry : COMPARISONS<Kind>) {
    if (entry.matches(predicate)) {
      return &entry;
    }
  }
  return nullptr;
}

/// Return a null value if the binary operation is not a comparison.
template <typename Kind>
Value buildComparison(OpBuilder& builder, Location location, Kind kind,
                      Value lhs, Value rhs, bool isUnsigned) {
  for (const auto& entry : COMPARISONS<Kind>) {
    if (entry.kind != kind) {
      continue;
    }
    if (isa<FloatType>(lhs.getType())) {
      return arith::CmpFOp::create(builder, location, entry.floating, lhs, rhs);
    }
    const auto predicate =
        isUnsigned ? unsignedPredicate(entry.integer) : entry.integer;
    return arith::CmpIOp::create(builder, location, predicate, lhs, rhs);
  }
  return {};
}

/// Builds a logical shift with unsigned distance and zero on overshift.
///
/// Check before narrowing the distance and keep even unselected shifts valid
/// for interpreters that evaluate SSA operations eagerly.
inline Value buildZeroFillingShift(OpBuilder& builder, Location location,
                                   Value value, Value distance, bool left) {
  auto type = cast<IntegerType>(value.getType());
  auto distanceType = cast<IntegerType>(distance.getType());
  const auto width = type.getWidth();
  const auto constant = [&](const llvm::APInt& bits) -> Value {
    return arith::ConstantOp::create(builder, location,
                                     builder.getIntegerAttr(type, bits));
  };
  const auto shift = [&](Value amount) -> Value {
    if (left) {
      return arith::ShLIOp::create(builder, location, value, amount);
    }
    return arith::ShRUIOp::create(builder, location, value, amount);
  };
  llvm::APInt amount;
  if (matchPattern(distance, m_ConstantInt(&amount))) {
    if (amount.uge(width)) {
      return constant(llvm::APInt(width, 0));
    }
    if (amount.isZero()) {
      return value;
    }
    return shift(constant(amount.zextOrTrunc(width)));
  }
  Value inRange;
  if (llvm::APInt::getMaxValue(distanceType.getWidth()).uge(width)) {
    auto limit = arith::ConstantOp::create(
        builder, location, builder.getIntegerAttr(distanceType, width));
    inRange = arith::CmpIOp::create(builder, location,
                                    arith::CmpIPredicate::ult, distance, limit);
  }
  if (distanceType.getWidth() < width) {
    distance = arith::ExtUIOp::create(builder, location, type, distance);
  } else if (distanceType.getWidth() > width) {
    distance = arith::TruncIOp::create(builder, location, type, distance);
  }
  if (!inRange) {
    return shift(distance);
  }
  auto zero = constant(llvm::APInt(width, 0));
  auto safe =
      arith::SelectOp::create(builder, location, inRange, distance, zero);
  return arith::SelectOp::create(builder, location, inRange, shift(safe), zero);
}

/// Builds a rotation as an LLVM funnel shift of the value with itself.
///
/// Out of line to keep the LLVM dialect out of the translation units of
/// callers.
Value buildRotation(OpBuilder& builder, Location location, Value value,
                    Value distance, bool left);

/// Lower eager scalar operations after the importer has promoted the operands.
/// Signedness controls integer division. Shifts always fill with zeros.
/// Return null for operations with language-specific semantics.
template <typename Kind>
Value buildScalarBinary(OpBuilder& builder, Location location, Kind kind,
                        Value lhs, Value rhs, bool isUnsigned) {
  if (isa<FloatType>(lhs.getType())) {
    switch (kind) {
    case Kind::Add:
      return arith::AddFOp::create(builder, location, lhs, rhs);
    case Kind::Subtract:
      return arith::SubFOp::create(builder, location, lhs, rhs);
    case Kind::Multiply:
      return arith::MulFOp::create(builder, location, lhs, rhs);
    case Kind::Divide:
      return arith::DivFOp::create(builder, location, lhs, rhs);
    default:
      return {};
    }
  }
  switch (kind) {
  case Kind::BitAnd:
    return arith::AndIOp::create(builder, location, lhs, rhs);
  case Kind::BitOr:
    return arith::OrIOp::create(builder, location, lhs, rhs);
  case Kind::BitXor:
    return arith::XOrIOp::create(builder, location, lhs, rhs);
  case Kind::ShiftLeft:
  case Kind::ShiftRight:
    return buildZeroFillingShift(builder, location, lhs, rhs,
                                 kind == Kind::ShiftLeft);
  case Kind::Add:
    return arith::AddIOp::create(builder, location, lhs, rhs);
  case Kind::Subtract:
    return arith::SubIOp::create(builder, location, lhs, rhs);
  case Kind::Multiply:
    return arith::MulIOp::create(builder, location, lhs, rhs);
  case Kind::Divide:
    if (isUnsigned) {
      return arith::DivUIOp::create(builder, location, lhs, rhs);
    }
    return arith::DivSIOp::create(builder, location, lhs, rhs);
  default:
    return {};
  }
}

} // namespace mqt
} // namespace mlir
