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

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>

namespace mlir {
class Builder;
namespace zx {

inline constexpr int64_t PI_PHASE = 8;
inline constexpr int64_t PHASE_PERIOD = 2 * PI_PHASE;

/// The parameter and literal parts of a ZX phase, excluding multiples of pi.
struct Angle {
  DictionaryAttr terms;
  Attribute radians;

  /// Round a constant to the nearest finite f64 for a nonlinear operation.
  [[nodiscard]] FloatAttr literal(Builder& builder) const;

  /// Divide a constant exactly by two or four if the result is representable.
  [[nodiscard]] bool divideOffset(Builder& builder, int64_t divisor);
};

/// Accumulate exact angles in the units of a spider or diagram scalar.
class AngleSum {
  // IDs can come from independent MLIR contexts.
  llvm::SmallDenseMap<llvm::StringRef, int64_t> terms_;
  llvm::APInt radians_;

public:
  /// Add a scaled angle. Leave the sum unchanged on overflow.
  [[nodiscard]] LogicalResult add(Angle angle, int64_t factor = 1);

  /// Materialize the sum using a binary64 offset when it fits exactly.
  [[nodiscard]] Angle get(Builder& builder) const;

  /// Bound the remaining angle modulo a turn in stored half-angle units.
  [[nodiscard]] double magnitudeBound(int64_t eighths) const;

  [[nodiscard]] bool empty() const {
    return terms_.empty() && radians_.isZero();
  }
};

} // namespace zx
} // namespace mlir
