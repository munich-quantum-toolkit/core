/*
 * Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Dialect/CBit/IR/CBitAttributes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>
#include <variant>

namespace mlir::mqt {
/// Shared module, function and classical operations for QC and QCO programs.
class ProgramBuilder : public ImplicitLocOpBuilder {
public:
  /// Creates an `i1` constant with the given Boolean value.
  Value boolConstant(bool value);

  /// Creates an `i64` constant with the given integer value.
  Value intConstant(int64_t value);

  /// Creates an `f64` constant with the given floating-point value.
  Value floatConstant(double value);

  /// Convert unsigned ticks of one turn to another resolution or to radians.
  ///
  /// The input and integer result use signless integers of 1 to 52 bits.
  /// Narrowing rounds to the nearest even tick on ties and wraps at one turn.
  /// An `f64` result gives the angle in radians.
  Value fixedAngleCast(Value ticks, Type result);

  /// Allocate a classical bit register
  ///
  /// The register uses `!cbit.reg<N>`. Its initialization is explicit
  /// and independent of every other register built by this builder.
  ///
  /// @param size Number of bits (must be positive)
  /// @param name Optional source-level register name; defaults to no name
  /// @param initialization Initial value of the register elements; defaults to
  /// zero
  /// @return The CBit register value
  ///
  /// @par Example:
  /// ```c++
  /// auto c = builder.allocClassicalBitRegister(3, "c");
  /// ```
  /// ```mlir
  /// %c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"}
  ///     : !cbit.reg<3>
  /// ```
  Value allocClassicalBitRegister(
      int64_t size, StringRef name = {},
      cbit::Initialization initialization = cbit::Initialization::Zero);

  /// Load one value from a classical-bit register.
  Value loadClassicalBit(Value reg, const std::variant<int64_t, Value>& index);

  /// Store one value in a classical-bit register.
  void storeClassicalBit(Value value, Value reg,
                         const std::variant<int64_t, Value>& index);

protected:
  ProgramBuilder(MLIRContext* context, StringRef fileName);
  void checkFinalized() const;

  enum class AllocationMode : uint8_t { Unset, Static, Dynamic };
  void ensureAllocationMode(AllocationMode requestedMode);

  /// Insert a private function before the entry point and enter its body.
  func::FuncOp beginFunction(StringRef name, TypeRange argumentTypes);
  void checkCall(func::FuncOp callee, ValueRange operands) const;

  /// Validate the entry point before releasing qubits and returning the module.
  OwningOpRef<ModuleOp> finishProgram(ValueRange returnValues,
                                      function_ref<void()> releaseQubits);

private:
  OwningOpRef<ModuleOp> moduleOp_;
  AllocationMode allocationMode_ = AllocationMode::Unset;
};
} // namespace mlir::mqt
