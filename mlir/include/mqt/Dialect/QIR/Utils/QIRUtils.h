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

#include "mqt/Dialect/QIR/Utils/QIRNames.h" // IWYU pragma: export

#include "mlir/IR/Location.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>

namespace llvm {
class Module;
} // namespace llvm

namespace mlir {
class ModuleOp;
class OpBuilder;
class Operation;
namespace LLVM {
class CallOp;
class LLVMFuncOp;
} // namespace LLVM
} // namespace mlir

namespace mlir::qir {

/// Records the selected native QIS name until executable serialization.
inline constexpr auto QIR_NATIVE_NAME_ATTR = "qir.native_name";

/// Marks qubit arguments of opaque QIS declarations for resource counting.
inline constexpr auto QIR_QUBIT_ARG_ATTR = "qir.qubit";

/// Marks stores of qubit pointers into compiler-emitted control arrays/tuples.
inline constexpr auto QIR_QUBIT_STORE_ATTR = "qir.qubit_store";

/// Marks stores of static result pointers into compiler-emitted arrays.
inline constexpr auto QIR_RESULT_STORE_ATTR = "qir.result_store";

/// Remove unreferenced external functions whose name starts with the prefix.
void removeUnusedDeclarations(ModuleOp moduleOp, StringRef prefix = {});

/// Move terminal measurements after checking qubit use in source order.
LogicalResult moveTerminalMeasurements(Block& body, Block& measurements);

/// Verify Base Profile instructions and initialization of recorded results.
LogicalResult verifyBaseInstructions(LLVM::LLVMFuncOp function);

/// Normalize QIR profile module flags after MLIR-to-LLVM translation.
///
/// MLIR translates integer-valued `llvm.module_flags` attributes to i32
/// metadata. QIR requires i1/i2 capability flags, so translation callers
/// must repair those scalar widths.
void normalizeQIRModuleFlags(llvm::Module& moduleOp);

/// Emit a QIS call, materializing generic controlled arguments when
/// required.
///
/// Body, adjoint, and one- or two-control calls pass their arguments directly.
/// Calls with three or more controls use the generic controlled specialization:
/// the first argument is an array of controls and the second is either the
/// single target or a tuple containing parameters followed by targets.
/// Qubit stores carry a role attribute for resource counting after lowering.
/// Returns null after diagnosing a symbol conflict.
LLVM::CallOp emitQISCall(OpBuilder& builder, Operation* anchor, Location loc,
                         ValueRange parameters, ValueRange controls,
                         ValueRange targets, StringRef fnName);

/// Find the main LLVM function
///
/// Searches for the QIR `entry_point` passthrough attribute.
///
/// @param op The module operation to search in
/// @return The main LLVM function, or nullptr unless exactly one exists
LLVM::LLVMFuncOp getMainFunction(Operation* op);

/// Get or create a QIR function declaration
///
/// Searches for an existing function declaration in the symbol table. If not
/// found, creates a new function declaration at the end of the module.
///
/// For QIR functions that are irreversible (measurement and reset), the
/// "irreversible" attribute is added automatically. Result parameters of
/// measurement and write_result are write-only; read_result parameters are
/// read-only.
///
/// @param builder The builder to use for creating operations
/// @param op The operation requesting the function (for context)
/// @param fnName The name of the QIR function
/// @param fnType The LLVM function type signature
/// @return The declaration, or null after diagnosing a symbol conflict.
LLVM::LLVMFuncOp getOrCreateFunctionDeclaration(OpBuilder& builder,
                                                Operation* op, StringRef fnName,
                                                Type fnType);

/// Create a pointer value from an integer index
///
/// Creates a constant operation with the given index and converts it to a
/// pointer using inttoptr. This is used for static qubit/result references in
/// QIR.
///
/// @param builder The builder to use for creating operations
/// @param loc The location for the operations
/// @param index The integer index
/// @return The pointer value
Value createPointerFromIndex(OpBuilder& builder, Location loc, int64_t index);

/// A classical bit register.
struct ClassicalRegister {
  /// Label of the register (e.g., "c0").
  std::string label;
  /// Whether the register should be recorded in the output.
  bool record = true;
  /// Adaptive Profile: the register stores Boolean values instead of Results.
  bool booleanStorage = false;
  /// Each bit uses a static Result pointer in `results` without storage.
  bool staticResults = false;
  /// Number of bits in the register.
  int64_t size = 0;
  /// First static result ID of a register with static or array-backed Results.
  int64_t resultOffset = 0;
  /// Static Result pointers or Boolean values for a register without an array.
  SmallVector<Value> results;
  /// Adaptive Profile: The backing array of Result pointers or i1 values.
  Value array;
};

/// Elements captured in row-major order before QIR output recording.
struct ArrayOutput {
  ArrayRef<int64_t> shape;
  SmallVector<Value, 0> elements;
};

/// One output occurrence, independent of resource ownership.
///
/// Register and array descriptors must outlive emission. Scalars are Result
/// pointers, Boolean values, or i64 integers.
struct OutputRecord {
  std::string label;
  std::variant<const ClassicalRegister*, Value, const ArrayOutput*> value;
};

/// Emit outputs in order, preserving repetitions and assigning unique labels.
///
/// Call once with all outputs when finalizing the entry function \p main.
/// Discard the module on failure, including when a symbol conflicts with a
/// runtime recorder.
[[nodiscard]] LogicalResult emitOutputRecording(OpBuilder& builder,
                                                LLVM::LLVMFuncOp main,
                                                ArrayRef<OutputRecord> outputs);

} // namespace mlir::qir
