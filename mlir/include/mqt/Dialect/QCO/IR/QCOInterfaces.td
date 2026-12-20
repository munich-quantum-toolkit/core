// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MLIR_DIALECT_QCO_IR_QCOINTERFACES_TD
#define MLIR_DIALECT_QCO_IR_QCOINTERFACES_TD

include "mqt/Dialect/MQT/Utils/UnitaryInterfaces.td"

//===----------------------------------------------------------------------===//
// WireOpInterface
//===----------------------------------------------------------------------===//

def WireOpInterface : OpInterface<"WireOpInterface"> {
  let description = [{
    Describes MQT Core's correspondence between an operation's input and output
    wires, independently of whether the operation is unitary. The input and
    output ranges have matching
    types and correspond positionally. A value may be a scalar qubit or a
    one-dimensional qubit tensor or vector. Classical operands and results are
    excluded from these ranges, which need not start at position zero.

    This positional convention is separate from the requirement that each
    quantum SSA value have exactly one use. Wire identity is preserved even
    when quantum states are exchanged by SWAP.
    Region operations must also verify the correspondence through their bodies;
    this interface describes their external input/output relationship only.

    Indexed access requires an index within the declared quantum range.
    Correspondence queries return a null value for unrelated or classical
    values. Allocation and lifetime-ending operations do not implement this
    interface because they do not continue existing wires.
  }];
  let cppNamespace = "::mlir::qco";
  let methods =
      [MQT_IndexedValue<"Returns the i-th input quantum value.",
                        "getInputQubit", [{$_op.getInputQubits()}]>,
       InterfaceMethod<"Returns the input quantum values in wire order.",
                       "OperandRange", "getInputQubits", (ins)>,
       MQT_IndexedValue<"Returns the i-th output quantum value.",
                        "getOutputQubit", [{$_op.getOutputQubits()}]>,
       InterfaceMethod<"Returns the output quantum values in wire order.",
                       "ResultRange", "getOutputQubits", (ins)>,
       InterfaceMethod<
           "Returns the input quantum value corresponding to an output.",
           "Value", "getInputForOutput", (ins "Value":$output), [{}], [{
         auto result = dyn_cast_if_present<OpResult>(output);
         auto outputs = $_op.getOutputQubits();
         if (!result || result.getOwner() != $_op.getOperation() || outputs.empty()) {
           return {};
         }
         const auto index = result.getResultNumber() - outputs.front().getResultNumber();
         auto inputs = $_op.getInputQubits();
         if (index >= inputs.size() || index >= outputs.size()) {
           return {};
         }
         return inputs[index];
       }]>,
       InterfaceMethod<
           "Returns the output quantum value corresponding to an input.",
           "Value", "getOutputForInput", (ins "Value":$input), [{}], [{
         auto inputs = $_op.getInputQubits();
         if (!input || inputs.empty()) {
           return {};
         }
         // Linear wires have one use, even on a wide barrier or branch.
         for (auto& use : input.getUses()) {
           if (use.getOwner() != $_op.getOperation()) {
             continue;
           }
           const auto index = use.getOperandNumber() - inputs.getBeginOperandIndex();
           auto outputs = $_op.getOutputQubits();
           if (index < inputs.size() && index < outputs.size()) {
             return outputs[index];
           }
         }
         return {};
       }]>];
}

//===----------------------------------------------------------------------===//
// UnitaryOpInterface
//===----------------------------------------------------------------------===//

def UnitaryOpInterface : MQT_UnitaryOpInterface<[WireOpInterface]> {
  let description = [{
        Describes unitary transformations in QCO, including base gates,
        user-defined gates, and modifiers (control, inverse, power).
        Wire access and correspondence are inherited from `WireOpInterface`.

        Gate parameters must be finite, including values produced at runtime.
        Operation verification only checks direct constants as a sanity check.
    }];

  let cppNamespace = "::mlir::qco";

  defvar unitaryMatrixMethodBody = [{
      using OutputT = std::remove_cvref_t<decltype(out)>;
      auto assign = [&out](auto&& matrix) {
        using InputT = std::remove_cvref_t<decltype(matrix)>;
        if constexpr (std::is_same_v<OutputT, InputT>) {
          out = std::forward<decltype(matrix)>(matrix);
          return true;
        } else if constexpr (std::is_same_v<OutputT, DynamicMatrix>) {
          out.assignFrom(matrix);
          return true;
        } else if constexpr (std::is_same_v<InputT, DynamicMatrix>) {
          return out.assignFrom(matrix);
        } else {
          return false;
        }
      };
      if constexpr (requires { $_op.getUnitaryMatrix().has_value(); }) {
        if (auto matrix = $_op.getUnitaryMatrix()) {
          return assign(std::move(*matrix));
        }
        return false;
      } else if constexpr (requires { $_op.getUnitaryMatrix(); }) {
        return assign($_op.getUnitaryMatrix());
      } else {
        llvm::reportFatalUsageError("Operation '" + $_op.getBaseSymbol() + "' has no unitary matrix definition!");
      }
    }];

  let qubitAccessors =
      [MQT_IndexedValue<"Returns the i-th target input qubit.",
                        "getInputTarget", [{$_op.getInputTargets()}]>,
       InterfaceMethod<"Returns a range of all target input qubits.",
                       "OperandRange", "getInputTargets", (ins), [{}],
                       [{ return $_op.getInputQubits(); }]>,
       MQT_IndexedValue<"Returns the i-th target output qubit.",
                        "getOutputTarget", [{$_op.getOutputTargets()}]>,
       InterfaceMethod<"Returns a range of all target output qubits.",
                       "ResultRange", "getOutputTargets", (ins), [{}],
                       [{ return $_op.getOutputQubits(); }]>,
       MQT_IndexedValue<"Returns the i-th control input qubit.",
                        "getInputControl", [{$_op.getInputControls()}]>,
       InterfaceMethod<"Returns a range of all control input qubits.",
                       "OperandRange", "getInputControls", (ins), [{}],
                       [{ return {nullptr, 0}; }]>,
       MQT_IndexedValue<"Returns the i-th control output qubit.",
                        "getOutputControl", [{$_op.getOutputControls()}]>,
       InterfaceMethod<"Returns a range of all control output qubits.",
                       "ResultRange", "getOutputControls", (ins), [{}],
                       [{ return {nullptr, 0}; }]>,
  ];

  let matrixMethods =
      [InterfaceMethod<"Returns true if the operation has a compile-time known "
                       "unitary matrix representation, false otherwise.",
                       "bool", "hasCompileTimeKnownUnitaryMatrix", (ins)>,
       InterfaceMethod<"Populates the given 1x1 unitary matrix if possible.",
                       "bool", "getUnitaryMatrix1x1", (ins "Matrix1x1&":$out),
                       unitaryMatrixMethodBody>,
       InterfaceMethod<"Populates the given 2x2 unitary matrix if possible.",
                       "bool", "getUnitaryMatrix2x2", (ins "Matrix2x2&":$out),
                       unitaryMatrixMethodBody>,
       InterfaceMethod<"Populates the given 4x4 unitary matrix if possible.",
                       "bool", "getUnitaryMatrix4x4", (ins "Matrix4x4&":$out),
                       /*methodBody=*/[{}], /*defaultImplementation=*/
                       unitaryMatrixMethodBody>,
       InterfaceMethod<"Populates the given 8x8 unitary matrix if possible.",
                       "bool", "getUnitaryMatrix8x8", (ins "Matrix8x8&":$out),
                       unitaryMatrixMethodBody>,
       InterfaceMethod<"Populates the given dynamic unitary matrix.", "bool",
                       "getUnitaryMatrixDynamic", (ins "DynamicMatrix&":$out),
                       unitaryMatrixMethodBody>];

  let extraClassDeclaration = [{
        template<SupportedMatrix MatrixType>
        std::optional<MatrixType> getUnitaryMatrix() {
          MatrixType out;
          bool result = false;

          if constexpr (std::is_same_v<MatrixType, Matrix1x1>) {
            result = this->getUnitaryMatrix1x1(out);
          } else if constexpr (std::is_same_v<MatrixType, Matrix2x2>) {
            result = this->getUnitaryMatrix2x2(out);
          } else if constexpr (std::is_same_v<MatrixType, Matrix4x4>) {
            result = this->getUnitaryMatrix4x4(out);
          } else if constexpr (std::is_same_v<MatrixType, Matrix8x8>) {
            result = this->getUnitaryMatrix8x8(out);
          } else if constexpr (std::is_same_v<MatrixType, DynamicMatrix>) {
            result = this->getUnitaryMatrixDynamic(out);
          }

          if (result) {
            return out;
          }
          return std::nullopt;
        }
    }];

  let verify = [{
    return ::mlir::cast<ConcreteOp>($_op).getNumParams() == 0
               ? ::mlir::success()
               : ::mlir::qco::verifyUnitaryOpInterface($_op);
  }];
}

#endif // MLIR_DIALECT_QCO_IR_QCOINTERFACES_TD
