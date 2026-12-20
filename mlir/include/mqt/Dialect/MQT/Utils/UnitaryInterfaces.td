// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MQT_UNITARY_INTERFACES_TD
#define MQT_UNITARY_INTERFACES_TD

include "mlir/IR/OpBase.td"

// The next operand may belong to a different group.
class MQT_IndexedValue<string desc, string getter, code range,
                       code error = [{"Qubit index out of bounds"}]>
    : InterfaceMethod<desc, "Value", getter, (ins "size_t":$i), [{}], [{
        auto values = }]#range#[{;
        if (i >= values.size()) {
          llvm::reportFatalUsageError(}]#error#[{);
        }
        return values[i];
      }]>;

class MQT_UnitaryOpInterface<list<Interface> bases = []>
    : OpInterface<"UnitaryOpInterface", bases> {
  list<InterfaceMethod> qubitAccessors;
  list<InterfaceMethod> matrixMethods = [];

  defvar counts =
      [InterfaceMethod<
           "Returns the number of qubits acted on by the unitary operation.",
           "size_t", "getNumQubits", (ins)>,
       InterfaceMethod<
           "Returns the number of target qubits (excluding control qubits).",
           "size_t", "getNumTargets", (ins)>,
       InterfaceMethod<"Returns the number of control qubits (both positive "
                       "and negative).",
                       "size_t", "getNumControls", (ins)>,
  ];

  defvar parametersAndProperties =
      [InterfaceMethod<"Returns the number of parameters.", "size_t",
                       "getNumParams", (ins)>,
       MQT_IndexedValue<"Returns the i-th parameter.", "getParameter",
                        [{$_op.getParameters()}],
                        [{"Parameter index out of bounds"}]>,
       InterfaceMethod<"Returns a range of all parameters.", "OperandRange",
                       "getParameters", (ins)>,

       // Convenience methods
       InterfaceMethod<"Returns true if the operation has any control qubits, "
                       "otherwise false.",
                       "bool", "isControlled", (ins),
                       [{ return $_op.getNumControls() > 0; }]>,
       InterfaceMethod<
           "Returns true if the operation only acts on a single qubit.", "bool",
           "isSingleQubit", (ins), [{ return $_op.getNumQubits() == 1; }]>,
       InterfaceMethod<"Returns true if the operation acts on two qubits.",
                       "bool", "isTwoQubit", (ins),
                       [{ return $_op.getNumQubits() == 2; }]>,

       // Identification
       InterfaceMethod<"Returns the base symbol of the operation.", "StringRef",
                       "getBaseSymbol", (ins)>,
  ];

  let methods = !listconcat(counts, qubitAccessors, parametersAndProperties,
                            matrixMethods);

  let extraTraitClassDeclaration = [{
        /// Returns the mnemonic; operations with another base symbol override it.
        static constexpr StringRef getBaseSymbol() {
          constexpr std::string_view name = ConcreteOp::getOperationName();
          return name.substr(name.find('.') + 1);
        }
    }];
}

#endif // MQT_UNITARY_INTERFACES_TD
