// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MLIR_DIALECT_QC_IR_QCINTERFACES_TD
#define MLIR_DIALECT_QC_IR_QCINTERFACES_TD

include "mqt/Dialect/MQT/Utils/UnitaryInterfaces.td"

//===----------------------------------------------------------------------===//
// UnitaryOpInterface
//===----------------------------------------------------------------------===//

def UnitaryOpInterface : MQT_UnitaryOpInterface<> {
  let description = [{
        This interface provides a unified API for all operations that apply or
        produce a unitary transformation. This includes base gates, user-defined
        gates, modifier operations (control, inverse, power), and sequences.

        The interface enables uniform introspection and composition capabilities
        across all unitary operations in the QC dialect.

        Gate parameters must be finite, including values produced at runtime.
        Operation verification only checks direct constants as a sanity check.

        Qubit operands must denote distinct resources.
        Verification rejects repeated SSA values and equal static indices.
        Distinctness of other references is a runtime precondition. References
        may be reused by separate operations.
    }];

  let cppNamespace = "::mlir::qc";

  let qubitAccessors =
      [MQT_IndexedValue<"Returns the i-th qubit (targets + controls combined).",
                        "getQubit", [{$_op.getQubits()}]>,
       MQT_IndexedValue<"Returns the i-th target qubit.", "getTarget",
                        [{$_op.getTargets()}]>,
       MQT_IndexedValue<"Returns the i-th control qubit.", "getControl",
                        [{$_op.getControls()}]>,
       InterfaceMethod<
           "Returns a range of all qubits (targets + controls combined).",
           "OperandRange", "getQubits", (ins)>,
       InterfaceMethod<"Returns a range of all target qubits.", "OperandRange",
                       "getTargets", (ins), [{}],
                       [{ return $_op.getQubits(); }]>,
       InterfaceMethod<"Returns a range of all control qubits.", "OperandRange",
                       "getControls", (ins), [{}], [{ return {nullptr, 0}; }]>,
  ];

  let verify = [{
    return ::mlir::qc::verifyUnitaryOpInterface($_op);
  }];
}

#endif // MLIR_DIALECT_QC_IR_QCINTERFACES_TD
