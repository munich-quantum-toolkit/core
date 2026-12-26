// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

include "mlir/Pass/PassBase.td"

def QCOToQC : Pass<"qco-to-qc", "mlir::ModuleOp"> {
  let summary = "Convert QCO dialect to QC dialect.";

  let description = [{
    Convert linear QCO values to QC references and QTensor registers to memrefs.
    A function returns the current values of its quantum arguments in order,
    after its ordinary results. QC updates the arguments in place and retains
    the ordinary results. Private helpers may borrow rank-one qubit
    tensors. They may return fresh scalar qubits. Register ownership stays
    with the caller. Use direct calls for functions whose signatures contain
    QCO qubits or registers. The pass cannot convert their function pointers.

    Quantum values yielded by modifiers, branches and loops must correspond to
    their region arguments in order. The pass retains classical region results
    and loop-carried state, including existing QC references that can change
    between iterations. Extracting a qubit becomes a load. Reinsertion needs
    no store when the pass can prove that it restores the original slot.
    Borrowed registers must be complete when passed through calls or regions
    and when returned. A scalar helper can operate on an extracted qubit while
    the remaining tensor stays in the caller.

    Split and join change the indexing of complete registers. Runtime
    positions select a reference before the operation. Locally owned
    registers can share storage when joined. A split keeps the original
    allocation live until both parts are released in the same block. Calls
    can borrow fixed views through buffers of references. For dynamic views,
    private helpers borrow the backing registers and take indices and any
    required lengths as arguments. Calls with the same view structure share
    a helper across different runtime positions.

    With `scalarize-views`, resolve straight-line entry-block views and
    runtime indices to fixed slots before conversion. Conditional swaps
    route each operand independently and restore the original ordering.
    Inline register helpers before this step.

    A module may use dynamic allocations or static physical qubits. Restore
    all slots before deallocating an owned register, or sink the extracted
    wires earlier in the same block. Registers built from individual qubits
    release their owned qubits individually. A buffer of references
    to physical sites may still have extracted slots when it is discarded.
    For ownership during placement and gate-set synthesis, see the
    [quantum resource rules](index.md#quantum-resource-rules).
  }];

  let options = [Option<
      "scalarizeViews", "scalarize-views", "bool", "false",
      "Resolve register views to individual qubits for static placement">];

  let dependentDialects = ["mlir::memref::MemRefDialect",
                           "mlir::scf::SCFDialect", "mlir::qc::QCDialect",
                           "mlir::arith::ArithDialect"];
}
