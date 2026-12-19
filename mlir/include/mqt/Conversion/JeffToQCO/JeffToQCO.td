// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

include "mlir/Pass/PassBase.td"

def JeffToQCO : Pass<"jeff-to-qco", "mlir::ModuleOp"> {
  let summary = "Convert `jeff` operations to QCO operations";

  let description = [{
    This pass converts all operations from the `jeff` dialect to their equivalent operations in the QCO dialect.
    It ensures that the returned module is a valid QCO module.

    Note that this pass is still in development as QCO and `jeff` do not have full feature parity yet.

    Known limitations:

    - Only specific `CustomOp`s are currently supported
    - Pauli-product rotations support XX, YY, ZZ, ZX and XZ
    - The entry function must have a single block ending in `func.return`
    - Mutable classical-register arguments in helper functions are not supported
    - Live old or duplicate array operands across mutating control-flow regions require numeric literals or zero arrays

    Only the entry point remains public. Calls use `func.call`, since `jeff`
    does not declare unitarity. A caller allocates fresh destinations and
    constructs returned views. Helpers borrow the underlying wires in order.
    Work on either side of a view can remain in separate shared functions.
    Allocation sizes must be computable by the caller without side effects.

    Moving a qubit to another slot uses a slice of length one. A fresh qubit
    that replaces a discarded one becomes a reset of that qubit. Fill each hole at its original offset with a slice
    of the same length or release the remaining qubits.
    Multiple open slices require disjoint constant bounds.

    Positive-width Boolean arrays become CBit registers. Other static arrays
    use stack memrefs, except that programs with other array arguments or
    results retain tensors. Copies preserve older live values; loop-carried
    memrefs must keep their incoming storage.

    Both `free` and `freeZero` end the lifetime of a qubit or register.
    Destructive measurement becomes a measurement followed by a sink.

    A `jeff.qubit_alloc` with `mqt.static_site` metadata becomes a static qubit
    with the given site ID. Static sites must be distinct and allocated in the
    entry block. Module `mqt.layout` metadata restores placement and routing.
  }];

  let options = [Option<
      "discardLayout", "discard-layout", "bool", "false",
      "Validate and discard the layout before layout-invalidating transforms">];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::func::FuncDialect", "mlir::cbit::CBitDialect",
                           "mlir::math::MathDialect", "mlir::mqt::MQTDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::bufferization::BufferizationDialect",
                           "mlir::tensor::TensorDialect",
                           "mlir::qco::QCODialect",
                           "mlir::qtensor::QTensorDialect",
  ];
}
