// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

include "mlir/Pass/PassBase.td"

def QCOToJeff : Pass<"qco-to-jeff", "mlir::ModuleOp"> {
  let summary = "Convert QCO operations to `jeff` operations";

  let description = [{
    This pass converts all operations from the QCO dialect to their equivalent operations in the `jeff` dialect.
    It ensures that the returned module is a valid `jeff` module that can be serialized.

    The pass removes unreachable private functions before checking helper
    signatures. It preserves calls to defined single-block functions. Helpers
    cannot take mutable classical registers as arguments. Unitary calls
    inside quantum modifiers must be expanded with `unroll-modifiers` first.
    Controls, inverses and constant integer powers can nest in any order.
    Each modifier must contain one unitary that consumes all body arguments
    in order. Use `canonicalize` to drop idle targets and put the others
    in gate order.

    The pass multiplies the exponents and stores the magnitude of the final
    product as the gate power, which must fit in eight bits. Each inverse
    and each negative exponent toggles the adjoint flag. A zero exponent
    makes the combined power zero regardless of its position in the chain.

    The pass lowers SCF and QCO index switches to nested Boolean branches
    for round trips through the `jeff` importer. Switch expansion is limited
    to a total control-flow nesting depth of 256.

    The pass decomposes gates with more than 255 controls for binary export.
    It reports an error if an oversized control count remains or the
    decomposition is incompatible with the attached target.

    Fixed-size contiguous classical stack arrays become flat `jeff` arrays in
    row-major order. Views and copies are normalized before conversion;
    residual runtime safety assertions are rejected. Array lengths must fit
    signed i32. Output snapshots must preserve their rank and element width.
    Only rank-one arrays of 8-, 16-, 32-, or 64-bit integers and 64-bit
    floats round-trip as OpenQASM array results. Helpers that borrow ranked
    arrays are inlined before view normalization to preserve aliases and
    writes. The pass rejects remaining helpers that borrow arrays because
    `jeff` has no reference-array ABI.

    Fully accessed local registers can become individual wires when every
    index is constant and the register stays in one block. A measurement
    consumes its qubit when only a sink follows it. Other releases use
    `free` unless the qubit is known to be zero. Completed bit registers can
    be assembled in result order or encoded as literals.

    Each static qubit uses a `jeff.qubit_alloc` with its site ID stored as
    decimal text in `mqt.static_site` metadata. Module `mqt.layout` metadata preserves placement and routing.
  }];

  let dependentDialects = ["mlir::func::FuncDialect", "mlir::jeff::JeffDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::affine::AffineDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::scf::SCFDialect", "mlir::qco::QCODialect",
                           "mlir::qtensor::QTensorDialect"];
}
