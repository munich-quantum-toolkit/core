// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MLIR_DIALECT_QTENSOR_IR_QTENSOROPS_TD
#define MLIR_DIALECT_QTENSOR_IR_QTENSOROPS_TD

include "mqt/Dialect/QCO/IR/QCOTypes.td"
include "mqt/Dialect/QTensor/IR/QTensorDialect.td"

include "mlir/IR/OpBase.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/Interfaces/InferIntRangeInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/ShapedOpInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/TilingInterface.td"

//===----------------------------------------------------------------------===//
// Base Operation Classes
//===----------------------------------------------------------------------===//

class QTensorOp<string mnemonic, list<Trait> traits = []>
    : Op<QTensorDialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// Type Constraints
//===----------------------------------------------------------------------===//

def Static1DQubitTensor
    : Type<And<[1DTensorOf<[QubitType]>.predicate, HasStaticShapePred]>,
           "Tensor must be statically shaped and elements must be of qubit "
           "type">;

//===----------------------------------------------------------------------===//
// Operations
//===----------------------------------------------------------------------===//

def AllocOp
    : QTensorOp<"alloc", [MemoryEffects<[MemAlloc]>,
                          DeclareOpInterfaceMethods<
                              OpAsmOpInterface, ["getAsmResultNames"]>]> {
  let summary = "Tensor alloc operation";
  let description = [{
        Allocates a one-dimensional qubit tensor with the given size and returns the allocated tensor.
        The qubits are initialized to the |0> state. If the size is a constant the resulting tensor has a static size,
        otherwise the tensor has a dynamic size.

        Example:
        ```mlir
        %qtensor = qtensor.alloc(%c3) : tensor<3x!qco.qubit>
        ```
    }];

  let arguments = (ins Index:$size);
  let results = (outs 1DTensorOf<[QubitType]>:$result);
  let assemblyFormat = "`(`$size`)` attr-dict `:` type($result)";

  let builders = [OpBuilder<(ins "Value":$size)>];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def DeallocOp : QTensorOp<"dealloc", [MemoryEffects<[MemFree]>]> {
  let summary = "Deallocate a tensor";
  let description = [{
        This operation deallocates the tensor and the values it holds, releasing its resources.
        Qubits that were extracted but not inserted again need to be deallocated separately.

        Example:
        ```mlir
        qtensor.dealloc %tensor : tensor<3x!qco.qubit>
        ```
    }];

  let arguments = (ins 1DTensorOf<[QubitType]>:$tensor);
  let assemblyFormat = "$tensor attr-dict `:` type($tensor)";
}

def FromElementsOp
    : QTensorOp<
          "from_elements",
          [MemoryEffects<[MemAlloc]>,
           DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>,
           TypesMatchWith<
               "operand types match result element type", "result", "elements",
               "SmallVector<Type>("
               "cast<RankedTensorType>($_self).getNumElements(), "
               "cast<RankedTensorType>($_self).getElementType())">]> {
  let summary = "Create a tensor from a range of values";
  let description = [{
        This operation consumes the input qubits and groups them into a new
        one-dimensional tensor. Each tensor has its own lifetime, even when
        empty. The operation allocates no new qubits.

        Example:
        ```mlir
        %tensor = qtensor.from_elements %q0, %q1, %q2 : tensor<3x!qco.qubit>
        ```
    }];

  let arguments = (ins Variadic<QubitType>:$elements);
  let results = (outs Static1DQubitTensor:$result);
  let assemblyFormat = "$elements attr-dict `:` type($result)";

  let builders = [
      // Special case builder for when `elements` has size >=1.
      OpBuilder<(ins "ValueRange":$elements)>];
}

def SplitOp : QTensorOp<"split", [Pure]> {
  let summary = "Partition a qubit tensor at an index";
  let description = [{
    Consume a complete tensor and return its prefix and suffix in order.
    The index is the prefix length and must lie between zero and the tensor
    length, inclusive. Either output can be empty. No qubits are allocated.
    Each result has its own linear lifetime.
  }];
  let arguments = (ins 1DTensorOf<[QubitType]>:$tensor, Index:$index);
  let results = (outs 1DTensorOf<[QubitType]>:$left,
      1DTensorOf<[QubitType]>:$right);
  let assemblyFormat = [{
    $tensor `[` $index `]` attr-dict `:` type($tensor) `->` type(results)
  }];
  let builders = [OpBuilder<(ins "Value":$tensor, "Value":$index)>];
  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
}

def JoinOp : QTensorOp<"join", [Pure]> {
  let summary = "Concatenate two qubit tensors in operand order";
  let description = [{
    Consume two complete tensors and return the wires of the left operand
    followed by the wires of the right operand. The result owns all slots.
    Joining does not allocate qubits or apply gates.
  }];
  let arguments = (ins 1DTensorOf<[QubitType]>:$left,
      1DTensorOf<[QubitType]>:$right);
  let results = (outs 1DTensorOf<[QubitType]>:$result);
  let assemblyFormat = [{
    $left `,` $right attr-dict `:` functional-type(operands, results)
  }];
  let builders = [OpBuilder<(ins "Value":$left, "Value":$right)>];
  let extraClassDeclaration = [{
    /// Return the original tensor for an ordered split and rejoin.
    Value getRejoinedTensor();
  }];
  let hasVerifier = 1;
  let hasCanonicalizeMethod = 1;
}

def ExtractOp
    : QTensorOp<
          "extract",
          [Pure,
           DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>,
           TypesMatchWith<"result type matches element type of tensor",
                          "tensor", "result",
                          "cast<TensorType>($_self).getElementType()">,
           TypesMatchWith<"returned tensor type matches input tensor", "tensor",
                          "out_tensor", "$_self">]> {
  let summary = "Extract element from tensor";
  let description = [{
        Consume a tensor and return its qubit at the given index together with
        the remaining tensor. The index must be in bounds and its slot must not
        already be extracted. Restore the updated qubit to the same slot before
        passing the complete tensor through a helper or region boundary.

        Example:
        ```mlir
        %outTensor, %q0 = qtensor.extract %tensor[%c0] : tensor<4x!qco.qubit>
        ```
    }];

  let arguments = (ins 1DTensorOf<[QubitType]>:$tensor, Index:$index);
  let results = (outs 1DTensorOf<[QubitType]>:$out_tensor, QubitType:$result);
  let assemblyFormat = "$tensor `[` $index `]` attr-dict `:` type($tensor)";

  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def InsertOp
    : QTensorOp<
          "insert",
          [Pure,
           DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>,
           TypesMatchWith<"result type matches type of dest", "dest", "result",
                          "$_self">,
           TypesMatchWith<"scalar type matches element type of dest", "dest",
                          "scalar",
                          "cast<TensorType>($_self).getElementType()">]> {
  let summary = "Insert element into tensor";
  let description = [{
        Consume an extracted qubit and the remaining tensor, restoring the
        qubit to its original slot. The index must be in bounds and identify
        that slot. Insertion preserves qubit identity; it cannot move a qubit
        between slots or replace another qubit. Dynamic index equality is a
        program precondition.

        Example:
        ```mlir
        %newTensor = qtensor.insert %q0 into %tensor[%c0] : tensor<3x!qco.qubit>
        ```
    }];

  let arguments = (ins QubitType:$scalar, 1DTensorOf<[QubitType]>:$dest,
      Index:$index);
  let results = (outs 1DTensorOf<[QubitType]>:$result);
  let assemblyFormat = [{
        $scalar `into` $dest `[` $index `]` attr-dict `:` type($dest)
    }];

  let extraClassDeclaration = [{
    /// Return whether this insert may fold or commute with an extract.
    [[nodiscard]] bool maySimplifyAccess();
  }];
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

#endif // MLIR_DIALECT_QTENSOR_IR_QTENSOROPS_TD
