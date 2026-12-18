// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MQT_DIALECT_ZX_IR_ZXOPS_TD
#define MQT_DIALECT_ZX_IR_ZXOPS_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/RegionKindInterface.td"

def ZXDialect : Dialect {
  let name = "zx";
  let cppNamespace = "::mlir::zx";
  let useDefaultTypePrinterParser = 1;

  let summary = "ZX-calculus diagrams with exact affine phases";
  let description = [{
    A ZX diagram describes a linear map. Vertices are SSA values of type
    `!zx.node`. Edges connect vertices in an unordered graph, so a vertex
    may appear after its first use. Boundary indices determine the order
    of inputs and outputs independently of the order of operations.

    For example, this diagram represents a rotation about Z by `theta`.
    The spider contributes the diagonal matrix `diag(1, exp(i * theta))`.
    The scalar supplies the global phase `exp(-i * theta / 2)`.

    ```text
    zx.diagram {
      %in = zx.input 0
      %z = zx.spider [0, 1]
      %out = zx.output 0
      zx.edge %in, %z
      zx.edge %z, %out
    } {signature = ["theta"], scalar_phase = array<i64: 0, -1>,
       sqrt2_power = 0 : si64}
    ```

    To use the dialect from C++, link `MLIRZXDialect` and call
    `context.loadDialect<mlir::zx::ZXDialect>()` on your MLIR context.
  }];
}

def ZX_NodeType
    : TypeDef<ZXDialect, "Node">,
      BuildableType<"::mlir::zx::NodeType::get($_builder.getContext())"> {
  let mnemonic = "node";
  let summary = "A vertex handle in a ZX diagram";
}

// Graph structure contributes to the tensor even if an operation has no SSA
// users. Only a ZX rewrite may remove such a contribution.
class ZXOp<string mnemonic, list<Trait> traits = []>
    : Op<ZXDialect, mnemonic, traits>;

// A finite binary64 value needs up to 2098 magnitude bits in units of
// 2^-1074. Leave room for signed sums and products by i64 coefficients.
def ZX_RadianOffset
    : ConfinedAttr<
          SignlessIntegerAttrBase<I<2176>, "signed radian offset (i2176)">,
          [AttrConstraint<CPred<"!::llvm::cast<::mlir::IntegerAttr>($_self)."
                                "getValue().isZero()">,
                          "that is nonzero">]>;

def DiagramOp : ZXOp<"diagram", [GraphRegionNoTerminator, IsolatedFromAbove,
                                 NoRegionArguments]> {
  let summary = "A ZX tensor network with ordered boundaries and a scalar";
  let description = [{
    A diagram denotes the contraction of the spiders and edges in its graph
    region, multiplied by `sqrt(2)^sqrt2_power * exp(i * scalar_angle)`.
    Input and output indices each run from zero without gaps. Every boundary
    has exactly one incident edge. The two boundary counts may differ.

    Each signature entry names a distinct real parameter by its nonempty ID.
    The first entry of `scalar_phase` counts units of π/8. Each subsequent
    entry multiplies the corresponding parameter by that integer divided
    by two. The optional `scalar_radian_offset` counts units of `2^-1075`
    radians. These half steps preserve the global phase of rotations.

    Both radian offsets are signed two's-complement integers of type
    `i2176`. They preserve binary64 literals separately from ideal multiples
    of π. Omit an offset if it is zero.
  }];

  let arguments = (ins StrArrayAttr:$signature, DenseI64ArrayAttr:$scalar_phase,
      SI64Attr:$sqrt2_power,
      OptionalAttr<ZX_RadianOffset>:$scalar_radian_offset);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$body attr-dict";
  let hasRegionVerifier = 1;
}

class ZXBoundaryOp<string mnemonic> : ZXOp<mnemonic, [HasParent<"DiagramOp">]> {
  let arguments = (ins I64Attr:$index);
  let results = (outs ZX_NodeType:$node);
  let assemblyFormat = "$index attr-dict";
}

def InputOp : ZXBoundaryOp<"input"> {
  let summary = "A diagram input at a zero-based boundary index";
}

def OutputOp : ZXBoundaryOp<"output"> {
  let summary = "A diagram output at a zero-based boundary index";
}

def SpiderOp : ZXOp<"spider", [HasParent<"DiagramOp">]> {
  let summary = "A Z spider with an exact affine phase";
  let description = [{
    For incident wires, the tensor is the sum of the all-zero basis tensor
    and the all-one basis tensor weighted by `exp(i * angle)`. The first
    entry of `phase` counts units of π/4. The remaining entries are integer
    coefficients of the parameters in signature order. The optional
    `radian_offset` counts units of `2^-1074` radians. A spider
    without incident edges contributes the scalar `1 + exp(i * angle)`.
  }];

  let arguments = (ins DenseI64ArrayAttr:$phase,
      OptionalAttr<ZX_RadianOffset>:$radian_offset);
  let results = (outs ZX_NodeType:$node);
  let assemblyFormat = "$phase attr-dict";
}

def EdgeOp : ZXOp<"edge", [HasParent<"DiagramOp">]> {
  let summary = "An undirected ordinary or normalized Hadamard edge";
  let description = [{
    Each edge contributes an identity tensor or, with the Hadamard modifier,
    a normalized Hadamard tensor. Multiple edges represent separate pairs
    of tensor indices even when they connect the same vertices. A loop
    contributes two incidences at its vertex.
  }];

  let arguments = (ins ZX_NodeType:$lhs, ZX_NodeType:$rhs, UnitAttr:$hadamard);
  let assemblyFormat = "$lhs `,` $rhs (`hadamard` $hadamard^)? attr-dict";
}

#endif // MQT_DIALECT_ZX_IR_ZXOPS_TD
