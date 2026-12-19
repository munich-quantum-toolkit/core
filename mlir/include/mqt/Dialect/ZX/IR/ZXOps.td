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
include "mlir/IR/OpAsmInterface.td"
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

    The dialect uses Z spiders. To represent an X spider, change its color
    to Z and toggle the Hadamard on every incident wire. For example, an X
    rotation has the same scalar and spider as a Z rotation, with a
    Hadamard edge on either side of the spider.

    This diagram represents a rotation about Z by `theta`.
    The spider contributes the diagonal matrix `diag(1, exp(i * theta))`.
    The scalar supplies the global phase `exp(-i * theta / 2)`.

    ```text
    zx.diagram params ["theta"] phase(-theta/2) {
      %in = zx.input 0
      %z = zx.z(theta)
      %out = zx.output 0
      zx.edge %in - %z
      zx.edge %z - %out
    }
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

def ZX_Literal
    : ConfinedAttr<
          F64Attr, [AttrConstraint<CPred<"::llvm::cast<::mlir::FloatAttr>($_"
                                         "self).getValue().isFiniteNonZero()">,
                                   "that is finite and nonzero">]>;

// A folded sum may have no exact binary64 representation. A finite binary64
// value spans at most 2098 bits in units of 2^-1074. Allow an i64 factor.
def ZX_ExactSum
    : ConfinedAttr<
          SignlessIntegerAttrBase<I<2176>, "exact sum in units of 2^-1074">,
          [AttrConstraint<CPred<"!::llvm::cast<::mlir::IntegerAttr>($_self)."
                                "getValue().isZero()">,
                          "that is nonzero">]>;
def ZX_RadianOffset : AnyAttrOf<[ZX_Literal, ZX_ExactSum]>;

def DiagramOp : ZXOp<"diagram", [GraphRegionNoTerminator, IsolatedFromAbove,
                                 NoRegionArguments]> {
  let summary = "A ZX tensor network with ordered boundaries and a scalar";
  let description = [{
    A diagram denotes the contraction of the spiders and edges in its graph
    region, multiplied by `sqrt(2)^sqrt2_power * exp(i * scalar_angle)`.
    Input and output indices each run from zero without gaps. Every boundary
    has exactly one incident edge. The two boundary counts may differ.

    The optional `params` list declares distinct, nonempty real parameter
    IDs, including unused parameters. Phases refer to them by ID. Quote
    IDs containing special characters, such as `"mqt:17"`. Bare `pi` means
    the mathematical constant. Write `"pi"` for a parameter with that ID.

    The scalar angle is the sum of `phase(...)` and half the `half_rad`
    offset. The scalar uses multiples of π/8 and half-integer parameter
    coefficients, so a rotation can contribute half its angle exactly.
    The scalar angle and `sqrt2_pow` default to zero.

    The `half_rad` offset takes a finite, nonzero binary64 literal.
    The stored bits specify an exact number of radians, distinct from
    an ideal multiple of π. Omit a zero offset. When a folded sum cannot
    be represented by one binary64 value, the exact fallback is a signed
    two's-complement `i2176` count of units of `2^-1074` radians.
    Apply the factor of one half to `half_rad` after decoding the offset.
  }];

  let arguments = (ins DefaultValuedAttr<StrArrayAttr, "{}">:$signature,
      SI64Attr:$scalar_pi_eighths, DictionaryAttr:$scalar_coefficients,
      DefaultValuedAttr<SI64Attr, "0">:$sqrt2_power,
      OptionalAttr<ZX_RadianOffset>:$scalar_radian_offset);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = [{
    (`params` $signature^)? (`sqrt2_pow` $sqrt2_power^)?
    `` custom<Phase>($scalar_pi_eighths, $scalar_coefficients, "true") (`half_rad` $scalar_radian_offset^)?
    $body attr-dict
  }];
  let hasRegionVerifier = 1;
}

class ZXBoundaryOp<string mnemonic>
    : ZXOp<mnemonic, [HasParent<"DiagramOp">,
                      DeclareOpInterfaceMethods<
                          OpAsmOpInterface, ["getAsmResultNames"]>]> {
  let results = (outs ZX_NodeType:$node);
  let arguments = (ins I64Attr:$index);
  let assemblyFormat = "$index attr-dict";
}

def InputOp : ZXBoundaryOp<"input"> {
  let summary = "A diagram input at a zero-based boundary index";
}

def OutputOp : ZXBoundaryOp<"output"> {
  let summary = "A diagram output at a zero-based boundary index";
}

def ZSpiderOp : ZXOp<"z", [HasParent<"DiagramOp">]> {
  let results = (outs ZX_NodeType:$node);
  let summary = "A Z spider with an exact affine phase";
  let description = [{
    For incident wires, the tensor is the sum of the all-zero basis tensor
    and the all-one basis tensor weighted by `exp(i * angle)`. A spider
    without incident edges contributes the scalar `1 + exp(i * angle)`.

    A bare `zx.z` has zero phase. For example,
    `zx.z(pi/4 + theta - 2*phi) half_rad 0.25` adds 0.125 radians to the
    indicated symbolic phase. Use multiples of π/8 and half-integer
    parameter coefficients. The alternate input spelling `rad` uses whole
    radians. Each phase may mention each parameter and π once.
    Omitted terms have coefficient zero.
  }];

  let arguments = (ins SI64Attr:$pi_eighths, DictionaryAttr:$coefficients,
      OptionalAttr<ZX_RadianOffset>:$radian_offset);
  let assemblyFormat = [{
    `` custom<Phase>($pi_eighths, $coefficients, "false") custom<SpiderOffset>($radian_offset) attr-dict
  }];
}

def EdgeOp : ZXOp<"edge", [HasParent<"DiagramOp">]> {
  let summary = "An undirected ordinary or normalized Hadamard edge";
  let description = [{
    An ordinary edge `zx.edge %a - %b` contributes an identity tensor.
    A Hadamard edge `zx.edge %a - H - %b` contributes a normalized
    Hadamard tensor. Multiple edges represent separate pairs
    of tensor indices even when they connect the same vertices. A loop
    contributes two incidences at its vertex.
  }];

  let arguments = (ins ZX_NodeType:$lhs, ZX_NodeType:$rhs, UnitAttr:$hadamard);
  let assemblyFormat = "$lhs `-` (`H` $hadamard^ `-`)? $rhs attr-dict";
}

#endif // MQT_DIALECT_ZX_IR_ZXOPS_TD
