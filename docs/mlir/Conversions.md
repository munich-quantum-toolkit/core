# Conversions

## Classical Register Conversion

```{include} Conversions/CBitToMemRef.md

```

## Internal Conversions

```{include} Conversions/QCToQCO.md

```

```{include} Conversions/QCOToQC.md

```

## QCO to ZX

Use `mlir::zx::convertToZX` to obtain a [ZX diagram](ZX.md) for a coherent QCO
function. Link `MLIRQCOToZX` and include `mqt/Conversion/QCOToZX/QCOToZX.h`. The
returned diagram shares the function's MLIR context and owns its graph.
Conversion leaves the source unchanged. On failure it emits a diagnostic and
returns a null handle.

The function must have one block and return exactly its scalar qubit arguments
in order. A SWAP exchanges the states on two wires. The boundary indices still
follow argument order. The conversion accepts Id, H, X, Y, Z, S, Sdg, T, Tdg,
SX, SXdg, P, RX, RY, RZ, R, U, U2, SWAP, a single control on X or Z, barriers
and global phases. Lower calls, control flow and other gates first. Allocations,
static sites, registers, resets and measurements are outside this interface.

For example, the following function contributes the spider `zx.z(pi/4 + theta)`
and the scalar `phase(-theta/2)`. Omitting the scalar would change the result if
the function were later controlled.

```mlir
func.func @rotate(%theta: f64 {mqt.input_name = "theta"},
                  %q: !qco.qubit) -> !qco.qubit {
  %t = qco.t %q : !qco.qubit
  %r = qco.rz(%theta) %t : !qco.qubit
  return %r : !qco.qubit
}
```

All `f64` arguments, including unused ones, declare real parameters. An
`mqt.input_id` identifies a parameter by its unsigned hexadecimal value with the
reserved prefix `mqt:`. Otherwise `mqt.input_name` supplies the identity. Finite
`f64` constants denote their exact values in radians. Addition, subtraction,
negation and multiplication by integral `f64` literals in the signed 64-bit
range use exact real arithmetic. This interpretation does not model rounding
after each floating-point operation. Conversion fails if a required phase
coefficient or radian offset exceeds the [dialect's bounds](ZX.md).

## `jeff` Conversions

```{include} Conversions/QCOToJeff.md

```

```{include} Conversions/JeffToQCO.md

```

## QIR Conversions

```{include} Conversions/QCToQIR.md

```
