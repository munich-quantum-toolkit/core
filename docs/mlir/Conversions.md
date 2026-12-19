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
and global phases. Allocations, static sites, registers, resets and measurements
are outside this interface.

The conversion follows direct, nonrecursive `func.call` and `qco.call`
operations in the enclosing module. Each callee must have one block and return
its qubits in order. Helpers can take and return `f64` angles. The caller
supplies their values, so only the selected function declares parameters.

A counted `scf.for` loop needs constant bounds and a positive constant step.
Pass qubits as iteration arguments. The loop can also carry and yield angles.
The conversion visits the body once per iteration and builds the graph without
unrolling the source IR. Each block entry and non-terminator operation costs one
step. The standalone conversion allows 1,000,000 steps and 64 active calls,
including the selected function.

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
