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
follow argument order.

The conversion accepts all named QCO gates, including their controlled and
adjoint forms, and modifiers with literal integer powers. It also accepts
barriers, delays and global phases. Use DD verification for arbitrary dense
matrices and fractional powers. Their numerical evaluation does not supply the
exact phases required here. Allocations, static sites, registers, resets and
measurements are outside this standalone interface.

The conversion follows direct, nonrecursive `func.call` and `qco.call`
operations in the enclosing module. Each callee must have one block and return
its qubits in order. Helpers can take and return integers, indices and `f64`
angles. The caller supplies their values, so only the selected function declares
parameters.

The bounds and positive step of an `scf.for` loop must be known when the
conversion reaches it. An inner bound can depend on an outer induction variable.
Pass qubits as iteration arguments. The loop can also carry and yield integers,
indices and angles. A `qco.if` can yield the same types when its condition is
known, for example from a constant table. Measurement feedback remains
unsupported.

The conversion visits the body once per iteration and builds the graph without
unrolling the source IR. Each block entry and non-terminator operation costs one
step. The standalone conversion allows 1,000,000 steps and 64 active calls,
including the selected function. The same depth bound limits nested modifier
regions, and the step budget also limits repetition and conjunction expansion.
For a single gate with a known period, the conversion reduces the exponent
before expanding the power. It lowers $T^{8k-1}$ to a single $T^\dagger$.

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
range use exact real arithmetic. The conversion does not round intermediate
results to `f64`.

The compiler can fuse two rotations by adding their reduced quarter angles. For
example, with $r(x) = \arctan(\tan(x/4))$, the angle $4(r(a) + r(b))$ agrees
with $a + b$ modulo $4\pi$. This preserves the rotation including its global
phase. At a tangent pole, either limiting value gives the same rotation.

The conversion tracks the period through `atan(tan(x))`, division by two or four
and multiplication by $\pm 1/2$. A constant angle can be halved repeatedly while
the result fits the exact offset. This covers the controlled phases in a quantum
Fourier transform. At a gate, the angle must be known modulo $4\pi$. A global
phase can use half units because its period is $2\pi$.

Read dense tables only at known, in-bounds indices. For concrete computations
such as integer-to-float casts, square roots, cosines, inverse tangents and
products or quotients outside the exact rules above, the conversion uses MLIR's
folded constants. Each concrete angle rounds once on entry to such a
computation, to the nearest `f64` with ties to even. Inputs and results must be
finite. Each `f64` result becomes a literal angle. Unresolved expressions,
violations of integer no-wrap assumptions and values outside the
[dialect's bounds](ZX.md) fail conversion.

## `jeff` Conversions

```{include} Conversions/QCOToJeff.md

```

```{include} Conversions/JeffToQCO.md

```

## QIR Conversions

```{include} Conversions/QCToQIR.md

```
