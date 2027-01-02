---
tocdepth: 3
---

```{include} Dialects/MQTDialect.md

```

## C++ parameter helpers

The source-tree header `mqt/Dialect/MQT/Utils/Parameters.h` provides
`mlir::mqt::FloatParameter` and `mlir::mqt::FloatExpression` for C++ builders.
`FloatParameter` accepts either a host `double` or an MLIR `f64` SSA value, so a
builder can use the same interface for constants and values computed by the
program.

`FloatExpression` builds `f64` arithmetic and folds known constants through an
MLIR builder. The builder must outlive its expressions, and operands must
dominate its insertion point. These helpers handle arithmetic; QCO's rotation
utilities handle angle normalization and phase conventions.

## Fixed-width angles

MQT Core represents a fixed angle as a signless MLIR integer `iN` with
$1 \le N \le 52$. The unsigned value $k$ counts ticks of $2^{-N}$ turns. The
producer chooses this interpretation. An integer width alone does not identify
an angle. Use SSA values for locals, `scf` arguments and results for control
flow, and `memref<...xiN>` for addressable storage.

Use wrapping `arith` operations for addition, subtraction, negation, and integer
multiplication. Compare ticks and divide by nonzero integers as unsigned values.
Widen to the larger angle width before combining operands.

`mlir::mqt::ProgramBuilder::fixedAngleCast` widens by zero extension and a left
shift. Narrowing rounds to the nearest tick, breaking ties toward the even tick
and wrapping at one turn. For example, 15 four-bit ticks become zero three-bit
ticks. Convert finite constant radians using the same rounding rule, with
binary64 $2\pi$ as one turn.

QC and QCO gates still take `f64` radians. At that boundary, the builder
converts the unsigned count with `arith.uitofp` and multiplies by $2\pi / 2^N$.
This convention applies only to fixed-angle values. A gate such as a controlled
rotation can distinguish a full turn from zero.

## Compilation seed

`mqt.compilation_seed` is a signless `i64` module attribute used by the compiler
while running passes. Its bits encode an unsigned 64-bit seed and override
pass-local seeds, including passes on nested modules. An outer override takes
precedence. The driver restores the original attribute after compilation; crash
reproducers retain the effective value as input metadata.

## Qubit inputs

The unit attribute `mqt.arbitrary_qubit_inputs` on a module tells passes to
treat program qubits as having unknown initial states. Setting
`qubits_initially_zero=False` on a QC or QCO program adds this attribute. Nested
pipelines inherit the restriction. Copies, conversions between QC and QCO, MLIR
files, and crash reproducers retain the attribute. A successful compilation with
`CompilationOptions(qubits_initially_zero=False)` also records it on the
resulting program.

## Staged target compilation

`mqt.target_env` holds the physical target and payload specification. When
`mqt-target-prepare` restricts placement to a subset of sites, its
`routing_target` field describes the target used by the compilation passes.
`mqt-target-finalize` clears that field for execution. See
{doc}`target_compilation` for the pass sequence.

## Passes

See {doc}`Transforms` for shared metadata and modifier passes.
