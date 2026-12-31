# OpenQASM input and output

MQT Core accepts OpenQASM as a compiler input and can export structured programs
from the QC dialect as OpenQASM 2 or 3.

The [OpenQASM specification](https://openqasm.com/index.html) defines the
language. This page describes the subset supported by MQT Core.

## Import OpenQASM

The frontend parses and validates the source before translating it directly to
QC. The C++ compiler API accepts strings and files:

```cpp
auto fromString = mlir::QCProgram::fromOpenQASMString(source);
auto fromFile = mlir::QCProgram::fromOpenQASMFile("program.qasm");
```

The lower-level `mlir::qc::translateOpenQASMToQC` importer accepts
`OpenQASMImportOptions`. Its `gatePolicy` field selects strict or MQT
compatibility mode.

Python provides the corresponding constructors:

```python
from mqt.core.mlir import QCProgram

from_string = QCProgram.from_openqasm_str(source)
from_file = QCProgram.from_openqasm_file("program.qasm")
qiskit_circuit = QCProgram.from_openqasm_str(source).to_qiskit()
```

Python convenience functions such as `compile_program` recognize OpenQASM source
strings by the `OPENQASM` header. For versionless source, construct a
`QCProgram` with `from_openqasm_str` first. The explicit constructors and
`.qasm` file imports accept versionless input directly.

`mqt-core compile` recognizes `.qasm` files automatically. Use
`--input-format=openqasm` when the filename does not identify the format:

```console
mqt-core compile program.qasm
mqt-core compile --input-format=openqasm program.txt
```

The generated entry function is named `main`, or `mqt.entry` when a source
function is named `main`. It is identified by `mqt.entry_point`, not by its
name. The dot keeps the fallback name outside OpenQASM's identifier syntax.
Export preserves legal custom gate names, including names beginning `_mqt_`.

The default output checkpoint is `--emit=qc`, which emits QC MLIR after the
default compiler pipeline. Use `--emit=qc-import` to inspect the imported QC
before cleanup or QCO optimization. MLIR is the representation shared by the QC,
QCO, and `jeff` dialects, so each output checkpoint names its dialect.

### Input support

The frontend accepts OpenQASM 2 and 3 minor versions optimistically, assuming
that later minor releases preserve existing constructs. Unsupported syntax still
fails. Export supports OpenQASM 2.0, 3.0, and 3.1. The OpenQASM 3 header is
`OPENQASM 3;` unless the program uses `switch` or the target requires 3.1. This
includes switches generated from indexed tables.

| OpenQASM concept           | Support and restrictions                                                                                                                                                                                                                                           |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Versions and includes      | Versionless input and versions 2.0, 3.0, and 3.1 are accepted within the supported subset below. `stdgates.inc`, `qelib1.inc`, and nested textual includes are supported.                                                                                          |
| Classical types            | MQT Core supports `bit`, `bool`, `int`, `uint`, `float`, and `angle`. Integer widths range from 1 to 64 bits, angle widths from 1 to 52 bits. Only `float[64]` is supported for floats. Complex values and aliases are unsupported.                                |
| Inputs                     | Global `input float name;` and `input float[64] name;` become named `f64` entry-point arguments in declaration order. Other input types and widths are diagnosed; names beginning `_mqt_` are reserved. Inputs are not implicit outputs.                           |
| Outputs                    | Explicit `output` declarations are preserved in source order. Without explicit outputs, global runtime scalars other than angles and all global bit registers become outputs.                                                                                      |
| Gates                      | Language gates, the standard libraries, custom gates, broadcasting, and `inv`, `ctrl`, `negctrl`, and `pow` modifiers are supported. Custom definitions remain private QC functions instead of being expanded at every use. Recursive custom gates are rejected.   |
| Quantum statements         | Measurement, reset, barrier, and OpenQASM 3 delays with literal or named durations are supported. A program can use either program qubits or physical qubits.                                                                                                      |
| Expressions                | Scalar arithmetic, comparisons, Boolean expressions, and the supported math functions are type checked before translation. Initialized bit registers support `~`, `&`, `\|`, `^`, `<<`, `>>`, `popcount`, `rotl`, and `rotr`.                                      |
| Structured control         | `if`, `switch`, supported range-based `for`, and `while`. `break` exits the innermost enclosing loop; `continue` advances to its next iteration. Both may appear inside conditional and switch bodies.                                                             |
| Dynamic indexing           | Classical bit and array indices can be dynamic and must remain in bounds. A nonconstant qubit index must be a proven affine expression as described below.                                                                                                         |
| Classical arrays           | Global, fixed-size arrays of `bool`, `int`, `uint`, `float`, and `angle`, with up to seven dimensions and the scalar widths above.                                                                                                                                 |
| Unsupported language areas | `extern`, calibrations, duration arithmetic, and other array forms are diagnosed.                                                                                                                                                                                  |

Quantum `def` subroutines borrow one or more qubits or registers from the
caller. Use `qubit` for a single qubit and `qubit[N]` for a register of fixed
positive width, including `qubit[1]`. Pass a whole register by name and a single
qubit by name or index. MQT Core must be able to prove that no two arguments
share a qubit. Register slices and concatenations are unsupported.

```openqasm3
OPENQASM 3;
include "stdgates.inc";
def entangle(qubit control, qubit[2] pair) {
  h control;
  cx control, pair[1];
}
qubit[3] source;
qubit[2] target;
entangle(source[0], target);
```

Define each subroutine at global scope before calling it. Quantum subroutines
can call earlier gates and subroutines, use local classical variables, and
measure or reset their arguments. They cannot declare local qubits, capture
mutable globals, take classical parameters, return values, or recurse.

Classical `def` subroutines support by-value `bool`, `int[N]`, `uint[N]`,
`float[64]`, and `bit[N]` parameters and one optional result. For example,
`def increment(int x) -> int { return x + 1; }` can be called as
`int value = increment(4);`. Definitions must precede calls; recursion is
unsupported. Bodies can use local classical variables, structured control flow,
global constants, and earlier subroutines, but cannot capture mutable globals or
contain quantum statements. Bit arguments are independent local copies. A
value-returning function must end with a top-level `return`; void functions can
omit it. Early or nested returns and runtime scalar `angle` signatures are
diagnosed.

Array parameters borrow caller storage with `readonly array[int, 3] values` or
`mutable array[int, #dim = 1] values`. Explicit dimensions must match at compile
time; `#dim` fixes the rank while lengths can vary at runtime. Both forms retain
slice strides and rank reductions, and support `sizeof` and nested calls.
References cannot escape through returns. Array declarations remain global-only;
passing a reference does not copy its elements. The supported element types and
widths are the same as for global arrays, including `angle`. Statically empty
slices require all retained lengths to be known at compile time.

All selected elements must be initialized before a call, including mutable
arguments. Calls preserve these initialization facts; they do not establish new
facts for uninitialized storage. Readonly references cannot be written or passed
to mutable parameters. Arguments involving a mutable reference must be provably
disjoint; unresolved overlap is rejected conservatively. Runtime indices and
slices must remain in bounds, and array assignments require matching runtime
shapes, as outside subroutines.

OpenQASM 3 delays accept a literal or a named duration. Use a separate delay for
each qubit that should wait independently. A single delay on several qubits
would synchronize them, which MQT Core does not support.

```openqasm3
OPENQASM 3.0;
qubit[2] q;
duration wait_time = 10ns;
delay[wait_time] q[0];
delay[wait_time] q[1];
```

Initialize a `duration` with a nonnegative literal or a previously declared
duration in scope. A `const duration` requires a literal or another
`const duration`. MQT Core resolves names at compile time and exports literal
delays. Physical durations keep their units (`ns`, `us` or `µs`, `ms`, `s`).
Device ticks (`dt`) require an exact unsigned 64-bit count. Duration arithmetic,
reassignment, `durationof`, and duration inputs and outputs are unsupported.

OpenQASM 2 `opaque` declarations become private external functions with scalar
parameters followed by qubit operands. They cannot redeclare language primitives
or gates from an included library. OpenQASM export preserves calls to these
gates; the receiver must supply their definitions. External gate names must be
unique and must not conflict with generated gate definitions.

The importer recognizes custom gates containing unitary gate calls and
constant-range `for` loops as unitary, including nested loops and their callers.
This classification is conservative: an unclassified gate may have a unitary
quantum action. A modifier on a custom gate requires that the gate and its
callees contain no loops.

Import accepts quantum register widths from 1 through 2⁶³ − 1 and bit-register
widths from 1 through 16,777,215 (MLIR's integer-width limit). Available memory,
later compiler stages, and [export limits](#export-limitations) also constrain
usable register sizes.

### Classical arrays

Declare a classical array with `array[int[8], 3] values = {1, 2, 3};`. Arrays
have one through seven nonnegative compile-time dimensions. Nested initializer
lists must match each dimension; for example,
`array[int, 2, 3] a = {{1, 2, 3}, {4, 5, 6}};`. Zero-length dimensions are
valid. Each dimension and the total classical array element count are limited to
100,000.

Whole-array initialization (`array[int, 2, 3] b = a;`) and assignment (`b = a;`)
copy values into independent storage. Leading scalar indices select subarrays:
`array[int, 3] row = a[0];`, `a[1] = row;`, and `a[0] = a[1];`. Source and
destination must have matching remaining dimensions and element types, including
their widths. All selected source elements must be initialized. Whole-array
arithmetic, compound assignments, and whole-array inputs are unsupported. Gate
definitions can query array dimensions but cannot access array elements.

Declare an array with `output` to return its final contents. Assign its elements
after the declaration. Every element must be initialized on every path to the
end of the program. An empty array already meets this requirement. Ordinary
global arrays stay local even when there are no explicit outputs.

```openqasm3
OPENQASM 3.0;
array[int, 2] row = {4, 7};
output array[int, 2, 2] values;
values[0] = row;
values[1] = row[:-1:];
```

The result is `{{4, 7}, {7, 4}}`. QC and QCO return an independent ranked tensor
with the declared shape. The result owns a copy of the elements and remains
valid when the entry function releases its local storage.

Use inclusive ranges to select entries in any dimension: `a[1:3]`, `a[0:2:4]`,
or `a[:, 1]`. Bounds and steps may be runtime integers. Negative bounds count
from the end; omitted endpoints use the dimension's ends in the step's
direction, so `a[:-1:]` reverses it. Ranges retain dimensions; scalar indices
remove them. Constant empty ranges, zero steps, and out-of-bounds endpoints are
rejected, except a full selection of a zero-length dimension. Overlapping
assignments copy the original source values.

Runtime ranges require in-bounds endpoints, nonzero steps that fit signed i64,
matching copy shapes, and a nonempty selection in the step's direction, except
for full selections of zero-length dimensions. These are runtime preconditions;
no assertions are emitted. Runtime-selected sources must be fully initialized,
and runtime-selected destinations establish no new definite-initialization
facts.

Use `a ++ b` to concatenate arrays or slices in an initializer or assignment.
Concatenation joins the first retained dimension; element types and all
remaining dimensions must match. Chained and parenthesized concatenations,
runtime ranges, and repeated operands are supported. Assignments such as
`a = a[2:] ++ a[:1];` preserve the original source values.

`sizeof(a)` returns the first dimension's length as a `uint`; `sizeof(a, d)`
selects a zero-based, compile-time integer dimension. Subarrays and ranges are
supported, including zero-length dimensions. The query does not read array
elements, so the array need not be initialized. The queried extent is constant
when known at compile time. A runtime-sized range, such as `sizeof(a[:i])`,
returns a runtime value and cannot set a fixed array size or a `const`
initializer. Its queried range has the same bounds and step preconditions as
array copies.

Iterate a rank-one array or slice with `for int x in values { ... }`, or
`for float x in matrix[row, :-1:] { ... }`. The local variable copies each
element in selection order; writes to later elements remain visible. Bounds are
evaluated once. Empty arrays skip the body; `break` and `continue` work as in
range loops. Selected elements must be initialized, or the whole array for
runtime selections. Loop variables support scalar numeric conversions and sized
integers. An `angle` loop variable must have at least the array element width.
Its assignments must be compile-time values.

### Named inputs

Inputs share the parameter API with Qiskit programs. They remain symbolic until
bound, so a program can be inspected and transformed before choosing values:

```python
source = "OPENQASM 3.1; input float theta; qubit q; ry(theta) q;"
program = QCProgram.from_openqasm_str(source)
assert program.parameters == ["theta"]
bound = program.bind_parameters({"theta": 0.5}, copy=True)
assert bound.parameters == []
```

Binding substitutes values in QC or QCO; a target that requires fixed gate
angles still needs compilation after binding for each value. Exporting an
unbound QC program writes `input float[64]` declarations and preserves their
names. OpenQASM carries names, but not Qiskit parameter identities or vector
grouping. Bind inputs before compiling for either the QIR Base Profile or the
Adaptive Profile.

Single-qubit fusion preserves named inputs for export. It combines rotations
when it can express the new angles without runtime branches or unsupported
functions such as `atan2`. Binding the inputs before fusion can reduce the gate
count further.

### Scalar types and expressions

Sized `uint[N](bits)` and `int[N](bits)` casts accept an initialized `bit[N]`
register when the constant width is 1 through 64. Bit zero is the least
significant bit. Signed casts use two's-complement representation, with bit
`N - 1` as the sign bit. For wider registers, immediately narrow the value to at
most 64 bits, for example `uint[64](uint[150](bits))`. Narrowing retains the low
bits; the outer cast determines their signedness. Wide scalar variables and
arithmetic are unsupported.

`float(value)` and `float[64](value)` accept numeric and Boolean values.
Bit-string literals contain binary digits, optionally separated by underscores,
and must match the destination register width. Leading zeros count toward that
width; the rightmost digit initializes bit zero. For example,
`bit[6] b = "00_1101"` has value 13, and `b[3:-1:1]` has value `"011"`: the
first selected bit becomes bit zero of the slice. These are the OpenQASM
[bit-register conventions](https://openqasm.com/language/types.html#classical-bits-and-registers).

### Includes and diagnostics

Textual includes use LLVM SourceMgr lookup: paths are tried relative to the
process working directory, then in the include directories supplied to
SourceMgr. They are not resolved relative to the including file. The built-in
standard libraries do not require files on disk.

Syntax and semantic diagnostics retain source locations and include stacks. The
importer diagnoses statically invalid inputs and emits no runtime assertions.
Runtime classical indices must be in bounds after negative-index wrapping, range
steps must be nonzero, and integer arithmetic powers require nonnegative
exponents. Integer `pow` modifier exponents must be exactly representable as
`f64`, the QC/QCO exponent type. These are program preconditions; violating them
has no guaranteed diagnostic or result.

### Runtime arithmetic

Runtime integer arithmetic, including powers, uses machine-width promotion and
wraps modulo that width. Explicit integer casts truncate or extend to their
declared width. Compile-time invalid arithmetic is diagnosed. Runtime division
by zero remains undefined. Range endpoints and steps use the same integer
promotion before iteration.

OpenQASM 3 supports all six comparisons between fixed-width bit-register
expressions. Direct register comparisons use unsigned meaning. An exact-width
`int[N]` cast selects signed two's-complement interpretation before the
language's usual integer promotion. The frontend also accepts these conditions
in OpenQASM 2 as a compatibility extension; version-specific initialization and
gates are unchanged.

A shift of a `uint` keeps its width. For example, with `uint[8] n = 2`,
`100 << n` evaluates to 400 and `uint[8](100) << n` evaluates to 144. A shift by
at least the operand width produces zero. A runtime shift distance must be
unsigned. A constant distance must be a nonnegative integer.

The operators `&`, `|`, `^` and `~` act on single bits, including `bool` values.
For example, `if (c[0] ^ c[1])` tests whether two measurements differ. For
integers, an explicitly sized `uint` determines the width. Two explicitly sized
`uint` operands must agree in width. Without one, the operation uses 64 bits. An
unsized `uint` declaration uses 64 bits even when its initializer has a narrower
type.

For compatibility with Qiskit, a nonnegative integer constant can take the width
of a bitwise operand or a destination bit register if it fits. Signed constants
count as unsized in these operations. Use an exact-width bit-string literal for
strict OpenQASM register assignments.

Explicit integer casts of constant floats truncate toward zero. For example,
`int[8](127.9)` gives 127. MQT Core reports an error if the truncated value
falls outside the target range. When `&&` or `||` skips an operand at compile
time, MQT Core still checks types, widths, and array shapes. For example,
`true || (x / 0 == 1)` is valid for an uninitialized `int x` because the
expression never reads `x` or divides by zero.

### Fixed-width angles

An `angle[N]` uses the
[fixed-width angle representation](MQT.md#fixed-width-angles) with $2^N$ ticks
per turn. The default width is 52 bits. Assign a value before reading the angle.
You can update it inside a branch or loop.

```openqasm3
angle[4] theta = -pi / 8;
if (measured) { theta += angle[4](pi / 4); }
rx(theta) q;
```

Here, adding two ticks to 15 wraps to one tick. Negation, addition, subtraction,
and multiplication wrap at one turn. Multiplication and division require a
nonnegative integer literal that fits the angle width. Division discards
fractional ticks and requires a nonzero divisor. Arithmetic and comparisons
between angles use the wider width.

You can convert a constant float in radians to an angle or change an angle's
width. Both float conversion and narrowing round to the nearest tick, breaking
ties toward the even tick. Gates, `sin`, `cos`, and `tan` take radians. The MQT
Core extension `float(theta)` gives the value in radians. Use it to multiply by
a variable or compare with a runtime float.

Scalar angle inputs, outputs, and bit-level operations are unsupported. Angle
arrays use the same widths and rounding. Their indices can be dynamic, but
initializers and assigned values must be constant float or angle expressions.
Use `float(angles[i])` for arithmetic or mixed-type comparisons.

### Indexing and initialization

Read or assign array elements with one comma-separated integer index per
dimension (`a[1, 2]`). Negative indices count from the end of each dimension
(`a[-1, -1]` is the last element of the last row). The frontend diagnoses
constant out-of-range indices; runtime indices must stay in bounds in each
dimension.

A loop can select qubits using its loop variable, provided the compiler can
establish that every index stays within the register and that a gate or barrier
never receives the same qubit twice. For example, on a four-qubit register,
`for int i in [3:-2:0] { x q[i-1]; }` visits `q[2]` and `q[0]`. For constant
ranges, the proof uses the interval between the first and last values visited,
including any skipped values between them.

Index expressions can use constants, known scalar values, loop variables,
negation, addition, subtraction, multiplication by an integer constant, and
value-preserving `int`/`uint` casts. Assignments and control-flow joins preserve
a scalar value only while its affine form remains known. Increasing loops need a
positive constant step and can use bounds that depend on enclosing loops.
Decreasing loops need constant bounds and a constant step. The counter and index
arithmetic must fit signed 64-bit integers.

The frontend normalizes negative indices relative to the register width when it
can prove their sign. It rejects measurement-derived values, indices whose sign
is unknown, nonlinear expressions, and unsupported integer operators. Mutations
in repeating loops and unequal branch values invalidate scalar facts. Branch
conditions do not add proof facts. Classical bit and array indexing and loops
that do not index qubits keep their runtime behavior.

Use `let` to name a fixed selection of qubits. For example,
`let pair = q[2] ++ r[0];` makes `pair[1]` refer to `r[0]`. Aliases can include
slices and earlier aliases. Alias indices must be statically known. Import
records global aliases of distinct register members as
[register views](qiskit.md), so Qiskit can recover their names and membership.
Local aliases and selections that include scalar qubits, hardware qubits or
repeated members expand only at their uses. OpenQASM export expands all aliases.

Register operands support inclusive slices `q[first:last]` and
`q[first:step:last]`, including negative indices and negative steps. Omitted
endpoints select the register ends in the step's direction. With the default
step, `q[:last]` means `q[0:last]` and includes `last`; `q[:2]` selects qubits
`0`, `1`, and `2`. Constant slices expand in selection order. Gates broadcast
over slices; a slice does not supply multiple control arguments to `ctrl(n)`.

Slice lengths and steps must be statically known. Bounds may use the same proven
affine expressions as scalar qubit indices. For example, `q[i:i]` selects
`q[i]`, and `q[i:i+1]` selects two qubits when both are in bounds. A slice
remains a register operand, so all register operands of a broadcast must have
the same length, including one-element slices. Measurement-selected ranges and
unproved lengths, bounds, or operand distinctness are rejected during analysis.
Slice lowering adds no runtime assertions or wider integer arithmetic.

Classical slices support fixed-width bit-vector expressions and assignments.
Their first selected bit becomes bit zero of the value. Assignments snapshot the
source before writing, so overlapping copies are safe. Constant selections use
scalar bit operations; selecting a whole register in order uses a register read
or write. Compound assignments to indexed bits or slices are not supported.

In the default MQT compatibility mode, unwritten OpenQASM 3 bits read as zero,
including in output registers. Strict mode requires each bit to be initialized
before it is read or returned. Both modes require array elements to be
initialized before use. A read at a nonconstant index normally requires the
whole register to be initialized.

The importer tracks which bits a loop writes. The first loop below initializes
the even bits. The second loop can read those bits while it fills the gaps.

```openqasm3
OPENQASM 3.1;
output bit[6] c;
for int i in [0:2:5] { c[i] = true; }
for int j in [0:2] { c[2*j+1] = c[2*j]; }
```

The loop bounds and step must be known, and the loop variable must stay
unchanged. Only the indices the loop visits count. For example, the first loop
above stops at 4. Both increasing and decreasing loops can use affine indices
such as `2*j+1` or `5-j`. Each iteration must write the bit on every path,
including paths that reach `continue`. A possible `break` prevents the importer
from assuming the loop finishes. Even when the bounds are unknown, a read of
`c[i]` can follow a write to `c[i]` on every path in the same iteration if `i`
stays unchanged.

For convenience, import also accepts three-part slices with an omitted final
bound and measurement between a scalar and a one-element register. Export
expands slices and emits scalar measurements that follow the OpenQASM
[range grammar](https://openqasm.com/grammar/index.html) and
[measurement types](https://openqasm.com/language/insts.html#measurement).

### Representation in the compiler

Bit registers use `!cbit.reg<N>` in QC. OpenQASM 2 import initializes each
register to zero. In OpenQASM 3 compatibility mode, import requests zero
initialization only when a read or output can observe an unwritten bit.
Whole-register reads and writes lower to `cbit.read` and `cbit.write`. Standard
integer operations represent computation, including all comparisons: `cbit.read`
produces the snapshot, `arith.constant` the comparison constant, and
`arith.cmpi` determines signedness. CBit operations carry storage memory
effects. `jeff` legalization preserves native widths and promotes other widths
up to 64 to 8, 16, 32, or 64 bits, masking results to retain exact-width
semantics. Wider register-versus-constant comparisons remain supported; wider
general integer expressions are rejected. `jeff` supports signed and unsigned
integer-to-floating-point casts at its native widths. The entry function returns
explicit outputs and implicit global outputs. Internal CBit allocations stay
local. Other scalar outputs use builtin MLIR scalar types. Programs without
classical outputs have a void entry function; a returned integer zero is
ordinary output data. A scalar `qubit` lowers to `qc.alloc`, while `qubit[1]`
remains a one-element qubit register. A quantum subroutine lowers to a private
`func.func` with `!qc.qubit` and `memref<Nx!qc.qubit>` arguments. Each
`func.call` borrows the caller's qubits in parameter order.

## Export OpenQASM

Use OpenQASM for file exchange. For other tasks you can avoid a text round trip.

- To build a [Qiskit circuit](qiskit.md), call `qc.to_qiskit(copy=True)`.
  Qiskit's OpenQASM importer rejects explicit `output` declarations and
  measurements without a destination.
- To get counts from a [device](target_compilation.md), call
  `sample(qc, target=device)`. To run the same program again, keep
  `compiled = compile_program(qc, target=device)` and pass it to
  `sample(compiled, target=device)`.
- To track a job, use
  `submit_program(compiled, target=device, num_shots=shots)`. Once it finishes,
  call `compiled.decode_counts(job.get_counts(), shots)` or
  `compiled.decode_shots(job.get_shots(), shots)`. The
  [result layout](target_compilation.md#terminal-readout-and-results) belongs to
  the compiled program. A standalone file cannot carry it.

Export a QC program directly to preserve its declared qubits and output
registers. To optimize the circuit or compile it for a target before export,
select an OpenQASM output format in the compiler. Compilation and QDMI
serialization remove idle qubits and shrink registers.

```python
from mqt.core.mlir import OutputFormat, QCProgram, compile_program

qc = QCProgram.from_openqasm_file("input.qasm")
direct = qc.to_openqasm3(copy=True)
direct.write("direct.qasm")

optimized = compile_program(qc, output=OutputFormat.OPENQASM3)
optimized.write("optimized.qasm")
```

Both calls return an `OpenQASMProgram`. Its `source` property holds the text,
and the program can be passed directly to the compiler as input. Direct export
consumes the QC program even if export fails. The example exports a copy so that
the original remains available for compilation.

On the command line, select `--emit=openqasm3` or `--emit=openqasm2`. The
compiler writes to standard output unless you supply an output path.

```console
mqt-core compile input.qasm --emit=openqasm3 -o optimized.qasm
```

In C++, `QCProgram::intoOpenQASM3` and `intoOpenQASM2` consume the program. Call
`qc.copy().intoOpenQASM3()` if you need `qc` again. Export starts from the
function marked `mqt.entry_point`; functions it does not reach are not exported.

To emit OpenQASM 3 from your own MLIR pipeline, start with a verified QC module
with an `mqt.entry_point` function. Run classical memory promotion and OpenQASM
export preparation in place. The preparation pass inlines helpers that cannot
become gate or subroutine definitions and folds array views. It preserves global
phases. The emitter borrows the prepared module, so you can emit it again. It
returns the complete source, or a failure after reporting diagnostics.

```cpp
#include "mqt/Dialect/MQT/Transforms/Passes.h"
#include "mqt/Target/OpenQASM/TranslateQCToOpenQASM.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"

mlir::FailureOr<std::string> toOpenQASM3(mlir::ModuleOp moduleOp) {
  mlir::PassManager pm(moduleOp.getContext());
  pm.addPass(mlir::mqt::createPromoteClassicalMemory());
  pm.addPass(mlir::qc::createPrepareOpenQASMExport());
  if (mlir::failed(pm.run(moduleOp))) {
    return mlir::failure();
  }
  return mlir::qc::emitOpenQASM(moduleOp, mlir::ProgramFormat::OpenQASM3);
}
```

### OpenQASM 2 output

Use `to_openqasm2()`, `OutputFormat.OPENQASM2`, or `--emit=openqasm2`. Export
inlines defined gates and helpers before unrolling bounded loops, so a constant
call argument can supply a loop bound. Receiver-defined gates use `opaque`
declarations. The exporter lowers supported quantum modifiers and discards
program-wide global phase while preserving relative phase under controls. Gates
that `qelib1.inc` lacks, such as `ecr`, `crx`, and `cswap`, get a definition in
the output. To export wider controlled gates, convert the program with
`to_qco()`, call `decompose_multi_controlled()`, and convert it back with
`to_qc()`. The U decomposition uses `u1`, `ry`, and `u1` to account for phase
conventions across consumers.

Parameters must be bound and indices static. Physical qubits share one `qreg`
whose width includes unused lower indices. Register and opaque gate names must
match `[a-z][A-Za-z0-9_]*`. Output includes `qelib1.inc`, so opaque gates from
that library must match its signatures.

Classical registers must be outputs in allocation order. Measurements can write
them more than once, including mid-circuit. A condition compares an entire
register with an integer, as in `if (c == 1) x q[0];`. It can guard several
statements while the register is unchanged. If a second measurement would
overwrite a result before its condition runs, use separate output registers or
export as OpenQASM 3. Within a conditional, a measurement that overwrites the
condition register must be the final statement and fit in one instruction. For a
whole-register measurement, this requires a complete emitted `qreg`. Resets and
barriers are supported. Export rejects other runtime control flow and classical
assignments.

(export-and-round-trip-support)=

### OpenQASM 3 output

| QC or MLIR concept        | Export support                                                                                                                                                                                                                                                      |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Qubits and classical bits | Program and physical qubits, scalar qubit allocations, static rank-one qubit memrefs, and CBit registers. Program qubit and CBit indices can be dynamic. Mapped programs require static physical qubits; indexed tensor loops must be specialized before export.    |
| Quantum operations        | Measurement, reset, barrier, delay, deallocation, global phase, and QC unitary operations. The exporter uses standard gates where available. It emits `sxdg` as `inv @ sx`. For uncontrolled `u` and `u2`, a helper compensates the global phase of OpenQASM 3 `U`. |
| Program parameters        | Named `f64` entry-point arguments become `input float[64]` declarations in argument order. Names must be unique, valid OpenQASM identifiers that do not conflict with standard gates or use the reserved `_mqt_` prefix.                                            |
| Reusable gates            | Private single-block functions with leading `f64` parameters followed by scalar qubit arguments and no results. Unitary functions, including statically bounded `for` loops over unitary gates, use `qc.call`. Other structured gate functions use `func.call`.     |
| Gate modifiers            | Nested `ctrl`, `inv`, and `pow`. If no standard gate matches a multi-operation body with target qubits, the exporter generates a private gate.                                                                                                                      |
| Scalar values             | Integers of widths 1–64, `f64`, and internal `index` values, including arithmetic, comparisons, Boolean operations, value-preserving casts, and supported math functions.                                                                                           |
| Constant tables           | Reads from non-empty constant rank-one integer or `f64` tensors. Constant indices and splats become scalar values. Other reads group equal values in a switch and use the most frequent value as the default.                                                       |
| Structured control        | `scf.if`, `scf.index_switch`, signed `scf.for` with positive constant steps, and general two-region `scf.while`, including scalar arguments and results. Index switches use native `switch`, `case`, and `default`.                                                 |
| Results                   | Multiple scalar and bit-register outputs using the canonical type and naming rules below.                                                                                                                                                                           |

#### Arrays and classical storage

DD simulation supports array storage. For the QIR Adaptive Profile, the compiler
stores arrays on the stack. The frontend element limit bounds the data in global
owned arrays to 800,000 bytes per invocation. Copies, including snapshots in
nested or inlined helper calls, need additional stack space. Targets must
support arrays and their element types. Dynamic indices also require loop
support. See the
[QIR conversion requirements](Conversions.md#qir-conversions).

OpenQASM export supports fixed-size stack arrays, strided and overlapping
copies, and concatenation. Arrays support one to seven dimensions and up to
100,000 elements in total, including temporary arrays whose copies cannot be
folded into one assignment. Export preserves loaded values across writes,
retains integer bit patterns, and emits angle arrays in floating-point radians.
Dense constant initialization becomes an array declaration initializer; it must
write a whole entry-block allocation before any other use. Reimport also
requires the combined register-and-array limit described above.

`jeff` export flattens fixed-size stack arrays in row-major order and carries
updates through control flow. Import uses reference storage with copies for live
old values; array-valued interfaces stay tensor-based. Lengths must fit signed
i32. Unresolved safety assertions are unsupported. Across mutating control flow,
live old array values and repeated operands require numeric literals or zero
arrays, which initialize independent storage. Loop-carried stack arrays must
keep their incoming storage.

Array outputs in `jeff` must have one dimension and use 8-, 16-, 32-, or 64-bit
integers or 64-bit floats. This restriction preserves the shape and width on
import. A Boolean array would be interpreted as a bit register.

To retrieve typed results in C++, call `mlir::qco::simulateOutputs(entry, rng)`
on the QCO entry function. This runs one shot and returns a
`FailureOr<std::vector<mlir::Attribute>>` in result order. Scalars use integer
or floating-point attributes, bit registers use `DenseBoolArrayAttr` in index
order, and arrays use `DenseElementsAttr` with the original shape and element
type. The immutable results survive later shots and destruction of the program.
Keep the owning `MLIRContext` alive while reading them.

Binary sampling with `sample` rejects array outputs. See
[QIR output recording](../qir/index.md#runtime-and-qis-compatibility) for the
array types supported by the Adaptive Profile.

The compiler must eliminate array storage for Qiskit export and for the QIR Base
Profile. Cleanup promotes eligible arrays to scalar values and folds constants.
With LLVM/MLIR 23.1, promotion requires at most 16 elements, constant indices,
and supported uses. Call `program.cleanup()` before `to_qiskit()`. Qiskit export
itself only folds scalar expressions.

Cleanup also promotes local CBit registers of at most 256 bits to Boolean SSA
values. Accesses must use constant indices, whole-register writes, or
whole-register reads of at most 64 bits. Wider reads also participate when all
reads of the local register feed constant comparisons: cleanup evaluates these
comparisons bit by bit at the snapshot point, avoiding wide packed arithmetic.
Other wide reads retain storage. Branches and loops carry promoted values
through their results and block arguments. Returned registers, register
arguments, dynamic accesses, and opaque register users retain storage. Reads of
undefined bits before their first store remain undefined behavior; promotion may
choose zero for those values. Whole-register reads preserve snapshots, and
returned registers preserve their names and bit order. The promotion bound does
not limit output register widths.

#### Helper functions and control flow

OpenQASM 3 emits reachable gates and supported subroutines before their callers.
A private quantum helper that returns no value can borrow scalar qubits, whole
fixed-size registers, or both. The exporter preserves parameter order and
register widths and rejects overlapping arguments. It emits eligible scalar
unitary helpers as gates. Helpers that borrow registers or perform operations
such as measurement and reset can become `def` subroutines. The default pipeline
inlines single-use scalar helpers and simple wrappers so adjacent gates can
cancel. It also inlines repeated scalar helpers made of one- and two-qubit gates
when the estimated number of cloned gates does not exceed the total number of
arguments and results across direct calls. MLIR can move the body into the last
call without copying it.

Classical subroutine parameters can borrow arrays. Scalar values use canonical
`bool`, `uint[N]`, `bit[N]` (above 64 bits), or `float[64]` signatures; casts
preserve signed operations and bit patterns. Other defined helpers are inlined
using MLIR's inliner. Their control flow remains structured. Recursive calls,
unsupported helpers marked `no_inline`, and constructs outside the export subset
still produce diagnostics. Retained gates forward their `f64` parameters
directly to gates or other retained helpers. Helpers that compute with these
parameters, including `pow` exponents, are inlined because OpenQASM gate
parameters are angles. Constant expressions and calculations using loop indices
remain supported in retained gates.

Array parameters use fixed dimensions or `#dim`, with canonical element types.
The exporter infers `readonly` from how a parameter is used, including in nested
calls. OpenQASM 3 export keeps a call when it can prove that the arrays are
initialized and each mutable argument is disjoint from the other array
arguments. Otherwise it inlines the call. If `no_inline` prevents this, export
reports an error.

QIR inlines helpers and lowers array references to memory operations. Borrows
that survive static reduction require the Adaptive Profile. `jeff` retains
scalar helpers and inlines helpers that borrow arrays so writes reach the
caller. Such helpers must meet the static-storage and guard requirements of
`jeff`. If a borrow cannot be inlined, `jeff` reports an error.

Signed and unsigned index casts preserve sign extension, zero extension, and
truncation, including truncation to one bit. Indices use 64 bits. Addition,
subtraction, and multiplication of index or 64-bit integer values use signed
expressions when range analysis proves they cannot overflow. This preserves
affine bounds through negative temporaries, including bounds of empty nested
loops. Other integer arithmetic keeps its modular unsigned representation.
Private integer temporaries use `uint[n]`; index temporaries use `int[64]`.
Assignments use OpenQASM's implicit numeric conversions. Explicit casts preserve
signed operations, integer widths, and conversions from bit registers. Scalar
outputs keep the canonical types below.

For loops preserve their exclusive upper bound when exported to an inclusive
OpenQASM range. Dynamic bounds are supported in the entry function and are
evaluated before the loop. An empty-range guard prevents underflow when
converting the upper bound. Loop-carried values retain their initial values when
the range is empty.

On import, inclusive integer ranges use 64-bit arithmetic. For ranges with
unsigned bounds, negative steps, or a possible overflow on the last increment,
the loop can test the unsigned distance to the endpoint before continuing. A
final increment that wraps cannot start another iteration.

OpenQASM 3 export preserves a counted range for positive constant steps with a
safe final increment. A descending range can use an increasing counter to
compute the original index. This lets the frontend check qubit indices again on
import. A `continue` can appear as a conditional around the rest of the body. A
`break` still exits immediately. The exporter checks the full range against any
target iteration limit, even if an early exit is possible. In this example, `x`
acts on `q[0]` and `q[2]` only.

```openqasm3
OPENQASM 3;
include "stdgates.inc";
qubit[4] q;
for int i in [0:3] {
  if (i == 1) { continue; }
  if (i == 3) { break; }
  x q[i];
}
```

Entry-function while loops use `while (true)` and a conditional `break`, so
condition-region expressions are evaluated once per iteration. Gate functions
retain direct `while (condition)` syntax because they cannot declare local
state. The before and after regions may have different argument counts and
types. Local variables preserve scalar state, exit values, and simultaneous
updates such as swaps. The condition and its forwarded values are evaluated
before any continuation updates.

For example, this terminating do-while form executes its body three times:

```openqasm3
OPENQASM 3.1;
include "stdgates.inc";
qubit q;
int count = 0;
while (true) {
  x q;
  count += 1;
  if (!(count < 3)) { break; }
}
```

Because this loop executes its body before testing whether to exit, a value
assigned before every reachable `break` is initialized after the loop. An
ordinary while loop may execute zero times, so an assignment in its body alone
cannot guarantee initialization. Import represents the example as one
`scf.while` operation. It accepts constant-true loops but does not prove that
they terminate.

Allocate classical arrays and output registers in the entry block. Loops and
conditionals can allocate local bit registers. When exporting OpenQASM 3 without
a target, the entry point can also allocate and release scalar qubits and
fixed-size qubit registers in these blocks. The exporter declares each
allocation globally and resets it at the allocation site inside loops.

Unsupported scalar types, operations, captures, or runtime gate parameters
produce a target-specific diagnostic without writing partial output.

#### Gate names and source names

OpenQASM 3 output includes `stdgates.inc`. Controlled gates use compact
standard-library names such as `cx`, `cu`, and `ccx` when available, and `ctrl`
modifiers otherwise. Adjacent controls combine, so `ctrl @ ctrl @ x` becomes
`ccx` even in OpenQASM 2. A controlled global phase acts as a phase gate on the
last control, with any remaining controls applied to that gate.

Gates in MQT Core's compatibility catalog, such as `r`, `rzz`, and `ecr`,
normally receive definitions under their catalog names. If an OpenQASM 3 output
uses that name, the exporter generates a fresh gate name and the importer uses
the custom definition. Strict consumers always use the emitted definitions. MQT
Core's default compatibility mode recognizes a definition with the catalog name
and signature and imports calls directly as the corresponding native QC
operation; the definition body is deliberately ignored. A same-name definition
with a mismatched signature is rejected. Strict mode always analyzes the custom
definition normally.

Native OpenQASM 3 output keeps the gate names reported by the target. For
example, DDSIM uses `i` for `id` and `cs` for `ctrl @ s`. Other targets can use
`v` for `sx` or `phaseshift` for `p`. The exporter skips a name that would
change the operation, such as a CX calibration named `cs`. A name such as `mcx`
already includes its controls.

The default compatibility mode recognizes these additional target names when the
source leaves them undefined. A custom gate named `cs` still uses its own
definition. Strict mode requires a definition for these names.

The compatibility spelling `u(theta, phi, lambda)` has the exact QC and Qiskit
U-gate matrix. OpenQASM 3's `stdgates.inc` defines the four-parameter
`cu(theta, phi, lambda, gamma)` with the same relative phase as Qiskit's
`CUGate`. The `qelib1.inc` gate `cu3(theta, phi, lambda)` is exactly U under one
control, like Qiskit's `CU3Gate`, in both OpenQASM versions.

Portable export uses `cu3` in OpenQASM 2 and `cu` in OpenQASM 3 for a singly
controlled QC U or U2 gate. OpenQASM 3 uses additional `ctrl` modifiers for more
controls. A single global phase before or after the gate inside the controlled
body becomes the fourth angle of `cu`. Without that phase, the angle is zero. A
device that advertises `cu3` receives it under that name. The standardized `U`,
`u2`, and `u3` spellings retain their OpenQASM phase conventions. Use `u3` for
the legacy OpenQASM 2 U matrix.

OpenQASM 3 export uses the `_mqt_` prefix for generated names and avoids
collisions with custom gates. Input parameters cannot use this prefix. The
exporter preserves valid output labels unless an included gate or an earlier
declaration already uses the name. It generates fallback names
deterministically.

Scalar qubits and scoped classical storage reuse valid, nonconflicting
source-name hints from MLIR `NameLoc` locations. Explicit parameter and register
names take precedence. If you discard locations, exporters generate names for
those resources. Parameter binding and output labels stay the same.

#### Classical outputs

QC result types are exported as follows:

| QC result                         | OpenQASM output |
| --------------------------------- | --------------- |
| Returned `!cbit.reg<N>`           | `bit[N]`        |
| `i1` produced directly by measure | `bit`           |
| Other `i1`                        | `bool`          |
| `i64` or `index`                  | `int`           |
| Other integers of 2–63 bits       | `uint[N]`       |
| `f64`                             | `float`         |

An array result uses the element spelling above and preserves all dimensions.
One-bit integers become Booleans. Other integers retain their bit patterns and
widths. Angles become floating-point radians after quantization. OpenQASM 3
export uses the local array as the output declaration when the returned tensor
snapshots its final contents. OpenQASM 2 cannot express array outputs.

Outputs preserve function-result order, including mixed scalar, register, and
array results and constant-zero integers. Returning the same register more than
once is diagnosed because OpenQASM outputs cannot preserve that aliasing.

OpenQASM 3 treats global variables as results when there are no explicit
outputs. The exporter keeps short gate expressions inline to avoid declaring
extra variables. When a global temporary or an array result requires explicit
outputs, the exporter marks every result with `output`. If the program returns
nothing, there is no result to mark. A warning in the source tells you when
reimporting the file will expose global temporaries as results.

Measurements write directly to a named register when their result has one store
and that store can occur at the measurement without crossing a conflicting
classical access. For standalone OpenQASM 3, a branch can use a bit that a
later, unconditional measurement will overwrite. All branches must finish
reading the old value before that write. Other writes to distinct, statically
known bits of the same register are safe.

A standalone program can discard a measurement without storing its value. For
binary sampling, MQT Core can store discarded measurements and feedback in a
separate register. For example, a device can return `10` when the feedback bit
is one and the requested result is zero. Decoding gives `0`.

Import and export do not preserve `uint`, fixed-angle spelling or width,
scalar-versus-one-element bit spelling, or scalar output names. Runtime angle
arithmetic exports as integer operations with an explicit scale factor for
conversion to radians. Integer computations use explicit `int[N]`/`uint[N]`
casts, so signedness is chosen by each MLIR operation rather than inferred from
its source register. Truncation, sign/zero extension, arithmetic, bitwise
operations, comparisons, shifts, and integer selection are supported. Selection
uses a fixed-width bit mask and does not allocate a temporary register. The
frontend accepts the casts and expressions emitted by the exporter, including
Boolean/integer conversions.

#### Export limitations

Export requires one defined entry function whose arguments are named `f64`
inputs. Functions that remain after helper inlining must be private, defined
subroutines or private gate functions. Gate functions take leading `f64`
parameters followed by scalar qubit arguments and have no results. Defined gate
functions may contain supported scalar expressions, quantum operations, calls,
and loops. Measurement, reset, barrier, allocation, classical storage,
conditionals, switches, and `arith.select` are rejected in gate functions.
For-loop bounds in gate functions must remain constant. Gate while loops require
a pure condition region and no loop-carried values.

The exporter rejects arbitrary CFGs, multi-block SCF regions, recursive or
undeclared calls, dynamic for-loop steps, unsigned `scf.for` comparisons,
general memrefs, unsupported integer widths, unknown operations, and non-unitary
content inside modifier regions. CBit loads, stores, whole-register reads and
writes, fixed-width bitwise operations, dynamic bit indices, SCF results, and
loop-carried values are supported in the entry function. Multi-operation
modifier bodies must have a target qubit and cannot capture additional qubits
from an enclosing scope. Their generated gate parameters carry evaluated gate
angles; supporting integer calculations remain at the call site. A `pow` nested
inside a generated composite gate requires a constant exponent. A runtime
exponent applied to the whole composite remains at its call site.

OpenQASM export supports arbitrary bit-register widths for bitwise operations,
unsigned comparisons, `popcount`, `rotl`, and `rotr`. Scalar arithmetic, integer
casts, signed comparisons, and logical shifts require widths of at most 64 bits.
Rotation counts must be constant or represented by at most 64 bits, optionally
zero-extended to the register width. Qiskit interoperability uses the common
subset described in the Python compiler documentation.

The exporter stores used scalar expressions and bit-register reads in local
variables at their definition. These variables preserve snapshots across later
writes and nested regions and prevent repeated expansion of shared expressions.
Wide bit-vector expressions use local bit registers. Zero-initialized registers
use one exact-width bit-string initializer. Constants with more than 64 active
bits use hexadecimal literals. Shift interpretation is determined by the MLIR
operation, not by the history of its operands. Arithmetic right shifts are
encoded with unsigned bitwise operations and explicit sign-bit biasing.

Inline expressions, including those in gate functions, have a nesting limit of
256 and an expansion budget of 4,096 values per expression. The total width of
classical registers, including wide snapshots, is limited to 1,048,576 bits.
Import limits affine proofs to 256 levels and 4,096 distinct expressions per
proof. Textual expansion is limited to 100,000,000 statements and 1,000,000
file-include expansions, including empty files. Standard-library includes count
as statements. Include nesting is limited to 64 levels. Each expanded register
operand or barrier is limited to 100,000,000 references, checked before
allocation. Exceeding any bound produces a diagnostic and no program.

The exporter rejects runtime assertions (`cf.assert`) and undefined values
(`poison`) that are still used by the program. Programs with supported qubit
indices, dynamic bit indices, and integer/Boolean casts can be exported and
parsed again through the strict frontend. Integer-to-floating-point conversions
support this round trip. Compile-time floating-point-to-integer conversions
remain outside the input subset. Floating-point `!=` uses unordered-or-not-equal
semantics, including NaNs; ordered-not-equal MLIR comparisons are rejected.
