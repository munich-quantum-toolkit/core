---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
---

# MQT Compiler Collection

The MQT Compiler Collection translates and optimizes quantum programs for
simulators, hardware, and other compilers. It handles quantum operations
together with classical calculations, branches, and loops, including feedback
from measurements.

The compiler uses MLIR and LLVM internally. You can work with it through any of
three interfaces; all use the same program representations and transformations:

| Interface    | Entry point                                                         |
| ------------ | ------------------------------------------------------------------- |
| Command line | `mqt-core compile`, with examples below                             |
| Python       | {py:mod}`mqt.core.mlir`                                             |
| C++          | [Source-tree compiler API](target_compilation.md#c-source-tree-api) |

For a guided explanation of the representations and transformations, start with
the {doc}`getting-started tutorial <../tutorials/index>`. This guide documents
the interfaces and options for applying those concepts.

The Python interface accepts source strings, QIR bitcode, {code}`.qasm`,
{code}`.mlir`, {code}`.jeff`, {code}`.qke`, {code}`.ll`, and {code}`.bc` files,
Qiskit {py:class}`~qiskit.circuit.QuantumCircuit` objects, and typed compiler
programs. Select an output format to choose where compilation stops and which
program type is returned, or use the
[default selection rules](#select-an-output-format). When compilation takes a
typed MLIR program, it transfers ownership of that program to the compiler: the
original object becomes invalid, even if compilation fails. Set `copy=True` to
keep it available for another use. The same rule applies to conversions between
typed MLIR programs. Strings, paths, Qiskit circuits, and OpenQASM text programs
remain reusable.

When writing QC or QCO MLIR, mark one public, top-level function definition with
`mqt.entry_point`. This identifies where execution starts. Every other function
in the module must be private. The same requirements apply to text and bytecode.
Circuit and OpenQASM importers set the attribute and visibility for you.

Install {doc}`MQT Core <../installation>` and import the compiler interface:

```{code-cell} ipython3
from mqt.core.mlir import OutputFormat, QCProgram, QIRProfile, compile_program, sample
```

To compile for a configured QDMI device, see
{doc}`target compilation <target_compilation>`.

## Compile an OpenQASM program

The following OpenQASM program prepares a Bell state and records the outcome of
measuring both qubits.

```{code-cell} ipython3
bell_qasm = """OPENQASM 3.0;
include "stdgates.inc";

qubit[2] q;
bit[2] result;

h q[0];
cx q[0], q[1];
result = measure q;
"""

compiled = compile_program(bell_qasm, output=OutputFormat.QC)
print(compiled.ir)
```

`OutputFormat.QC` runs the standard optimization pipeline and returns a
{py:class}`~mqt.core.mlir.QCProgram`. Its {py:attr}`~mqt.core.mlir.Program.ir`
property exposes the textual MLIR representation for inspection and debugging.
Programs do not need to be written in MLIR to use the compiler.

For versionless OpenQASM text, use
`compile_program(QCProgram.from_openqasm_str(source))`. Automatic source-string
detection uses the `OPENQASM` header; see {doc}`OpenQASM` for supported input
syntax.

## Compile a CUDA-Q kernel

To compile a CUDA-Q kernel without running it, pass its specialized Quake MLIR
to {py:meth}`~mqt.core.mlir.QCProgram.from_quake` and call `compile_program` on
the result. Import requires one unmapped, straight-line entry point with static
qubit allocations, no return values and no live arguments. Specialized
`quake.subveq` bounds must be constant and include both endpoints. A
`quake.concat` can combine these views with other qubits in operand order.
Measure at least one qubit. Each qubit can be measured once, after its last gate
or reset. The result register contains the measured qubits in allocation order.
MQT Core's `sample` returns counts with bit zero on the right.
[CUDA-Q sampling](../qdmi/cudaq.md) puts it on the left.

In CUDA-Q 0.17, get the specialized module with
`module = cudaq.synthesize(kernel, *args).qkeModule`. Use
`module.operation.get_asm(print_generic_op_form=True)` for generic assembly or
`module.operation.write_bytecode(buffer, desired_version=4)` for bytecode in a
binary stream. Version 4 preserves the gate attributes that MQT Core reads
without loading CUDA-Q.

Save either representation in a `.qke` file to use it with `compile_program`,
`mqt-core compile` or `mqt-core run` on a machine without CUDA-Q. For other file
extensions, specify `mqt-core compile --input-format=quake`.

## Compile a QIR program

Pass a `QIRProgram`, LLVM assembly (`str`), bitcode (`bytes`), or a path to a
`.ll` or `.bc` file to `compile_program`. You can reuse the output of an earlier
compilation without writing a file. Pass `copy=True` to keep the original
`QIRProgram` available.

To inspect the imported program before optimization, use
{py:meth}`~mqt.core.mlir.QCProgram.from_qir` with assembly or bitcode. By
default, `compile_program` keeps the Adaptive Profile if the input declares it.
It also selects Adaptive for control flow. Otherwise, it uses the Base Profile.

On the command line, use a `.ll` or `.bc` file. For other file extensions, pass
`--input-format=qir`.

```console
mqt-core compile bell.ll --emit=openqasm3 -o bell.qasm
mqt-core compile teleport.bc --emit=qir-adaptive -o optimized.ll
```

The import reads QIR versions 1.0, 2.0, and 2.1, including QIR 1.0 with typed
`%Qubit*` and `%Result*` pointers. It does not require a particular
`qir_profiles` value. Instead, the entry point must stay within these limits,
which include every Base Profile program and Adaptive Profile programs with
static qubits and Results:

- Qubits and Results are static references, `null` or `inttoptr (i64 N to ptr)`.
  The `required_num_qubits` attribute sets the number of program qubits, and
  qubit `N` becomes program qubit `N`. Without the attribute, the highest qubit
  in use sets the number.
- Gates are calls to the `__quantum__qis__` functions that MQT Core emits, such
  as `h__body`, `rz__body`, `t__adj`, `cx__body`, `cnot__body`, and `ccx__body`.
  The import also accepts `id`, `sdg`, `tdg`, `r1`, `u`, `phased_rx`, `ccnot`,
  and `toffoli`, and the `__adj` or `__ctladj` form of every gate. Angles are
  `double` constants or computed values.
- For `__quantum__qis__r__body` and `__quantum__qis__r__adj`, the first argument
  distinguishes two conventions. `void(double, double, ptr)` takes the rotation
  angle and phase of a phased-X gate. QIR Runner's `void(i2, double, ptr)` takes
  a Pauli axis followed by the rotation angle. The unsigned axis codes 0, 1, 2,
  and 3 select I, X, Z, and Y, respectively. The axis can be computed at
  runtime.
- A controlled gate such as `x__ctl` or `rz__ctl` takes its controls from an
  array that the entry point creates with `__quantum__rt__array_create_1d` and
  fills with static qubits in the same block. Its second argument is the target
  or a tuple from `__quantum__rt__tuple_create` that holds the parameters and
  then the targets.
- `mz__body`, `m__body` with a Result argument, `reset__body`, and
  `mresetz__body` are supported. A `barrier__body` call covers its qubit
  arguments or, without arguments, all qubits. `__quantum__rt__read_result` and
  `__quantum__qis__read_result__body` read the latest measurement of a Result.
- Conditional branches, switches, and loops become `scf.if`, `scf.index_switch`,
  and `scf.while`. The entry point takes no arguments and returns from one
  block. It must return void or a constant zero. The compiler cannot preserve a
  runtime exit status.
- Integer and `double` arithmetic, comparisons, conversions, `select`, and `phi`
  become `arith` operations and values. Calls to `fabs`, `sqrt`, `exp`, `log`,
  `pow`, `floor`, `ceil`, and the trigonometric functions and their inverses
  become `math` operations, as do the LLVM intrinsics of the same names and the
  integer minimum and maximum intrinsics. Memory instructions, pointer values
  other than static qubits and Results, and calls to functions that the program
  defines are rejected. This excludes programs that allocate qubits or Results
  dynamically or keep them in arrays, which MQT Core emits for registers with
  runtime indices.
- The block that returns records the output. Each `array_record_output` call and
  the `result_record_output` calls that follow it become one classical register
  named after the array label. A Result recorded outside an array becomes a
  one-bit register. A Boolean recorded in an array becomes a bit of that
  register. Outside an array, a value recorded with `bool_record_output`,
  `int_record_output`, or `double_record_output` becomes a scalar result of the
  entry point and loses its label. A `tuple_record_output` call only groups
  records and is ignored. A repeated label gets a numeric suffix. A measurement
  into a Result that is never recorded still takes place, but produces no
  output.

If the input omits the profile and uses reset or applies a gate to a measured
qubit, pass `output=OutputFormat.QIR_ADAPTIVE`. `mqt-core simulate` and
`mqt-core run` still submit `.ll` and `.bc` files unchanged.

## Inspect a quantum program

Use `inspect()` on a {py:class}`~mqt.core.mlir.QCProgram` or
{py:class}`~mqt.core.mlir.QCOProgram` to obtain a snapshot of resource
information, circuit depth, and static operation counts:

```{code-cell} ipython3
info = compiled.inspect()
print("Qubits:", info.num_qubits)
print("Control flow:", info.has_control_flow)
print("Static device sites:", info.static_qubits)
print("Gates:", info.num_gates)
print("Depth:", info.depth)
print("Single-qubit gates:", info.num_single_qubit_gates)
print("Two-qubit gates:", info.num_two_qubit_gates)
print("Gates by operation:", info.gate_counts)
print("Entry-point control flow:", info.control_flow_counts)
print("All MLIR operations:", info.operation_counts)

qco = compiled.to_qco()
qco_info = qco.inspect()
print("QCO two-qubit gates:", qco_info.num_two_qubit_gates)
assert info.depth == qco_info.depth == 3
```

`operation_counts()` is also available directly on every MLIR program type.

MQT Core's static gate count describes the entry-point IR. Each gate in a
structured control-flow region counts once, regardless of runtime paths or loop
iterations. This metric counts unitary operations, measurements, and resets.
Measurements and resets count as single-qubit gates. Barriers are excluded from
gate counts and appear in `operation_counts`. Each modifier or unitary call
counts as one gate. Controls on a single primitive gate add a `c` per control:
`cx`, `cz`, `crx`, `cswap`, or `ccx`. Other single-gate modifiers retain their
structure: `inv(h)`, `pow(rx)`, `ctrl(inv(x))`, or `ctrl(2,inv(x))` for two
controls. Parameters, including power exponents, do not split histogram buckets.
Modifiers with multiple body gates or unused target operands use `ctrl`, `inv`,
or `pow`. Calls use the callee name. Explicit global-phase operations count
under `gphase`.

The {py:attr}`~mqt.core.mlir.QuantumProgramInfo.depth` of a straight-line
circuit counts layers of operations that can run in parallel. The Bell circuit
above has four gates in three layers. The Hadamard gate and the controlled X
occupy the first two layers. Both measurements can run in the third layer
because they use different qubits and write different bits.

Each gate, reset, measurement, or delay takes one layer, regardless of its
duration. A modifier counts once across all its qubits. A barrier aligns only
the qubits it spans. Barriers and global phase add no layers. Classical
calculations also add no layers, but a rotation must wait for a measurement that
determines its angle. A direct bit copy synchronizes the source and destination.
Later writes leave previously read values unchanged.

An `if` or `if/else` with a gate, measurement, reset, delay, or bit write takes
one layer across the condition and both branches, including nested conditionals.
Computing a condition such as `c[0] && c[1]` adds no layers. For example,
`if (c[0]) c[1] = measure q[1];` can write `c[1]` in layer three. A subsequent
`if (c[1]) x q[2];` must then wait until layer four.

Depth is `None` in Python and `std::nullopt` in C++ when the entry point
contains loops, switches, or calls, including calls inside modifiers. The same
applies when inspection cannot identify the qubits or classical bits, for
example with runtime indices, or when the circuit accesses classical data
through a `memref`. The other statistics remain available.

`control_flow_counts` counts entry-point branch and region-control operations by
their full MLIR names, such as `scf.for`, `scf.while`, `scf.if`, or `qco.if`.
Every region counts once; callees are not expanded and region terminators such
as `scf.yield` are excluded.

`operation_counts` gives a full structural overview by MLIR operation name. It
includes the root module, helper functions, modifier bodies, terminators, and
nested modules. A controlled X therefore contributes both `qc.ctrl` and `qc.x`
to this histogram, while contributing one `cx` to `gate_counts`. Its scope
matches MLIR's
[`print-op-stats` pass](https://mlir.llvm.org/docs/Passes/#-print-op-stats).

`num_qubits` counts allocated qubits, or distinct static device site IDs. It is
`None` when the width is unknown or a size calculation overflows. Runtime-sized
allocations and quantum entry-point inputs have unknown width. Site IDs need not
be contiguous: a program using only site 5 has one qubit and
`static_qubits == [5]`. Resource inspection and `has_control_flow` include
helper functions and exclude nested modules. These resource counts describe
declared capacity rather than peak live width or the original layout width.

### C++ API

In C++ module passes, include `mqt/Compiler/Programs.h` and bind
`getAnalysis<mlir::QuantumProgramInfo>()` to a const reference. MLIR caches the
snapshot between passes. Preserve it only when the pass leaves all reported
information unchanged. Direct IR edits require explicit invalidation. Calling
`inspect()` always computes fresh results.

For gate dependencies, MLIR provides `getForwardSlice` and `getBackwardSlice` in
`mlir/Analysis/SliceAnalysis.h`.

## Bind program parameters

QC and QCO programs expose Boolean, integer, and double inputs and fixed-length
arrays of doubles through `parameters`. Use `bind_parameters` to bind all or
some inputs in place, or use `copy=True` to return an independent bound program:

```{code-cell} ipython3
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

circuit = QuantumCircuit(1)
circuit.ry(Parameter("theta"), 0)
parameterized = QCProgram.from_qiskit(circuit)
assert parameterized.parameters == ["theta"]
bound = parameterized.bind_parameters({"theta": 0.5}, copy=True)
assert bound.parameters == []
assert parameterized.parameters == ["theta"]
```

OpenQASM 3 `input float` and `input float[64]` declarations use the same named
input API. Both frontends can retain symbolic `f64` parameters through QC and
QCO transformations. Partial binding preserves unbound inputs and their source
identities. For an array input, pass a sequence or NumPy array, for example
`program.bind_parameters({"angles": [0.1, 0.2]})`. Each array must have the
expected length and contain only finite values.

If any input has an `mqt.input_name`, only named inputs are bindable. Otherwise
`parameters` uses current argument positions such as `arg0` and `arg1`, even
when inputs have other attributes. Read `parameters` again after partial
binding. Pass 0 or 1 for `i1` and a signed integer in range for wider integers
up to 64 bits.

Input validation leaves the program unchanged on failure. Binding folds
expressions using the supplied values and preserves remaining inputs, including
unused ones. It makes no assumptions about the initial states of program qubits.
Folding failures may leave the program modified, so bind a copy to preserve the
original. Bind array inputs before OpenQASM export. QIR requires all parameters
to be bound.

## Select an output format

With no target, a `CompilerTarget`, or a gate-set environment that uses a
non-Qiskit format, `compile_program` chooses the default output for each input.
A sequence of strings or paths can contain different program formats. For
example, a list of paths to a `.qasm` file and a QC `.mlir` file returns an
`OpenQASMProgram` and a `QCProgram` in that order.

| Input                                                | Default result         |
| ---------------------------------------------------- | ---------------------- |
| Qiskit `QuantumCircuit`                              | `QuantumCircuit`       |
| `QCProgram`, QC MLIR text, or QC `.mlir` file        | `QCProgram`            |
| Quake `.qke` file                                    | `QCProgram`            |
| `QIRProgram`, QIR text, bitcode, `.ll` or `.bc` file | `QIRProgram`           |
| `QCOProgram`, QCO MLIR text, or QCO `.mlir` file     | Optimized `QCOProgram` |
| `JeffProgram` or `.jeff` file                        | `JeffProgram`          |
| `OpenQASMProgram`, OpenQASM text, or `.qasm` file    | `OpenQASMProgram`      |

A QDMI backend, device, registered device ID, or device environment defaults to
a `CompiledProgram` containing the serialized program and its execution format.
Other Qiskit backends, Qiskit targets, and environments that select the Qiskit
format default to a `QuantumCircuit`.

An explicit `output` selects the representation independently of the input
family and target:

| Purpose                                      | Output format                                          | Result type       |
| -------------------------------------------- | ------------------------------------------------------ | ----------------- |
| Inspect frontend translation                 | `OutputFormat.QC_IMPORT`                               | `QCProgram`       |
| Inspect QCO immediately after conversion     | `OutputFormat.QCO`                                     | `QCOProgram`      |
| Inspect QCO after optimization               | `OutputFormat.QCO_OPTIMIZED`                           | `QCOProgram`      |
| Obtain the optimized circuit                 | `OutputFormat.QC`                                      | `QCProgram`       |
| Obtain a Qiskit circuit                      | `OutputFormat.QISKIT`                                  | `QuantumCircuit`  |
| Serialize a Qiskit-compatible binary circuit | `OutputFormat.QPY`                                     | `bytes`           |
| Emit an optimized OpenQASM program           | `OutputFormat.OPENQASM3`                               | `OpenQASMProgram` |
| Emit IQM JSON for a target                   | `OutputFormat.IQM_JSON`                                | `IQMJSONProgram`  |
| Convert to the `jeff` dialect                | `OutputFormat.JEFF`                                    | `JeffProgram`     |
| Generate QIR                                 | `OutputFormat.QIR_BASE` or `OutputFormat.QIR_ADAPTIVE` | `QIRProgram`      |

The raw `QC_IMPORT` and `QCO` checkpoints stop before target compilation and
cannot be combined with `target`. A QDMI target with no explicit `output`
returns a `CompiledProgram` in an automatically selected native format. To
select an exact execution format, use `TargetEnvironment.from_device`. See
{doc}`target_compilation` for execution-format selection and submission.

For example, select optimized QCO to inspect the representation after the
default QCO pass pipeline:

```{code-cell} ipython3
optimized = compile_program(bell_qasm, output=OutputFormat.QCO_OPTIMIZED)
print(optimized.ir)
```

### Clifford resynthesis

The default QCO pipeline runs `resynthesize-clifford` on blocks of at least
three interacting program qubits. It works on scalar QCO wires inside loops,
branches and modifier bodies. It keeps wire order and global phase, which
matters when a control makes that phase observable. A replacement must use fewer
two-qubit gates without increasing two-qubit depth.

The pass can move a small number of constant X, Y and Z rotations through the
Clifford gates and synthesize the resulting Pauli rotations in order.
Unsupported gates on participating wires, measurements and control flow end a
block. [Target compilation](target_compilation.md#clifford-resynthesis) can also
use the coupling graph to avoid routing a dense block.

### CNOT-phase resynthesis

The default QCO pipeline shares CNOT-phase computations when this saves CNOTs
without increasing wire depth. For OpenQASM 3 programs with helpers, an
additional pass after inlining lets fusion merge rotations across call
boundaries. The explicit `resynthesize-cnot-phase` pass also optimizes nested
blocks and can increase depth. Target compilation compares
[native circuits](target_compilation.md#cnot-phase-resynthesis) after lowering.

## Verify compilation

Pass `--verify` to `mqt-core compile` or enable verification in
{py:class}`~mqt.core.mlir.CompilationOptions`. Compilation then fails if the
verifier finds a mismatch, cannot support the program, or cannot decide the
comparison. Verification is off by default.

```{code-cell} ipython3
from mqt.core.mlir import CompilationOptions

checked = compile_program(
    bell_qasm, output=OutputFormat.OPENQASM3, options=CompilationOptions(verify=True)
)
print(checked.source)
```

The check starts at the marked QCO entry before optimization. It compares all
quantum inputs, allowing a global phase. Unbound angles select
[ZX verification](ZX.md#check-equivalence) for all real assignments. Set the
tolerance to zero for exact ZX verification. Terminal readout compares the joint
probabilities of all returned bits. Resets and measurement-dependent control are
unsupported. To allow numerical synthesis error, set `verification_tolerance` or
`--verification-tolerance` with `--verify`. The default normalized distance
tolerance is `1e-10`. See
[verification semantics](../dd_package.md#verify-a-compiled-program) for limits
and the standalone API.

For coherent comparisons, the verifier uses the input and output layouts to
match wires after routing {cite:p}`burgholzerVerifyingResultsIBM2020`. Use
`verify=True` during compilation if optimization can remove idle qubits. The
compiler retains their original positions for this check. A later check of the
exported program alone may lack that information.

The compiler checks one endpoint per program.

- Default untargeted QC and OpenQASM compilation re-imports the output when
  optimization preserves every input slot in order.
- Python re-imports a returned Qiskit circuit or explicit QPY bytes unless the
  caller strips the target layout. A missing input or lost output label at
  re-import can make verification fail.
- Other paths check optimized or routed QCO while the compiler still knows the
  source wire identities. This includes compacted native inputs, `jeff`, QIR,
  IQM JSON, CLI QPY and device payloads. The check then excludes final lowering
  and serialization.

Raw `QC_IMPORT` and `QCO` outputs stop before optimization and cannot request
verification.

## Emit OpenQASM

Request {py:attr}`~mqt.core.mlir.OutputFormat.OPENQASM3` to emit the program
after the normal QCO optimization and conversion back to QC:

```{code-cell} ipython3
openqasm = compile_program(bell_qasm, output=OutputFormat.OPENQASM3)
print(openqasm.source)
```

The returned {py:class}`~mqt.core.mlir.OpenQASMProgram` owns its source and can
write it directly:

```{code-cell} ipython3
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    path = Path(directory) / "bell.qasm"
    openqasm.write(path)
    reparsed = QCProgram.from_openqasm_file(path)

assert reparsed.is_valid
```

For direct export, {py:meth}`~mqt.core.mlir.QCProgram.to_openqasm3` preserves
the qubit layout and output registers of the QC program. It consumes the program
even on failure. Set `copy=True` to keep the original. The resulting
{py:class}`~mqt.core.mlir.OpenQASMProgram` can be passed directly to
{py:func}`~mqt.core.mlir.compile_program`:

```{code-cell} ipython3
recompiled = compile_program(openqasm, output=OutputFormat.QC_IMPORT)
assert isinstance(recompiled, QCProgram)
```

The exporter supports structured control flow and runtime indices for program
qubits and classical bits. Mapped physical qubits must have fixed indices.
Export fails if the program still contains runtime safety assertions or
undefined values that are still used. See {doc}`OpenQASM` for the complete
support table.

## Use Qiskit circuits directly

Install {code}`mqt-core[qiskit]` with a supported version listed in
{doc}`qiskit`. Compiling a {py:class}`~qiskit.circuit.QuantumCircuit` for a
Qiskit backend returns a circuit by default:

```{code-cell} ipython3
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2

qiskit_bell = QuantumCircuit(2, 2)
qiskit_bell.h(0)
qiskit_bell.cx(0, 1)
qiskit_bell.measure(range(2), range(2))

backend = GenericBackendV2(3, basis_gates=["sx", "x", "rz", "cx"])
compiled_qiskit = compile_program(qiskit_bell, target=backend)
assert isinstance(compiled_qiskit, QuantumCircuit)
assert compiled_qiskit.num_qubits == backend.num_qubits
assert compiled_qiskit.layout is not None
```

Omit `target` for target-independent optimization. Use
{py:meth}`~mqt.core.mlir.QCProgram.from_qiskit` to work with the typed compiler
programs directly. {py:meth}`~mqt.core.mlir.QCProgram.to_qiskit` and
{py:meth}`~mqt.core.mlir.QCOProgram.to_qiskit` export the current program and
consume it by default, including when export fails. Pass `copy=True` to preserve
it, and `target=target` to map compiler site IDs to physical qubits:

```{code-cell} ipython3
direct = QCProgram.from_qiskit(qiskit_bell)
restored = direct.to_qiskit(copy=True)
assert direct.is_valid
assert restored.count_ops() == qiskit_bell.count_ops()
```

See {doc}`qiskit` for supported circuit features and translation limitations.

## Run passes explicitly

{code}`QCProgram`, {code}`QCOProgram`, {code}`JeffProgram`, and
{code}`QIRProgram` own their MLIR modules. Conversions between these MLIR-backed
program objects consume their source by default, avoiding an implicit copy of a
potentially large module. Pass {code}`copy=True` when the source must remain
available. {code}`OpenQASMProgram` instead owns immutable source text and
remains reusable when passed to {code}`compile_program`.

`cleanup()` folds classical expressions, removes structural scaffolding and
normalizes global phases. To cancel, combine or specialize quantum gates, use a
pass such as `simplify-quantum` or `merge-single-qubit-rotation-gates` with
`run_pass_pipeline()`.

The following example keeps the imported QC program, applies transformations to
QCO, and converts the result back to QC:

```{code-cell} ipython3
qc = QCProgram.from_openqasm_str(bell_qasm)
qco = qc.to_qco(copy=True)
qco.cleanup()
qco.run_pass_pipeline("merge-single-qubit-rotation-gates")
qco.run_pass_pipeline("hadamard-lifting")
final_qc = qco.to_qc()

assert qc.is_valid
assert not qco.is_valid
print(final_qc.ir)
```

Use the same pass names and options in C++ (`runPassPipeline`), Python
(`run_pass_pipeline`) and the compiler driver (`--pass-pipeline`). For example,
to decompose gates on four or more qubits before the default optimizations, run
the following command.

```console
mqt-core compile input.qasm \
  --pass-pipeline='decompose-multi-controlled{min-qubits=4},mqt-qco-default'
```

By default, the compiler assumes that allocated program qubits start in
$|0\rangle$. For example, `decompose_multi_controlled()` can borrow an idle
qubit as a clean ancilla. If you then run the compiled circuit on a state where
that qubit starts in $|1\rangle$, the result can change.

For a subcircuit that accepts arbitrary inputs, set
`qubits_initially_zero=False` on import or set
`program.qubits_initially_zero = False` before the first optimization. This
keeps idle program qubits and lets the compiler borrow them only if it can
restore their state and correlations for every input. An explicit reset still
establishes a known zero.

```{code-cell} ipython3
block = QCProgram.from_openqasm_str(
    'OPENQASM 3; include "stdgates.inc"; qubit[5] q; ctrl(3) @ sx q[0], q[1], q[2], q[3];',
    qubits_initially_zero=False,
).to_qco()
block.decompose_multi_controlled()
block.cleanup()
assert not block.qubits_initially_zero
assert block.inspect().num_qubits == 5
```

Copies, conversions between QC and QCO, and MLIR files retain the setting.
[Qiskit and QPY](qiskit.md#compiler-targets) carry it in circuit metadata. Set
it again when importing OpenQASM. Changing it later cannot undo earlier
optimizations. When compiling an external circuit directly, pass
`options=CompilationOptions(qubits_initially_zero=False)` to `compile_program`.
The resulting QC or QCO program retains the setting. Default options respect the
program's input assumption.

In C++, call `program.setQubitsInitiallyZero(false)` or set
`CompilationOptions::qubitsInitiallyZero` to `false`. On the command line, pass
`--qubits-initially-zero=false`. The compiler's `--verify` checks all program
inputs regardless of this setting. To check a circuit with selected inputs fixed
to zero, use `zero_inputs` in the
[standalone verifier](../dd_package.md#verify-a-compiled-program).

You can also pass a pipeline to `compile_program`.

```{code-cell} ipython3
custom = compile_program(
    bell_qasm,
    output=OutputFormat.QCO_OPTIMIZED,
    qco_pipeline="hadamard-lifting,merge-single-qubit-rotation-gates",
)
assert custom.is_valid
print(custom.ir)
```

The default pipeline uses `merge-single-qubit-rotation-gates` to combine
adjacent single-qubit gates first. It also merges isolated rotations about the
same axis across controlled gates on the same wire. On any control qubit, you
can mix `rz`, `p`, `z`, `s`, `sdg`, `t`, and `tdg`. The pass preserves the phase
difference between `rz` and `p`, even inside a controlled operation.

On a target qubit, the controlled operation must apply just one gate about the
same axis. RX rotations can cross controlled X, SX, SXdg, or RX gates. RY
rotations can cross controlled Y or RY gates. The Z-axis gates listed above can
cross controlled versions of any gate in that list.

For example, `rx(a)`, a CX targeting the same qubit, and `rx(b)` become the CX
followed by `rx(a + b)`. Both angles can be runtime inputs.

Inside `pow` and in gate definitions it calls directly or indirectly, the pass
only merges adjacent gates. Moving a rotation across a control can introduce
rounding errors that change the square root of an eigenvalue near −1.

After rotation merging, the default pipeline groups controlled gates with the
same ordered controls and targets. Canonicalization cancels named inverses and
combines constant rotations inside each group, retaining controlled phase.
Runtime bodies remain grouped for later binding or explicit fusion. Grouping
follows the same linear wires within one block, across independent operations
and scalar parameter computations. It preserves loop structure and does not
combine across iterations. The standalone pass is `combine-controlled-gates`.

Pauli twirling is available as an opt-in textual pass. It supports CX, CZ, ECR,
and iSWAP gates, keeps every inserted Pauli operation (including identities)
explicit, and preserves the exact global phase. The seed defaults to {code}`42`:

```{code-cell} ipython3
twirled = compile_program(bell_qasm, output=OutputFormat.QCO)
twirled.run_pass_pipeline("pauli-twirl-2q-gates{seed=42}")
print(twirled.ir)
```

Each invocation produces one deterministic realization; omitting the seed
reproduces the realization selected by {code}`seed=42`. To construct an ensemble
for noise tailoring, transform copies with different seeds, execute them, and
aggregate their measurement results. Different seeds are not guaranteed to
produce distinct realizations.

This is a raw-QCO transformation. It does not place twirling relative to target
mapping or synthesis and does not guarantee that the result uses a target's
native gate set. Target-aware twirling is not currently available through the
target compilation pipeline.

Qubit reuse reduces the number of physical qubits needed by scheduling
independent parts of a circuit in sequence. Two independent measured qubits can
share a physical qubit if it is reset between uses. Run the `reuse-qubits` pass
to apply this transformation directly, or the `mqt-qubit-reuse` pipeline to
prepare the program first.

The Bell circuit above needs two qubits for the controlled X. The combined
pipeline moves the control measurement before the gate and uses its result to
decide whether to apply X. It can then reset the first qubit and reuse it for
the target. This preserves the measured correlations. Use this transformation
only when you need the measurement results and can discard the quantum state.

```{code-cell} ipython3
raw_reuse = QCProgram.from_openqasm_str(bell_qasm).to_qco()
composite_reuse = raw_reuse.copy()
raw_reuse.run_pass_pipeline("reuse-qubits")
composite_reuse.run_pass_pipeline("mqt-qubit-reuse")

assert raw_reuse.inspect().num_qubits == 2
assert composite_reuse.inspect().num_qubits == 1
counts = sample(composite_reuse, shots=128, seed=7)
assert set(counts) == {"00", "11"}
print(counts)
```

The same flows can be composed with the default optimization pipeline in the
compiler driver:

```console
mqt-core compile input.qasm --emit=qco-optimized \
  --pass-pipeline='builtin.module(reuse-qubits,mqt-qco-default)'
mqt-core compile input.qasm --emit=qco-optimized \
  --pass-pipeline='builtin.module(mqt-qubit-reuse,mqt-qco-default)'
```

The {code}`mqt-qubit-reuse` pipeline can also remove gates whose results are
unused, including operations on unmeasured qubits.

Both flows can reuse all or part of a register. Suppose registers `a` and `b`
each contain two qubits. The circuit measures `a[0]` for the last time, then
uses `a[1]` and `b[1]` to control an X gate on `b[0]`. If this is the first use
of `b[0]`, the compiler can reset `a[0]` and use it for `b[0]`. The circuit then
needs three physical qubits. If both qubits of `a` finish before `b` starts, two
physical qubits suffice.

The compiler schedules individual qubits and slots of fixed-size registers
together. It can reuse a slot within the same register or across registers of
different sizes. Repeated accesses at the same constant index continue the same
qubit until its last use. Each insertion must return the qubit to the slot it
came from. When a circuit accesses every slot in a register, the compiler groups
the remaining qubits by their last use. When it accesses only part of a
register, the compiler keeps just the individual qubits it needs.

Dynamic indices and registers carried through control flow prevent register
reuse. Apply reuse before placement so the compiler can assign a site to each
remaining qubit.

Omit {code}`qco_pipeline` or pass {code}`None` to use the compiler default with
layout tracking. Every string, including {code}`"mqt-qco-default"`, selects a
custom pipeline. Custom pipelines require an output beyond raw
{code}`OutputFormat.QCO` and cannot be combined with a target. Both
{code}`qco_pipeline` and {code}`--pass-pipeline` accept a comma-separated list
of passes with or without the enclosing {code}`builtin.module(...)`.

To optimize a QCO program while retaining helper calls, use
`qco_program.run_pass_pipeline("quantum-ipo")` or run the registered pipeline on
QCO input:

```console
mqt-core compile helpers.mlir --run-pipeline --pass-pipeline='builtin.module(quantum-ipo)'
```

MLIR propagates shared classical constants and removes unused private helpers.
At ordinary calls ({code}`func.call`), the pipeline can pass individual register
slots as qubits. It reuses scratch in private helpers before moving eligible
allocations into the caller. For example, two successive calls can share a
temporary qubit with a reset between uses.

Use {code}`quantum-ipo,reuse-qubits` to share qubits across calls in the entry
point. The scheduler treats each eligible call as one operation. It can reuse a
qubit after its last use in a call, even when its release appears later. The
helper and its callees must use only the qubits passed to them.

To inline helpers that retain local scratch, use
{code}`quantum-ipo,inline,symbol-dce`. Mapping and Base QIR require allocations
in the entry block. Adaptive QIR can keep local scratch when the target supports
dynamic qubit management.

For ordinary calls and named gate calls ({code}`qco.call`), the pipeline
specializes helpers for exact constant angles and, at forward calls, known qubit
states. It revisits specialization after hoisting because callers now supply
fresh scratch qubits. Finally, it cancels inverse gates at either end of a
private helper. If only some callers cancel a fixed single-qubit gate, the
others can keep that gate at their call sites. At helper inputs, the pipeline
allows up to one extra stored gate per call site in total to reduce the number
of gates executed.

## Serialize programs and generate QIR

{py:class}`~mqt.core.mlir.JeffProgram` holds MLIR in the {code}`jeff` dialect.
Use {py:meth}`~mqt.core.mlir.JeffProgram.to_bytes` or
{py:meth}`~mqt.core.mlir.JeffProgram.write` to serialize it. The bytes or file
can be loaded and compiled again in a later process.

The [`jeff` guide](../jeff.md) describes buffer and file interfaces and the
supported conversion. The {doc}`exchange tutorial <../tutorials/jeff_exchange>`
checks phase and structured control flow across a serialization handoff.

```{code-cell} ipython3
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    path = Path(directory) / "bell.jeff"
    jeff = compile_program(bell_qasm, output=OutputFormat.JEFF)
    jeff.write(path)
    restored = compile_program(path, output=OutputFormat.QC)

assert restored.is_valid
```

For an already compiled QC program, use
{py:meth}`~mqt.core.mlir.QCProgram.to_iqm_json` with its target to serialize
PRX/CZ gates and terminal readout without routing or synthesis. The exporter
normalizes and discards entry-point global phase, uses target site names, and
requires one terminal measurement for each output bit.

To generate QIR, select a target profile. {py:class}`~mqt.core.mlir.QIRProgram`
provides the QIR MLIR through {py:attr}`~mqt.core.mlir.Program.ir` and the
translated LLVM IR through {py:meth}`~mqt.core.mlir.QIRProgram.to_llvm_ir`.
Compilation to Base unrolls counted loops whose bounds and steps fold to
constants and folds their classical expressions, with a limit of one billion
cloned loop-body operations. Use Adaptive QIR for runtime-dependent loops or to
retain structured iteration.

```{code-cell} ipython3
qir = compile_program(bell_qasm, output=OutputFormat.QIR_BASE)
assert qir.profile is QIRProfile.BASE
print(qir.to_llvm_ir())
```

Use {py:meth}`~mqt.core.mlir.QIRProgram.to_bitcode` to obtain LLVM bitcode as
{code}`bytes`, or {py:meth}`~mqt.core.mlir.QIRProgram.write_bitcode` to write a
{code}`.bc` file directly. These exports consume the program; set `copy=True`
when another export or inspection must follow. The
[QIR guide](../qir/index.md#execute-llvm-text-or-bitcode) compiles both
profiles, inspects capability flags, and executes the generated bytes with DDSIM
through QDMI.

MQT Core selects the QIR serialization from the output filename. Use {code}`.ll`
for textual LLVM IR and {code}`.bc` for LLVM bitcode:

```console
mqt-core compile input.qasm --emit=qir-base -o output.ll
mqt-core compile input.qasm --emit=qir-adaptive -o output.bc
```

Writing QIR to standard output also produces textual LLVM IR. All other output
filenames, including filenames without an extension, produce bitcode.

The {doc}`QC <QC>`, {doc}`QCO <QCO>`, and {doc}`QTensor <QTensor>` references
describe the underlying operations. See {doc}`Conversions` for conversions
between dialects.
