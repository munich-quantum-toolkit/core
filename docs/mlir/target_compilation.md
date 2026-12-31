---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
---

# Compile for a QDMI device

A device can execute only certain gates, often on specific pairs of qubits.
`compile_program` translates your program to those gates and assigns its qubits
to suitable device sites. It returns a
{py:class}`~mqt.core.mlir.CompiledProgram` containing the serialized program and
the information needed to interpret its results. You can submit that program
repeatedly with `submit_program`.

The example below uses the local DDSIM simulator. For a comparison of hardware
targets, see the
{doc}`hardware-compilation tutorial <../tutorials/hardware_compilation>`.

## Python

If you just need counts, pass a device ID to {py:func}`~mqt.core.mlir.sample`.
MQT Core opens only that device, compiles the program, waits for the job and
returns counts in the program's output order.

```{code-cell} ipython3
from mqt.core.mlir import sample

bell_qasm = """OPENQASM 3;
include "stdgates.inc";
qubit[2] q;
bit[2] result;
h q[0];
cx q[0], q[1];
result = measure q;
"""
device_id = "mqt.ddsim.default"
print(sample(bell_qasm, target=device_id, shots=64))
```

To inspect the program or track the job, separate compilation from submission.
Open the device once to share the same session across calls.

```{code-cell} ipython3
from mqt.core.mlir import compile_program, submit_program
from mqt.core.qdmi import Job, builtin_driver

device = builtin_driver.open_device(device_id)
compiled = compile_program(bell_qasm, target=device)
job = submit_program(compiled, target=device, num_shots=64)
if not job.wait() or job.check() != Job.Status.DONE:
    raise RuntimeError("The job did not complete successfully.")
print(compiled.decode_counts(job.get_counts(), 64))
```

You can reuse the compiled program with `sample(compiled, target=device)`. When
you pass an ID instead, each call opens a fresh session. Pass
[session settings](../qdmi/driver.md#set-session-parameters) with the ID, for
example `sample(bell_qasm, target=device_id, session_parameters=settings)`. The
same keyword works with `compile_program`, `serialize_program`, `submit_program`
and `TargetEnvironment.from_device`. For a target snapshot, use
`CompilerTarget.from_device(device)`. To use another QDMI driver, open a
[session](../qdmi/driver.md#driver-selection) and pass the device returned by
`session.get_device(device_id)`.

For `compile_program`, `target` accepts a device, registered device ID,
{py:class}`~mqt.core.mlir.CompilerTarget`,
{py:class}`~mqt.core.mlir.TargetEnvironment`, or Qiskit backend/target. Device,
`QDMIBackend`, and non-Qiskit device environment targets return a
`CompiledProgram`. Other Qiskit backends, targets, and Qiskit output
environments return a `QuantumCircuit`. An explicit `output` selects another
representation. For a `CompilerTarget` or a non-Qiskit gate-set environment, the
default preserves the input's program family.

Use `TargetEnvironment.from_qiskit(target, strict=True)` to reject applicable
gates or constraints MQT Core cannot represent. It imports control flow as
execution capabilities. For native synthesis, pass the circuit's width as
`native_num_qubits` to import a gate-set target and skip wider gates.

A list or tuple of one input kind returns results in input order. Typed MLIR
inputs are consumed unless `copy=True`; source text and Qiskit circuits remain
reusable. A failed batch compilation returns no results, but processed typed
inputs may already be consumed.

Before submission, MQT Core checks that the destination supports the sites,
operations, connectivity, and program features recorded during compilation. IQM
JSON also requires matching site names. A change in calibration values alone
does not invalidate the compiled program. To submit program text or bytes
directly, use `device.submit_job`.

See [placement and routing](#placement-and-routing) for site eligibility and
[resonator-mediated compilation](#resonator-mediated-compilation) for MOVE
routing on supported devices.

### Unused qubits

Device compilation removes unused qubits before checking whether the program
fits on the device. For custom pipelines, `remove-unused-qubits` removes unused
allocation/release pairs, and the QC and QTensor register-shrinking passes
remove unused slots. Canonicalization alone retains allocations. A gate-set
target retains the program's qubits because no device placement is requested.

### Choose a format

```{code-cell} ipython3
from mqt.core.mlir import TargetEnvironment
from mqt.core.qdmi import ProgramFormat

environment = TargetEnvironment.from_device(device, program_format=ProgramFormat.QASM3)
compiled = compile_program(bell_qasm, target=environment)
print(f"Selected format: {compiled.program_format}")
```

Device defaults prefer QPY when a supported Qiskit version is installed,
OpenQASM 3, the QIR Adaptive Profile, IQM JSON, the QIR Base Profile, then
OpenQASM 2. For each QIR profile, the compiler prefers bitcode over text. An
environment selects an executable device format and can be reused for
compilation and serialization. `output` selects an inspection or interchange
representation. `QC_IMPORT` and raw `QCO` stop before target compilation and
cannot take a target. `jeff` output does not retain hardware placement.

OpenQASM includes its standard gate library. Targeted output retains native
calls; nonstandard names require receiver definitions, and standard names must
keep their standard semantics. Provider packages adapt service syntax. The
exporter uses the lowest required language version and omits explicit `output`
designations when every eligible value is an output. See {doc}`OpenQASM` and
{doc}`../qir/index` for supported formats and their requirements.

### Terminal readout and results

Use {py:func}`~mqt.core.mlir.serialize_program` for an already-native Qiskit
circuit or `QCProgram`. It serializes without synthesis, routing, or quantum
optimization. Physical site IDs must exist on the target. The device must
support each emitted operation, its parameter values and its ordered placement.
For CZ, QIR and IQM JSON keep the requested order if the device supports it.
Otherwise they try the same two sites in reverse order.

For programs whose qubits already name physical sites, serialization arranges
final measurements in ascending site order in one register. The program can
measure a subset of sites, send measurements to different output positions,
repeat a measurement, or leave output positions at zero. MQT Core records how to
reconstruct those requested outputs from the device's measurement order.

Operations on unmeasured qubits can move before the final measurements. A
barrier on a measured qubit preserves the order of its measurement. IQM JSON can
reuse a measured qubit in a native gate call. Other formats require native calls
to precede terminal readout. Calls to functions with defined bodies are rejected
by this readout conversion because they may access physical sites that are not
visible in the call's arguments. Programs with dynamically allocated qubits
retain their classical outputs, subject to the selected exporter's restrictions.
Provider libraries handle service requirements such as simulator qubit
declarations and measurement of every qubit.

OpenQASM 3 uses plain classical declarations as implicit outputs unless a
non-output classical variable is emitted at global scope. In that case, output
qualifiers distinguish the returned values. Programs without outputs may expose
unused temporaries as implicit outputs.

Some OpenQASM 3 samplers accept only register comparisons and return every
declared bit register. For these targets, QDMI compilation places result bits
before temporary bits. The result layout discards the temporary bits when
decoding samples. Ordinary OpenQASM exports retain explicit outputs when the
program uses temporary storage.

A QPY circuit may need temporary classical bits for intermediate measurements.
These bits precede the program outputs in Qiskit bit order. The compiled
program's result layout omits them when decoding samples.

When device measurement order differs from the program's output order, the
compiled program stores a {py:class}`~mqt.core.mlir.ResultLayout` describing the
mapping. `sample` applies it for you. QDMI jobs return raw device results. Keep
the compiled program alongside the job; passing source directly to
`submit_program` is rejected when this mapping would be needed.

To decode counts or individual shots yourself, use the compiled program's result
layout.

```python
counts = compiled.decode_counts(job.get_counts(), 64)
samples = compiled.decode_shots(job.get_shots(), 64)
```

These helpers ignore ASCII register-separator spaces, validate binary digits,
width, and the requested shot total, and reconstruct logical output order.
`decode_counts` merges equal outcomes; `decode_shots` preserves shot
correlations. Qiskit's job adapter applies this decoding and register formatting
automatically.

To decode raw results after restarting Python, save the result width and layout
for each program alongside its job ID and program index. The device cannot
recover the frontend mapping from the job ID alone.

```python
from mqt.core.mlir import ResultLayout, decode_counts

result_width = compiled.result_width
layout = compiled.result_layout
saved = None if layout is None else {"raw_width": layout.raw_width, "bits": layout.bits}

# After retrieving the job and loading result_width and saved for its first program
restored = None if saved is None else ResultLayout(**saved)
counts = decode_counts(job.get_counts(0), result_width, 64, restored)
```

### Compilation options

```python
from mqt.core.mlir import CompilationOptions, MappingOptions

options = CompilationOptions(seed=7, mapping=MappingOptions(trials=4, iterations=2))
compiled = compile_program(bell_qasm, target=device, options=options)
```

{py:class}`~mqt.core.mlir.CompilationOptions` owns randomness, timing,
statistics, and mapping controls. See {ref}`compiler-profiling` for action
traces. Repeatable mapping requires the same build, input, target, seed, and
explicit trial count. Sampling uses a separate seed. See `place-and-route` for
routing costs and search limits, and `target-native-synthesis` for supported
gates and runtime parameters. Both passes are documented in {doc}`QCO`.

On all-to-all targets, MQT Core can keep named controlled gates such as `ccx`,
`ccz` and `cswap` at supported placements. For example, declare `ccx` with arity
three and zero parameters. On explicit coupling graphs, MQT Core decomposes
these gates before routing unplaced program qubits.

MQT Core simplifies controlled gates in straight-line code, branches and counted
loops. It keeps a known state after a branch only if all arms agree. Inside a
loop, the state must hold on entry and after every iteration. For example, a CZ
acts as Z on its control when the target stays in state one. A CX has no effect
when its target stays in the $|+\rangle$ state.

A reset prepares zero. The default pipeline can also use the initial zero state
of allocated qubits in a program with only classical results. Staged
compilation, verification and requests to preserve the unitary keep program
inputs arbitrary.

On an explicit coupling graph, a shared control can travel back along the same
route when a circuit reuses Toffoli control pairs. MQT Core can reverse the
return sequence if only the shared control depends on earlier gates in that
sequence. Unrelated operations may intervene. The shared control can be either
operand of each gate.

The compiler keeps the original routing search. If no other control grouping
competes, it selects the cheapest logical network for the reversed order before
routing. It tries up to three additional starting layouts for that network,
subject to the requested trial limit.

After native synthesis and readout cleanup, the compiler compares each surviving
reversal with the same winner of the original search. It accepts a reversal only
if it improves at least one of the one-qubit count, two-qubit count, two-qubit
depth and total depth without increasing any of them.

Controlled-gate decomposition can borrow allocated qubits as ancillas when this
reduces the estimated cost of entangling gates. It restores their states and
correlations. Before routing on an explicit topology, the compiler can also use
spare sites for clean {term}`ancillas <ancilla>`. These qubits start and end in
the zero state, so successive loops and branches can reuse them. The layout
counts borrowed program qubits as inputs and excludes the extra ancillas.

For controlled rotations, the compiler stops at three controls because another
step would cost more CX gates than it saves. A controlled X can use a balanced
decomposition with one clean ancilla if the full ladder does not fit. See
`decompose-multi-controlled` in {doc}`QCO` for eligibility and target
restrictions.

### Define a target

A {py:class}`~mqt.core.mlir.CompilerTarget` describes hardware without
connecting to it. This example has three physical sites and two ordered CNOT
placements:

```{code-cell} ipython3
from mqt.core.mlir import CompilerTarget, OutputFormat

target = CompilerTarget(
    3,
    connectivity=CompilerTarget.Connectivity([(0, 1), (1, 2)]),
    native_operations=CompilerTarget.NativeOperations([
        CompilerTarget.OperationCapability("u", 1, 3),
        CompilerTarget.OperationCapability("cx", 2, 0, site_tuples=[(1, 0), (1, 2)]),
        CompilerTarget.OperationCapability("measure", 1, 0),
    ]),
)
mapped = compile_program(bell_qasm, target=target, output=OutputFormat.QC)
```

Each operation capability describes a gate's qubit and parameter counts, the
ordered sites on which it can act, and any parameter restrictions or calibration
values. Represent alternative implementations as separate capabilities.

For a target with timing metadata, `target.duration_unit.seconds` gives the
length of one device tick in seconds, including the scale factor. It accepts all
QDMI SI symbols from `qs` to `Qs` and returns `None` if a tick has no
representable physical duration.

Physical site IDs can start above zero or have gaps. For sites 1, 2, and 5,
{py:attr}`~mqt.core.mlir.CompilerTarget.num_sites` is 3 and
{py:attr}`~mqt.core.mlir.CompilerTarget.max_site_id` is 5. A gate-set target has
no sites and reports `None` for its maximum site ID.

Use {py:class}`~mqt.core.mlir.TargetEnvironment` with a
{py:class}`~mqt.core.mlir.PayloadSpecification` to restrict the output format
and supported control flow explicitly. A QDMI format list alone does not
describe these restrictions; the adapter uses the compiler-supported format
baseline.

When a target is created from a QDMI device, it records the reported gate
placements and calibration. Some gates may be available only on particular
sites. The compiler checks each emitted operation at its assigned sites.

This interface supports circuit-model devices, but not neutral-atom zone models.
The bundled SC targets describe hardware for compilation and do not execute
programs; see {doc}`../qdmi/sc_device`.

Use {py:meth}`~mqt.core.mlir.CompilerTarget.to_qiskit` to transpile with Qiskit
against a hardware snapshot. No job submission or execution format is required.

```python
from mqt.core.mlir import CompilerTarget
from mqt.core.qdmi.builtin_driver import open_device

device = open_device("mqt.sc.default")
target = CompilerTarget.from_device(device).to_qiskit()
```

Each call creates a fresh Qiskit target with the reported physical site IDs,
native gate placements and available calibration data. Use the QDMI backend when
you need control flow or directives specific to an execution format.

Qiskit requires explicit qubit tuples for timed instructions. A timed two-qubit
gate on an all-to-all device with `n` sites needs `n * (n - 1)` ordered pairs.
Coherence data needs one entry per physical ID through the largest ID, including
gaps. Large all-to-all devices and sparse site IDs can therefore require
substantial memory.

Qiskit cannot schedule a timed zero-qubit gate and run layout on the same
target. Export rejects such gates. Global instructions on three or more qubits
require dense site IDs and no timing. Standard gate names must match Qiskit's
qubit and parameter counts. Variadic operations need a recognized Qiskit gate. A
variadic X provides CX on the device couplings. An explicit CX takes precedence
on the placements it covers.

A target describes supported angles. Check the mapped circuit against
`target.instruction_supported()` when using a transpiler that can emit other
angles for fixed or bounded rotations.

QDMI target snapshots omit `cc_prx` and `measure_ff`. They do not describe which
IQM drive channels can react to a given measurement.

Use `CompilerTarget.SiteTuple` to attach duration or fidelity to a placement;
plain tuples represent placements without calibration. A native operation on two
sites requires a coupling. With no listed placements, it is available on every
coupling in either order. A list specifies the supported ordered pairs. Branch
exits and loop backedges must retain compatible physical sites.

A fidelity of zero marks a placement that does not work, such as a broken
coupler. The target omits it, so the compiler uses other sites. A placement
without a fidelity, or with a low one, stays available.

Global phase is a native operation like any other. Compile for a target that
lists `gphase` to keep the program-wide phase. Otherwise, and always for IQM
JSON, compilation and export drop the entry-point global phase, which no
measurement can observe. Compilation keeps phases in controlled operations and
reusable gate definitions because they can affect relative phase.

By default, target compilation preserves the joint readout probabilities. For
straight-line circuits, it removes diagonal gates such as `cz` and `rzz` when
every affected qubit reaches a computational-basis measurement or reset through
only basis permutations. Gates such as `x` and `cx` can change the measured bits
and cannot be discarded on that basis alone. A basis change such as `h` can make
a phase observable and stops this simplification.

A Z rotation on a fresh qubit or immediately after reset or measurement changes
only the phase of a computational basis state. MQT Core can omit it even when
the measurement outcome is unknown. For example, a single equatorial pulse can
prepare the plus state from zero before a branch.

If you plan to remove the final measurements and reuse the circuit coherently,
set `CompilationOptions(preserve_unitary=True)` in Python,
`CompilationOptions::preserveUnitary` in C++, or `--preserve-unitary` on the
command line. This keeps relative phases before measurement and reset.
Standalone `synthesize_for_target` always keeps them. The target's global phase
policy still applies. The `verify` option still checks joint probabilities for
measured programs.

A phase on the control of a `cx` commutes with the gate. If the target still
changes basis, MQT Core can keep the phase available for fusion during native
synthesis. After selecting a native circuit, MQT Core repeats the readout
simplification to remove final Z rotations introduced by decomposing gates such
as `h`.

### Native single-qubit gates

An unrestricted `rz` or `p` and either `sx` or its inverse `sxdg` form a
single-qubit basis. MQT Core can use a native `x` for half turns.

For targets with Hadamard and an unrestricted `rz` or `p`, MQT Core can
implement the X rotation in a ZXZ decomposition as $H R_Z(\theta) H$. A general
single-qubit gate then needs at most two Hadamards and three Z rotations, even
when its angles are known only at runtime. Each `p` used for a Z rotation
contributes a compensating global phase.

The
[GPi/GPi2 gate set](https://docs.ionq.com/features/getting-started-with-native-gates)
uses half and quarter turns about an equatorial axis. MQT Core's `gpi` synthesis
option represents these using `R(π, φ)` and `R(π/2, φ)`, where `φ` is the axis
angle in radians. A general single-qubit gate needs at most three pulses.
Equatorial half and quarter turns need one pulse, and Hadamard and general Z
rotations need at most two. Between diagonal gates, the compiler can use two
quarter turns for an arbitrary rotation and carry the remaining Z rotation
forward. It adjusts the axes of later pulses. At measurement or reset, default
target compilation discards the remaining rotation. Standalone synthesis and
compilation with `preserve_unitary=True` emit it.

These rotation matrices differ from the native gate matrices by

```{math}
\operatorname{GPi}(\phi) = i R(\pi, \phi), \qquad
\operatorname{GPi2}(\phi) = R(\pi/2, \phi).
```

Native OpenQASM 3 and QIR export emit a global phase of `-π/2` when replacing
`R(π, φ)` with `gpi(φ)` for a target that supports `gphase`. A target without
`gphase` drops global phase, so its payload omits the correction; export without
a target to keep the exact phase. OpenQASM 2 has no global phase. The `gpi2`
gate needs no phase correction. MQT Core's OpenQASM angles are in radians.
IonQ's API expresses the phase in turns, so the same axis angle there is
`φ / (2π)`. Check the destination interface's units when exchanging these gates.

MQT Core's default OpenQASM import mode accepts `gpi(φ)`, `gpi2(φ)`, and the
two-qubit `zz(θ)` alias of `rzz(θ)` with these radian definitions. Native QIR
calls take the same parameters as the target operation, such as
`__quantum__qis__gpi__body(double, ptr)` and
`__quantum__qis__sqrt_iswap__body(ptr, ptr)`. External gate calls with these
names match the same target operations. The DDSIM device executes both payload
kinds, so target-native IonQ programs can be simulated before submission.

### Placement and routing

Placement assigns each qubit in the input program (a {term}`program qubit`) to a
hardware location. Routing then inserts operations that let interacting qubits
reach connected sites. The
{py:attr}`~mqt.core.mlir.CompilerTarget.placeable_sites` property lists
candidate sites: each must support a compiler-recognized single-qubit gate with
the expected parameter count. If the target advertises measurement, each
candidate must also support readout. Reset and barriers alone do not make a site
placeable. Targets with unrestricted native-operation support allow every site.

A candidate site need not support every operation in the circuit or be connected
to every other candidate. Target preparation can narrow this set to a connected
subset. If that subset lacks a common single-qubit synthesis basis, preparation
excludes candidates that cannot support any complete single-qubit basis and
tries placement once more. Missing optional gates do not exclude a site.

Without a common basis, the compiler can still use native operations. For
example, it can keep two fixed-angle rotations even when the target does not
support their sum. Compilation fails if a remaining gate requires synthesis.
This can include a SWAP inserted by routing or a CX in the reverse direction.

A physical link may have no calibrated two-qubit gate. When all two-qubit
operations list their placements, routing uses the union of those pairs. Either
operand order connects a pair. Native instructions still respect the reported
order. Preparation keeps the largest connected component, including any
[virtual resonator connections](#resonator-mediated-compilation). If only links
are missing, idle qubits and unused register slots can be left out of placement.
An attached layout still requires space for every input. When the remaining
qubits or fixed sites do not fit, the compiler keeps the physical graph. This
allows native gates on a connected pair alongside independent readout on an
isolated site.

For device placement, the compiler reuses scratch qubits across inlined calls,
nested loops and branches. Allocate and release each scratch qubit in the same
block. Sequential lifetimes and alternative branches can share a site. Allocate
qubit registers in the entry block.

Each iteration starts with clean scratch. For example, the compiler recognizes a
pair of controlled $X$ gates that act on the scratch qubit with unchanged
controls. Between the two gates, the scratch qubit can control other gates. If
the compiler cannot prove that the qubit returns to $|0\rangle$, reuse requires
reset. For calls in the entry block, the compiler can instead allocate separate
sites when reset is unavailable.

After routing and native synthesis, MQT Core can move a straight-line circuit to
better calibrated sites on an explicit coupling graph. The compiler tries up to
4,096 site assignments across the search. It preserves the native gates, operand
order and logical readout. A new calibration can therefore change physical site
IDs even with the same seed.

The search maximizes the product of reported gate and readout fidelities. This
score estimates relative placement quality. It cannot predict application
accuracy or guarantee the best placement. Operations without any calibration
only constrain which sites are legal. Applying the same single-qubit operation
equally often to every site contributes the same score to every placement, so
the search ignores it. For other partially calibrated operations, the compiler
avoids unknown values and keeps the original placement if its score is unknown.
Fixed physical inputs, delays, virtual CZs and targets with overlapping native
spellings are excluded. Two spellings of the same operation do not overlap if
they fix different angles.

When CZ is available on every routing edge, its operand order alone cannot
improve the cost of an adjacent placement. The mapper can skip ranking such
placements when the interactions cannot benefit from routing and all other
operations have uniform support. An extra gate on a subset of edges keeps the
cost comparison enabled.

With a single-qubit synthesis basis, native synthesis replaces `rxx`, `ryy`,
`rzx` and `rzz` at integer multiples of π by local gates and a global phase. For
example, `rzz(π)` applies Z to both qubits with phase −π/2. At 2π only the phase
π remains. A controlled `rz(2π)` applies Z to its control.

At a known placement, the compiler can use a native two-qubit gate directly or
synthesize it with an entangler available on that pair of sites. Before
placement, the compiler needs a common entangler for decomposition. On a sparse
device, that gate must support the required angles in at least one direction on
every routing edge. For example, CZ on every neighboring pair of a ring can
serve as the common entangler. A controlled phase gate can implement CZ when it
supports π radians. Synthesis uses `CP(π)` for CZ and preserves native
controlled phase gates at other supported angles. Native calls respect the
operand order advertised for each pair. On a pair that supports CX in both
directions, native synthesis can lower a SWAP to three alternating CX gates.

On an explicit coupling graph, fusion can use CZ or RZZ before placement even
when each edge lists only one operand order. Exchanging the operands preserves
the gate, so synthesis can choose the supported order after placement. For
directional gates such as CX and RZX, fusion still requires both orders before
placement.

After routing, fixed gates can turn a two-qubit Pauli rotation into a
single-qubit rotation even when the angle is unknown. For example, an RZZ
followed by a CX on the same pair is equivalent to that CX followed by an RZ on
the target. The compiler checks the Pauli product through the whole run of fixed
gates and reverses the angle if its sign changes.

During native synthesis, a pending Z half turn can pass through an RXX, RYY or
RZX gate when the target accepts unrestricted angles at every placement. Each
half turn on an X or Y operand reverses the angle. For example, two Z gates on
the same wire surrounding an RXX(θ) cancel, leaving just RXX(−θ). Any Z rotation
can pass through the Z operand of RZX without changing its angle.

When two decompositions use the same number of entanglers, final synthesis
prefers one without angle bounds. For example, choosing CZ over a bounded RZZ
can save the pulses needed to reverse the rotation's sign. An arbitrary ZZ
rotation still uses a single RZZ when it would take two CZ gates. Before
routing, fusion keeps the target's preferred basis on ties so that later passes
can still combine rotation gates.

On an explicit coupling graph, a SWAP can bring the next pair of qubits
together. For straight-line circuits without delays, the compiler can also try
tracking the SWAP in the layout. It compares both routes by native cost. This
requires uniform gate support on the routing graph. A CZ reported in only one
direction still works in both operand orders. Other site restrictions keep SWAPs
before later interactions or resets.

The compiler can absorb a final permutation into the output layout even when
single-qubit gates and barriers precede readout. Barriers stay on the
corresponding logical wires. On nonuniform targets, the compiler checks that it
can synthesize or directly apply the trailing gates at any site and that readout
can follow the permutation. Uniform all-to-all targets also elide nonterminal
permutations through supported tensor accesses and structured control flow.

The compiler recognizes three alternating CX gates as a SWAP, including a middle
CX reversed by Hadamards on both wires. Recovery requires a straight-line entry
without helper functions, delays or fixed qubits. On explicit graphs it skips
programs that mix scalar allocations with tensor accesses, since restoring
ownership can require physical SWAPs.

### Shared Pauli rotations

On targets with a common entangler, the compiler recognizes an RZ between a tree
of CNOTs and its inverse. The tree can be a chain, a star or a branching
computation. The compiler follows the qubit wires, so gates on other qubits can
appear between the CNOTs. The compiler recognizes SX or S† followed by H for a Y
factor, with the inverse gates after the tree. It also recognizes matching
inverse quarter turns about X or Y. For example, RX(π/2) before the tree and
RX(−π/2) after it give Y. The same angles about Y give −X.

Commuting rotations can share one change of basis and one parity computation.
MQT Core looks for RZ or P rotations on the same wires with the same Z factors.
The remaining factors must be X or Y, with the same parity of the number of Ys
in every product. For example, XYZ and YXZ commute because they differ on two
axes. MQT Core orders the products present in the circuit by Gray code and
counts the CNOTs needed to change and restore parity. For at least three
distinct products, the plan must save at least one full parity computation and
its inverse. Conjugating a phase gate with X preserves the global phase when a
sign changes. With four active qubits and one common Z factor, the eight
rotations need 16 CNOTs instead of 64.

Other rotations can share part of this computation even when their axes change.
For example, the same CNOT reduces both ZZ and ZY to rotations on its target.
The compiler also absorbs matching Pauli gates around a rotation. For example, X
changes a Z factor to −Z, so the compiler negates the angle even when it is a
runtime parameter. Matching rotations with opposite constant angles cancel. The
remaining rotations stay in order. The compiler considers both directions along
the factors of each parity tree and emits the plan that saves more CNOT pairs.

With a fixed Clifford entangler, MQT Core can choose which qubit carries the
local rotation. Successive Pauli products can share basis changes on their
common qubit. When the payload supports branching, MQT Core can skip the
entangling gates of a Pauli rotation if the runtime angle is zero. Small nonzero
angles retain their effect even when the average gate fidelity with the identity
rounds to one.

On all-to-all targets, the compiler shares parities before inlining so repeated
calls copy the smaller circuit. For an isolated group of commuting products, the
compiler can combine common Z factors in a balanced tree. Independent CNOTs then
run in parallel. It keeps the chain if a neighboring rotation uses the same
wires or an angle reduces to a named phase gate, so later passes can simplify
the sequence.

The ordered planner can share factors across consecutive groups of RZ rotations.
It excludes P gates because negating their angles changes the global phase. When
at least one rotation uses P, the compiler can share a tree between two distinct
commuting products if changing and restoring the parity takes two CNOTs and
sharing saves at least four. For example, XYZZ and YXZZ need eight CNOTs
together and twelve separately.

On an explicit coupling graph, the compiler inlines first so rotations in
separate calls can share a parity. New interactions can require extra SWAPs.
When the compiler can compare native circuits, it keeps the original circuit and
tries sharing on a second circuit. The same alternative can share rotations
within branches and loop bodies. In a nested block, the compiler only tries a
shared parity plan if it covers at least as many CNOT pairs as remain in the
individual rotations. This avoids routing another copy of the program for a
small overlap. It computes the remaining parity along a chain to limit the
number of partners per qubit. Both circuits use the same mapping settings and
the native cost comparison described below.

After routing, a SWAP and a runtime RZZ on the same pair can share three CZ
gates. Lowering them separately takes five. The compiler tracks which wire each
Pauli axis acts on across SWAPs. This also handles asymmetric rotations such as
RZX and controlled RY. The fixed quarter turns for the SWAP become part of the
local basis changes, so no extra arithmetic is needed at runtime.

### Diagonal rotations

The compiler groups commuting phases by qubit pair before simplification. RZZ
and a CNOT pair around a diagonal gate such as RZ or P on the target can share a
parity while retaining each gate's phase convention.

For each connected component, the compiler compares two CNOTs per distinct pair
with a sweep costing one per possible pair plus one per wire except the last.
For example, five pairs on four wires need ten CNOTs separately or nine in a
sweep. Sparse components can share controls over common targets. When the
interactions form a bipartite graph, the compiler also considers sweeping all
targets on the opposite side. Each missing edge costs a CNOT and adds no phase.
The compiler tries this wider sweep only if it costs fewer CNOTs than separate
rotations. It keeps the original plan for comparison after routing. If no
component benefits, reordering commuting pairs can shorten routing distances.

When no site can reach all other wires in one hop, the compiler tries a path
sweep. It reverses all but one wire and can reuse the path across local gates.
If two adjacent sites might cover the component, the compiler also tries the
shorter sweep. Each alternative gets up to three starting layouts alongside the
original circuit's full search.

On a line or ring with uniform CX or CZ support and no native RZZ, the compiler
can instead use one starting layout for complete layers on the same $n \geq 5$
wires. They must cover all interactions, with a basis change (H, SX or its
adjoint) on every wire between layers and a final reversal that can stay in the
layout. Each pair's combined angle must be constant and away from Clifford
angles. The compiler takes this shortcut only if the sweep's $n(n-1)$ gates in
$4n-6$ layers match or beat the estimated depth of separate pairs in each layer.
This estimate can miss cancellations during later optimization.

### Clifford resynthesis

Before gate fusion, the compiler looks for
[Clifford blocks](mqt_compiler_collection.md#clifford-resynthesis) on unplaced
qubits. With a common entangler or unrestricted gate support, it can shorten a
block before placement. This also works on all-to-all targets, calibrated
devices and targets with resonator MOVE operations. To run the pass separately
with the attached target environment, set `use-target=true`. By default, the
standalone pass preserves global phase and leaves placement to the mapper.

The compiler can also separate a wire permutation from the interactions in a
final Clifford block. For each output, it finds the inputs where the inverse
images of X and Z anticommute. If each output has exactly one such input, these
inputs define a permutation. The compiler records it in the layout and
synthesizes the remaining interactions within the existing gate and depth
budgets. The restrictions for decomposed SWAP recovery also apply here.
Non-Clifford rotations may follow the final interaction.

For example, exchanging every pair of fermionic modes leaves a CZ on each pair
after the compiler removes the wire reversal. On all-to-all targets, the
compiler can replace a dense layer of these phases with single-qubit phases and
a phase on the parity of all the qubits. A balanced tree computes and uncomputes
that parity in logarithmic depth.

On an explicit graph with CX or CZ as the sole synthesis entangler, the compiler
can also synthesize a dense block directly on connected sites. The block must
cover all two-qubit interactions in a straight-line program. Terminal
measurements keep their wire assignments. When the device specifies coherence
times, site-dependent fidelities or MOVE operations, the mapper chooses the
sites after logical synthesis. The low-level pipeline skips resynthesis if the
caller supplies a device with sites unavailable for placement. The default
compiler first narrows the target to placeable sites.

Even when direct placement is unavailable, the compiler can use the coupling
graph to synthesize dense Clifford blocks on program wires. This applies to
graphs with calibration data and to circuits with several blocks separated by
barriers. The same limits on constant rotations apply. The compiler builds at
most one such alternative for the entire circuit and lets the mapper assign
sites. The comparison uses native gate counts and depths. It does not estimate
fidelity from calibration data.

Direct synthesis estimates routing cost from the number of distinct interacting
pairs and available edges. It limits two-qubit depth to twice the input depth
and stops when the estimated gate budget runs out. This avoids compiling a
second route. The estimate cannot guarantee fewer native gates than ordinary
routing.

When the mapper still has to choose sites, a shorter logical circuit can require
more SWAPs. On an explicit graph, the default compiler can route both the
original straight-line circuit and the logical Clifford rewrite. For example, a
sequence of CNOTs with a common control or target may need more neighbors than
any site has. In a sparse block the compiler can try computing the parity along
two paths and then undoing the intermediate steps.

A rewrite can introduce as many new interacting pairs as it saves gates. If
other blocks improve without this tradeoff, the compiler also compares a circuit
with just those improvements. It keeps at most one intermediate circuit,
regardless of the number of blocks.

### CNOT-phase resynthesis

After early decomposition, GraySynth
{cite:p}`amyControlledNOTComplexityControlledNOTPhase2019` looks for shared
parities that save CNOTs. When it finds a shorter network, the compiler compares
that network with the original. The compiler also tries canceling commuting
controlled gates before routing. This can save SWAPs for interactions that would
disappear after native synthesis. Logical Clifford rewrites can expose or hide
shared parities, so each logical network gets this opportunity. The connected
candidate goes directly to mapping. If a separate Clifford rewrite exists and
the source exceeds the 64-qubit parity window, only the fully rewritten circuit
undergoes phase synthesis and the separate cancellation trial is skipped.

On an explicit coupling graph, the compiler can focus the search on a single
Clifford rewrite. It must save more than one two-qubit gate per program qubit
and reduce two-qubit depth compared with the original and each of its phase and
cancellation alternatives. If any comparison is unavailable or too close, each
network keeps the requested mapping budget.

In the shorter search, the compiler routes the original from up to two starting
layouts without refinement. Only the rewritten network and its alternatives get
the full budget. This requires uniform operation support, at least two requested
starts and at least one refinement round. It does not apply when a Pauli
rotation or directly connected candidate also competes.

Before native synthesis, the compiler can discard a route if another route saves
more than the estimated cost of two SWAPs and has lower two-qubit depth. The
original route stays in the search unless the prioritized Clifford rewrite beats
it by the same rule. Routes without estimates also stay in the search. The
margin allows one SWAP to fuse differently in each circuit. Later cleanup can
still change the ranking.

After native synthesis and cleanup, the compiler compares all surviving circuits
by two-qubit count, then two-qubit depth, total wire depth and total gate count.
It keeps the earlier circuit on an exact tie. The winning circuit keeps its
layout. Saving two-qubit gates can increase either depth, including when a
diagonal rotation, connected Clifford circuit, compact placement or different
grouping of controls wins.

Exploring a rewrite requires mapping the entire circuit. The compiler tries a
separate diagonal or connected Clifford route only when the eligible blocks
together cover at least half the two-qubit interactions. It counts all eligible
Clifford blocks before planning, since synthesis may find a saving in just one.

Depth counts layers along qubit wires. Each gate adds one layer after the latest
layer on its inputs. For two-qubit depth only two-qubit gates add a layer.
Barriers synchronize wires without adding a layer. Global phases use no wires
and contribute to neither count nor depth. The comparison visits each branch and
loop region once in program order. These static counts and depths do not predict
how often a branch or loop executes.

Alternative circuits can run concurrently in the MLIR thread pool. This costs
extra work and peak memory. Comparing circuits requires a synthesis basis with
an entangler. The compiler can compare control groupings inside structured
programs. Individual rewrites such as diagonal sweeps require straight-line
code. Site-dependent multi-qubit decomposition and targets with MOVE operations
keep the ordinary path.

### Cancellation of controlled gates

During native synthesis, MQT Core cancels pairs of CX, CY and CZ gates when the
intervening operations commute with them on both wires. For example, two CX
gates can cancel across an RZ on their control and an RX on their target. Only
CZ allows the two gates to use their operands in opposite order.

The compiler tracks the sign of each axis through numeric single-qubit
rotations. Reversing an axis on either wire still lets the pair cancel, with a
local phase correction on the opposite wire. For example, two CZ gates with an X
between them on the first wire reduce to that X and a Z on the second wire.

If a rotation next to either gate maps the Pauli axis to a perpendicular axis,
the pair can reduce to one controlled gate. This works even if the other wire
interacts with a third qubit through a commuting gate. Each reduction can expose
another pair.

The compiler combines the local corrections with neighboring gates and preserves
the global phase. It compares the resulting native circuits after this cleanup.
A reduction in two-qubit gates can increase the total gate count.

This cleanup preserves the selected layout and stays within each block.
Barriers, measurements and resets stop the search on the affected wires. MQT
Core skips this step when routing on a subset of a target with MOVE operations.
Removing a virtual CZ can force the resonator scheduler to insert extra MOVEs.

### Routing trials

On an explicit coupling graph, the mapper looks for a placement that puts
interacting qubits on adjacent sites. One placement can cover all branches and
loop bodies, even when the number of iterations is unknown. For example, if one
branch uses qubits 0 and 2 and the other uses 1 and 2, placing them in the order
0, 2, 1 on a line makes both interactions adjacent.

A physical link may lack a two-qubit operation. The placement search uses the
pairs reported for two-qubit operations when the target provides them. Each
assignment narrows the possible sites for neighboring qubits. The mapper tries
forced assignments first. A complete placement can avoid routing trials.

Some circuits collect a parity with CNOTs, use it and undo the CNOTs in reverse
order. When no site has enough neighbors, target compilation can collect the
same parity along a tree. The other wires must pass directly from each CNOT to
its inverse, with no other two-qubit interactions. The mapper places the rest of
the circuit first and uses the tree only if every interaction fits on an
adjacent pair. The same rule works with all CNOTs reversed.

On a bipartite device, three program qubits cannot all be neighbors. For a
straight-line circuit, the mapper can try to fit the interactions in sequence.
On a line $a$–$b$–$c$, the first two pairs $ab$ and $bc$ can interact directly.
Exchanging the occupants of $a$ and $b$ lets the third pair $ac$ use the second
edge. This gives the mapper a starting layout. The router chooses the SWAPs.

A few conflicting pairs can prevent placement of an entire circuit. For example,
adding a diagonal to a square creates triangles that cannot fit a square grid.
The mapper can leave conflicting pairs to the router and place the rest. It can
also place just the most frequent pairs. Either placement must cover at least
80% of the interaction weight.

A positive static loop count weights each interaction by that count. Each branch
and each other loop body contributes once. These weights guide placement without
predicting execution frequencies. If the search runs out of budget, the mapper
can complete a partial placement greedily.

For each program qubit, greedy placement minimizes the weighted distance to its
partners that already have a site. To break ties, it sums distances from each
candidate site to the other sites. It caps these distances one hop beyond the
smallest radius that fits the program. This reduces the influence of distant
links on short circuits. For a program with $n$ qubits and total interaction
weight $W$ on $H$ sites, the cap grows by $\lfloor W / \max(H, n^2) \rfloor$
hops. Longer routes can then make use of more of the device.

The mapper records the operations on each program wire once. Layout trials and
final SWAP insertion use the same records, including the gates before, inside
and after a branch or loop. Lookahead stops at each control-flow operation that
carries qubits. A barrier releases its wires together when the last one arrives.
After each search the mapper retries blocked interactions and keeps track of
wires waiting for their partners.

To bring two qubits together, the mapper compares every shortest path between
them and every edge on which they could meet. Each SWAP also moves a qubit in
the opposite direction. The mapper accounts for both movements when it scores
distances to future partners. It computes the cheapest approach from each end
once per site, even when many shortest paths pass through that site. With
uniform native SWAP costs it also considers fusion at either end of the path.
When two routes cost the same, the mapper favors a single SWAP. For longer
routes it compares how many SWAP layers the qubits need to meet, starting when
the first qubit becomes available. On a four-site line, for example, the two end
qubits can each move one step toward the middle in parallel. If one qubit still
has gates to finish, its partner can cover more of the distance.

The mapper prefers layouts for which it can estimate the native two-qubit gate
count. It ranks them by that count and then by estimated depth. It ranks the
remaining layouts by the number of inserted SWAPs. Routing and synthesis use the
same rules to choose a native gate or its decomposition. Routing counts
entanglers without emitting local gates. Later rewrites, including cancellation
across commuting gates, can change the final count.

Trials share numeric gate matrices and compute Weyl coordinates on demand. They
also share gate costs when these are independent of the routing edge. Each trial
evaluates fusion and refines its layout independently. A backward traversal can
find a cheaper route as well as a new layout. For straight-line circuits, the
mapper replays promising SWAP sequences in forward order before comparing them.
This accounts for gates that become executable earlier in that direction.

The first starting layout is the primary one. It can be an embedding, a greedy
placement or the identity. For a separate identity trial, the mapper uses
register order if it puts more two-qubit gates on adjacent sites than the order
of first use. Ties favor the primary trial. For other ties the mapper compares
the refined site assignments in program qubit order. Reordering the other starts
leaves the ranking unchanged.

The mapper saves the SWAP sequences found by each trial and replays the winner
without repeating the searches. The extra storage scales with the wire records
and saved SWAPs.

The two arms of an `if` must exit with the same layout. The mapper uses the
token swapping algorithm of {cite:t}`miltzowApproximationHardnessToken2016` to
find a SWAP sequence between their layouts and splits it at the midpoint. One
arm applies the first half and the other applies the remaining SWAPs in reverse.
The layouts determine the direction of the search, so exchanging the arms keeps
the same meeting point. A loop restores its entry layout for the next iteration.
When the entry block has no two-qubit gates and its only control flow is
`scf.for`, the mapper skips the backward traversal. It would leave the starting
layout unchanged.

If several layouts compete and the winner still needs SWAPs, the mapper can
refine it under the same round limit. It can choose which ready pair to bring
together first, considering SWAP count, distances to later partners and the
estimated depth at which the pair can meet. It applies the same strategy inside
branches and loops, counting each body once. This requires nonzero lookahead and
at least one refinement round.

The mapper considers the full ready layer from the winning placement and the
next best distinct placement. It compares routes for the first ready pair and up
to `lookahead` more pairs. All interactions in the preview contribute to the
score. The second placement gives more weight to earlier interactions.

Another refinement starts at the other end of the ready list. It gives later
interactions more weight and doubles the weight of fusion in the forward pass.
An extra SWAP can reduce the gate count if it fuses with a neighboring gate. For
straight-line circuits the compiler carries distinct routes within the same
two-SWAP margin through native synthesis, since cleanup can reverse their
estimated order.

For straight-line circuits the mapper also tries a forward route from a compact
placement. It orders active wires and hardware sites with Cuthill–McKee and maps
the wires to the first sites in that order. This can move a wire to a spare
site. The same native cost and depth estimates rank this route with the others.

On a line with uniform routing costs, the mapper can plan several layers of
disjoint pairs together, even with spare sites. It groups successive
interactions on the same pair. A straight-line circuit needs at least three
layers with at least half the program qubits paired on average. The mapper tries
up to four initial orders within the trial limit. It skips this search if the
estimated storage exceeds 32 MiB.

The mapper averages positions across neighboring layers for 32 sweeps, then
assigns adjacent sites to pairs. Four more sweeps update these discrete
positions. Five final sweeps exchange neighboring groups to reduce crossings.
Each crossing costs one SWAP. Alternating even and odd edges lets independent
SWAPs run in parallel. The mapper scores the plan with the ordinary routing
traversal, which enforces barriers and other dependencies. The plan must improve
the estimated two-qubit count or depth without increasing the other. Changing
the interaction order can change which gates fuse throughout the circuit. Target
compilation skips native synthesis of the previous routes only if the plan saves
more than two SWAPs and more than their estimated two-qubit cost compared with
the previous winner.

By default, the trial limit is the number of logical CPUs available to LLVM,
with a minimum of eight. Duplicate starting layouts are discarded. Set
`MappingOptions.trials` and `CompilationOptions.seed` to repeat the search on
the same build and machine. Floating-point rounding can change close scores
across builds.

### Custom pass sequences

Pass a `target_environment` to
{py:meth}`~mqt.core.mlir.QCOProgram.run_pass_pipeline` to use target-aware
passes in a custom sequence. The environment replaces any stored environment
after the pipeline parses successfully and remains available to later calls.
Omitting it, or passing `None`, keeps the stored environment.

`mqt-compile-for-target` runs the complete target compilation for the stored
environment as one pass, just as `compile_for_target` does. Its `trials`,
`iterations`, and `lookahead` options correspond to `MappingOptions`. Use
`mqt-compile-for-target{preserve-unitary=true}` to retain relative phases at
readout. The default compiler pipeline uses this pass, so a crash reproducer
saved during target compilation replays with
`mqt-core compile <reproducer> --run-reproducer`.

To compare pass orders, prepare the source once and compile independent copies.
`mqt-target-prepare` records the input qubits before inlining and cleanup, so
the [layout](#layout-metadata) can include idle inputs when the allocation shape
is supported. For a device target, it limits placement to usable sites and adds
connections available through resonators, just as `compile_for_target` does.
Gate-set targets retain the allocated program qubits and need no placement.

End each sequence with `mqt-target-finalize`. It cleans up the program,
synthesizes native gates, and checks the result. Prepared IR keeps the physical
target and payload specification together. Finalization clears any routing
target selected for placement. Supplying another environment replaces the
current one, so start again from the source when changing targets.

The following example compares two pass orders with the default compiler using a
fixed seed and routing trial count:

```{code-cell} ipython3
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from mqt.core.mlir import (
    CompilationOptions, CompilerTarget, MappingOptions, PayloadFormat,
    PayloadSpecification, QCOProgram, QCProgram, TargetEnvironment,
)

circuit = QuantumCircuit(4)  # Input qubit 0 stays idle.
circuit.h(1)
circuit.rx(0.3, 1)
circuit.cx(1, 3)
circuit.swap(1, 3)
search_target = CompilerTarget(
    4,
    connectivity=CompilerTarget.Connectivity([(0, 1), (1, 2), (2, 3)]),
    native_operations=CompilerTarget.NativeOperations([
        CompilerTarget.OperationCapability(name, arity, parameters)
        for name, arity, parameters in [
            ("u", 1, 3), ("cz", 2, 0), ("gphase", 0, 1), ("measure", 1, 0)
        ]
    ]),
)
search_environment = TargetEnvironment(
    search_target, PayloadSpecification(PayloadFormat("openqasm", "3.1"))
)
options = CompilationOptions(seed=7, mapping=MappingOptions(trials=1, iterations=1))
prepared = QCProgram.from_qiskit(circuit).to_qco()
baseline = prepared.copy()
baseline.compile_for_target(search_environment, options=options)
prepared.run_pass_pipeline("mqt-target-prepare", target_environment=search_environment)
checkpoint = prepared.ir
actions = (
    "combine-controlled-gates{use-target=true}",
    "decompose-multi-controlled{use-target=true}",
    "fuse-single-qubit-unitary-runs{use-target=true}",
    "fuse-two-qubit-gates{use-target=true}",
)
results = {"default": baseline}
for number, order in enumerate((actions, tuple(reversed(actions)))):
    candidate = QCOProgram.from_mlir_str(checkpoint)
    for action in (*order, "unroll-modifiers", "elide-permutations{terminal-only=true}",
                   "place-and-route{ntrials=1 niterations=1}", "mqt-target-finalize"):
        candidate.run_pass_pipeline(action, options=options, preserve_layout=True)
    results[f"order {number}"] = candidate

for name, result in results.items():
    exported = result.to_qiskit(target=search_target, copy=True)
    assert exported.layout is not None
    assert np.allclose(Operator.from_circuit(exported).data, Operator(circuit).data)
    count = result.inspect().num_two_qubit_gates
    depth = exported.depth(filter_function=lambda instruction: len(instruction.qubits) == 2)
    print(f"{name}: {count} two-qubit gates, two-qubit depth {depth}")
```

The `use-target=true` option selects the target-aware form of each optimization;
omitting it keeps the target-independent behavior. For all-to-all device
targets, use plain `elide-permutations` and `place-qubits` instead of
`elide-permutations{terminal-only=true}` and `place-and-route`. For gate-set
targets, omit placement and terminal-SWAP elision to retain program wire order.
Set custom routing controls in the textual pass options;
`CompilationOptions.mapping` configures the default target compiler.
`unroll-modifiers` distributes composite gates before placement and native
synthesis. The runner executes only the requested passes, so each sequence must
meet its passes' input requirements.

The default `preserve_layout=False` clears existing layout metadata. Set
`preserve_layout=True` throughout the sequence above: terminal-SWAP elision and
mapping maintain the layout, while synthesis and verification preserve it. Use
this flag only when passes keep wire and site identities or update the layout
themselves. The flag does not create or validate a mapping; qubit reuse, wire
reordering, or retargeting must not leave stale metadata.

Use `copy()` or an IR checkpoint before trying another sequence: a failed pass
can leave the supplied environment and partial changes on the program. A
pipeline parsing error leaves the program unchanged. Native inspection counts
are static; Qiskit depth and the unitary check above apply to flat circuits.

### Indexed gates on a coupling graph

For direct Adaptive QIR export, MQT Core can retain long counted loops over a
qubit register. It first assigns sites in target order and checks both operands
of each native two-qubit gate together for every iteration. A symmetric gate
such as CZ can exchange its operands if the target lists every pair in the other
order. Directional gates such as CX must fit as emitted.

This requires support for QIR 2.1 arrays, integer arithmetic, counted loops and
branches. The compiler uses ordinary routing for short loops, verified
compilation, or when it cannot prove that the assigned sites support every call.
Keeping the loop can reduce the payload size at the cost of runtime indexing.

### Gate-set synthesis

Create a target with {py:meth}`~mqt.core.mlir.CompilerTarget.for_gate_set` to
synthesize a program into native gates without device placement:

```python
gates = CompilerTarget.NativeOperations.from_qiskit(qiskit_target)
target = CompilerTarget.for_gate_set(gates)
native = compile_program(circuit, target=target)
```

The result preserves program-qubit order, terminal permutations, and idle
qubits. Qiskit output has no layout metadata; OpenQASM output declares program
qubits. The default output follows the input format family; an environment with
the Qiskit format selects Qiskit output. Each circuit in a sequence retains its
own width. Inputs must use fixed-width qubit allocations in the entry block,
without static device-site references or existing layout metadata. Manually
constructed capabilities with site-specific placements are rejected.

### Synthesis without routing

{py:meth}`~mqt.core.mlir.QCOProgram.synthesize_for_target` translates to native
gates. Gate-set targets preserve the program qubit interface as described above.
For device targets, allocated program qubits require all-to-all connectivity and
are assigned target sites. Qubits referenced by static site IDs retain those
IDs. This method does not require measurement support. It checks target support
and topology; it mutates the program, including on failure, so copy first when
needed.

### Control flow supported by the output format

Target compilation accepts structured QCO/SCF input. It folds constants, expands
finite loops when placement or the selected execution format requires it, and
checks remaining branches and loops against the selected execution capabilities.
On targets limited to register equality, a switch that carries only qubits can
become a sequence of mutually exclusive conditions at one nesting level. A
nonempty default arm needs at most one remaining selector value. Shared labels
can duplicate a case body up to the pass's operation limit.

Unsupported runtime-dependent behavior fails compilation. See
`legalize-control-flow` and `unroll-loops-for-payload` in {doc}`QCO`, and
{py:class}`~mqt.core.mlir.ProgramCapability` /
{py:class}`~mqt.core.mlir.ProgramConstraint` for explicit restrictions.

## Resonator-mediated compilation

A {term}`computational resonator` can store a device qubit's state temporarily
and mediate gates between device qubits. Supported IQM devices expose an ordered
`move(qubit, resonator)` operation to transfer the state into the resonator and
back. The resonator is a target site, but it is excluded from program-qubit
placement because it lacks the required single-qubit gates and readout.

Target preparation combines native MOVE and CZ placements to expose virtual CZ
connections between placeable sites. For example, `move(a, r)` and `cz(r, b)`
permit a virtual `cz(a, b)` through an idle resonator `r`. The native circuit
contains the following sequence, which returns the state to the original qubit:

```text
move(a, r); cz(r, b); move(a, r)
```

Placement considers sites with both MOVE and CZ first. Sites that support only
one of the two operations remain available for wider circuits and fixed inputs.

On a single resonator, MQT Core can keep a state there for several CZs when each
virtual CZ supports moving either endpoint. For example, `cz(a, b)` and
`cz(a, c)` then need only two MOVEs, one to load `a` and one to return it. MQT
Core uses the two-pass heuristic of Hopf, Burgholzer, and Wille
{cite:p}`hopfQuantumCircuitCompilation2026`. The first pass groups commuting CZs
while preserving their order relative to R rotations on either endpoint. Within
each group, the second pass favors qubits that participate in many CZs. A qubit
can stay in the resonator across a rotation on another site if the next group
uses it. MQT Core returns the state before measurements, barriers, direct CZs,
or other instructions outside the schedule.

The default pipeline schedules within function body blocks after
[control-flow legalization](#control-flow-supported-by-the-output-format).
Virtual CZs in retained loops or branches use a closed MOVE/CZ/MOVE sequence.
The same lowering applies to asymmetric CZ routes and targets with multiple
routing resonators. Every native CZ follows the target's advertised operand
order.

MQT Core inserts MOVEs automatically when producing a native circuit, including
after custom target stages. QCO and `jeff` compiler checkpoints retain virtual
CZs. Terminal readout uses the original device qubits.

Use `compile_program(circuit, target=device)` with `submit_program`,
`backend.run(backend.compile(qc))` through Qiskit, or the PennyLane device.
Qiskit `transpile` does not support these targets. Native circuits that already
contain MOVE use `serialize_program`; native serialization does not route. See
[IQM JSON circuits](#iqm-json-circuits) for the serialization requirements. IQM
execution requires its default
[full MOVE frame tracking](https://docs.iqm.tech/iqm-client/api/iqm.iqm_client.models.CircuitCompilationOptions.html)
to correct MOVE frames.

## IQM JSON circuits

Select `OutputFormat.IQM_JSON` for an inspectable circuit or
`ProgramFormat.IQM_JSON` for a compiled submission. The target supplies physical
site names. MQT Core emits IQM JSON from placed QC. It supports constant PRX,
CZ, MOVE and barriers on their physical sites. It discards the global phase and
barrier labels. MOVE operands keep the advertised qubit and resonator order. The
IQM server checks MOVE pairing.

For a circuit already placed on physical sites, `serialize_program` also accepts
measurements before later operations, reset and delays in SI units. A delay of
40 ns requests a minimum duration of 0.00000004 seconds. Use `delay[40ns]` in
OpenQASM or `circuit.delay(40, 0, unit="ns")` in Qiskit. IQM requires seconds.
For delays in device ticks, MQT Core converts ticks to seconds using the
target's `dt`. It reads this value from Qiskit's `Target.dt` or the QDMI
device's optional `dt` field. If neither supplies a sample period, use SI units.
Calibration durations have a separate unit. Reset and delay must be available on
the selected sites, including in preplaced circuits.

For real-time feedback, a single measurement can control several PRX rotations.
Each rotation runs when the measured bit is one. The exporter uses the
measurement key and source qubit to identify the feedback signal. An else
branch, a condition on zero or a combination of bits fails export. The IQM
compiler checks feedback routes, timing and reset availability. Automatic
placement requires target support for these operations. A CZ coupling does not
establish a feedback route.

QDMI-on-IQM returns one bit per measurement in circuit order. For example, if a
circuit measures twice into the same bit, only the second result belongs in the
output. Use `serialize_program` to keep the
[result layout](#terminal-readout-and-results) that tells MQT Core which
measurements to return and where to insert zeros. The JSON circuit alone can
represent the output only when there is one measurement per output bit in the
requested order. MQT Core can reorder independent final measurements to achieve
this.

## Command line from a source build

```console
mqt-core compile --qdmi-list-devices
mqt-core compile --qdmi-device=mqt.sc.iqm.garnet \
  --payload-spec='#mqt.payload_spec<format = <id = "iqm-json", version = "", profile = "", encoding = text>, capabilities = [], optional_capabilities_known = false>' \
  -o circuit.json input.qasm
```

Both `compile` and `run` accept `--qdmi-config=registry.json` to select a
registry file. The format specification selects format, encoding, and execution
capabilities; its encoding takes precedence over the filename extension. Target
compilation owns the pass ordering and rejects custom `--pass-pipeline`
pipelines.

## C++ source-tree API

Program factories and the default compiler pipeline return `llvm::Expected<T>`;
text-program writes return `llvm::Error`. These results own their error details.
MLIR transformations on an existing program retain `mlir::FailureOr<T>` or
`mlir::LogicalResult` and report diagnostics through that program's context.

Compile a file and submit it to DDSIM:

```cpp
#include "mqt/Compiler/Programs.h"
#include "mqt/Compiler/QDMIAdapter.h"
#include "qdmi/QDMI.hpp"

#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <utility>

int main() {
  auto device = qdmi::builtin_driver::openDevice("mqt.ddsim.default");
  if (!device) {
    llvm::errs() << llvm::toString(device.takeError()) << '\n';
    return 1;
  }
  auto input = mlir::QCProgram::fromOpenQASMFile("input.qasm");
  if (!input) {
    llvm::errs() << llvm::toString(input.takeError()) << '\n';
    return 1;
  }
  auto compiled = mlir::compileProgram(std::move(*input), *device);
  if (!compiled) {
    llvm::errs() << llvm::toString(compiled.takeError()) << '\n';
    return 1;
  }
  auto job = mlir::submitProgram(*device, *compiled);
  if (!job) {
    llvm::errs() << llvm::toString(job.takeError()) << '\n';
    return 1;
  }
  auto completed = job->wait();
  if (!completed) {
    llvm::errs() << llvm::toString(completed.takeError()) << '\n';
    return 1;
  }
  return *completed ? 0 : 1;
}
```

Use `qdmi::Session::getDeviceIds()` to list the devices in a session. For staged
compilation, pass an open device to `mlir::compilerTargetFromDevice` to snapshot
its hardware capabilities for a `TargetEnvironment`.

## Qiskit export

Qiskit output for a device uses physical qubit indices. By default, MQT Core
attaches available placement and routing information, including unused sites, as
a `TranspileLayout`. Apply the layout when remapping observables. See
[transpiler layouts](qiskit.md#transpiler-layouts) for layout options.

For lower-level export, `to_qiskit()` uses the device target attached to the
program to reconstruct the recorded physical layout. Each static site ID is a
wire index. For example, sites 1 and 3 use wires 1 and 3 of a four-qubit
circuit. Pass `target=compiler_target` to select the mapping explicitly. QPY
serialization for a device requires qubits to be placed on its sites. Use
`compile_program()` to place program qubits before serialization.

## Layout metadata

When compiling allocated program qubits for a device, MQT Core attaches
placement and routing metadata if the input has fixed-size entry-block
allocations. Scratch slots from calls, loops and branches follow the program
inputs in the layout and do not increase its input count. Programs with static
device-site references already name physical sites. Compilation preserves those
IDs and does not attach a layout. Static device-site references and allocated
program qubits cannot be mixed. Native target compilation composes an attached
layout without sites, such as an imported Qiskit layout, with its own placement
and routing. The program keeps its program qubits and output permutation,
including SWAPs that Qiskit elided. This requires every qubit to be allocated in
the entry block; other attached layouts are rejected. See
[custom pass sequences](#custom-pass-sequences) for layout preservation between
passes and [transpiler layouts](qiskit.md#transpiler-layouts) for the import and
export requirements.

## Metadata for device implementers

### Operation parameter domains

MQT Core reads `QDMI_OPERATION_PROPERTY_PARAMETERDOMAIN` to determine which
parameter values a device supports for each operation in the native compiler and
Qiskit targets. The domain applies to every valid placement. For each parameter,
the device reports an inclusive range in the operation's units. It can report
several groups of ranges. A combination of values is supported if all its
parameters fall within the corresponding ranges of a single group.

For example, an RZZ gate that supports angles from 0 to π/2 radians, inclusive,
reports `[0, π/2]`. An RX gate that supports only −π/2 and π/2 radians reports
`[−π/2, −π/2, π/2, π/2]`, with one pair of equal bounds for each angle.

For uncontrolled rotations the compiler wraps constant and runtime angles after
synthesis and tracks the global phase. A full turn ($2\pi$) suffices if rounding
within that turn costs at most $10^{-12}$ radians. The first angle of R and U
only needs $[0, \pi]$ or $[-\pi, 0]$ if the other angles cover a full turn. For
example, $R(-\theta, \phi) = R(\theta, \phi + \pi)$.

An unbound angle can use a native operation when its entire known range fits the
reported domain. For a two-qubit Pauli rotation with a native angle range of
$[0, \pi/2]$, the compiler reduces the runtime angle modulo $\pi$ and uses the
absolute value of the remainder. Single-qubit rotations restore the sign and the
removed half turns. This takes one entangling gate and needs no runtime branch.

If a device does not report a parameter domain, MQT Core treats the operation's
numeric parameters as unrestricted.

### Temporary QDMI execution capabilities

`QDMI_DEVICE_PROPERTY_CUSTOM3` can supply NUL-terminated UTF-8 JSON with schema
`mqt.payload-capabilities.v1` and a `capabilities` array. Each entry contains an
`id`, optional unsigned `value` (default zero), and an optional `constraints`
object mapping constraint IDs to unsigned limits. This temporary metadata format
is not part of the QDMI standard. The reported list restricts the selected
format's capabilities; absent capabilities are unavailable. Without recognized
metadata, control flow and classical assignment are disabled. Unknown schemas
are ignored, and malformed recognized metadata is rejected. See the
[temporary property slots](../qdmi/driver.md#temporary-compiler-metadata).

For example, a device supporting only unnested register comparisons can report:

```json
{
  "schema": "mqt.payload-capabilities.v1",
  "capabilities": [{
    "id": "forward-branching",
    "constraints": {
      "max-control-flow-nesting-depth": 1,
      "max-condition-width": 32,
      "requires-register-equality": 1,
      "unitary-only-branches": 1
    }
  }]
}
```

`max-condition-width` bounds integer widths used by the condition.
`requires-register-equality` and `unitary-only-branches` accept the value `1`;
they require comparisons of a classical register or bit with a constant and
exclude measurements, resets, and classical writes inside branches. These
constraints apply to compilation and native serialization, including QPY.

For targets requiring register equality, the compiler simplifies a comparison of
one bit with a constant to a direct test of the bit, swapping the two branches
when needed.
