# Upgrade Guide

Choose your version to find new features and migration steps. See the
[changelog](CHANGELOG.md) for the full list of changes and the
[migration from MQT Core 3](#migrating-from-mqt-core-3-to-4) if you still use
the circuit APIs from version 3.

## [4.3.0]

**Check a circuit before you bind its parameters.** With MQT Core 4.3, you can
prove that two circuits agree for every angle, check a compilation as it runs
and read device results in the order your program requested.

| Try it in Python                                                                                                                                             | What to look for                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------- |
| [Verify a rewrite](#check-a-rewrite-for-every-angle) · [Preserve phase](#keep-a-circuit-for-coherent-reuse)                                                  | Prove a rotation identity and see when a CZ can disappear.                   |
| [Sample on a device](#compile-once-and-sample-in-program-order) · [Recover counts](#recover-logical-results-after-a-restart)                                 | Decode the same bits at submission time or after a restart.                  |
| [OpenQASM 3](#round-trip-an-openqasm-3-subroutine) · [QIR](#recompile-qir-with-measurement-feedback) · [`jeff`](#keep-the-physical-qubit-assignment-in-jeff) | Follow a loop exit, a feedback bit or a physical qubit through a round trip. |
| [Qiskit](#read-overlapping-registers-in-qiskit) · [PennyLane 2](#run-pennylane-2-qnodes-on-ddsim) · [CUDA-Q](#exchange-a-cuda-q-kernel-through-quake)        | See how each SDK orders two measured bits.                                   |
| [Adder](#score-a-ripple-carry-adder) · [Amplitude estimation](#estimate-an-amplitude-from-counts) · [Routing](#benchmark-a-route-with-a-known-optimum)       | Compare a result with an exact sum or a route with a known SWAP count.       |
| [Decision diagrams](#build-a-controlled-gate-from-its-matrix) · [Parameter binding](#bind-boolean-and-integer-inputs)                                        | Construct a Bell state or bind classical inputs by position.                 |

**Upgrading from 4.2?** Start with [Python calls](#update-python-program-calls),
[device sessions](#open-a-device-and-reuse-the-session),
[compiler pipelines](#update-compiler-targets-and-custom-pipelines),
[decision diagrams](#migrate-decision-diagrams) or
[native builds](#rebuild-native-clients).
If you saved decision diagrams as text, convert them to binary in 4.2
**before upgrading**.

Each example stands on its own. Run the two CUDA-Q steps in separate Python
processes. The device examples use the local DDSIM simulator. Install the
matching extra for each optional SDK.

### Check a rewrite for every angle

Does surrounding a Z rotation with Hadamards turn it into an X rotation? Leave
the angle unbound to prove the identity for every real value in one call.

```python
from mqt.core.mlir import VerificationVerdict, verify

header = 'OPENQASM 3; include "stdgates.inc"; input float[64] theta; qubit q;'
before = header + "h q; rz(theta) q; h q;"
after = header + "rx(theta) q;"
result = verify(before, after)
assert result.verdict == VerificationVerdict.EQUIVALENT
```

With matching unbound parameters, `verify` selects the exact ZX checker. For
concrete circuits it uses numerical decision diagrams by default. Require
`EQUIVALENT` if you intend to control the circuit later. A global phase can
become observable under control. Inspect `result.diagnostic` when the verdict is
`UNSUPPORTED` or `INCONCLUSIVE`.

To check an optimization as part of compilation, pass
`CompilationOptions(verify=True)` or use `mqt-core compile --verify`.
Compilation fails if the check fails or cannot reach a conclusion. For terminal
measurements the compiler compares joint output probabilities. For coherent
programs it allows a global phase. Resets and measurement-dependent control flow
are unsupported. Choose an output after QCO optimization, such as
`OutputFormat.QC`. The
[compilation guide](https://mqt.readthedocs.io/projects/core/latest/mlir/mqt_compiler_collection.html#verify-compilation)
identifies the verification point for each output format.

### Keep a circuit for coherent reuse

A CZ immediately before measuring both qubits can disappear without changing a
single outcome probability. If you reuse the circuit before measurement, that
same phase can change the result of the next computation.

```python
from mqt.core.mlir import CompilationOptions, CompilerTarget, OutputFormat, compile_program

gate = CompilerTarget.OperationCapability
target = CompilerTarget(
    sites=2,
    name="pair",
    connectivity=CompilerTarget.Connectivity([(0, 1)]),
    native_operations=CompilerTarget.NativeOperations([gate("r", 1, 2), gate("cz", 2, 0), gate("measure", 1, 0)]),
)
source = """OPENQASM 3;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0]; h q[1]; cz q[0], q[1];
c = measure q;
"""
for keep_phase in (False, True):
    result = compile_program(
        source,
        target=target,
        output=OutputFormat.QC,
        options=CompilationOptions(preserve_unitary=keep_phase, verify=True),
    )
    print(keep_phase, result.inspect().num_two_qubit_gates)
```

The two runs print `False 0` and `True 1`. Both pass the joint readout check.
Full target compilation optimizes for readout by default. Choose
`preserve_unitary=True` or `--preserve-unitary` to retain relative phases before
measurement and reset. Standalone `synthesize_for_target` now always preserves
them. The target's global phase policy still applies.

### Compile once and sample in program order

Flip the first qubit and write it into the second bit. The count string should
be `10`, even when the device returns measurements in physical site order.
`sample` now handles that conversion for you.

```python
from mqt.core import ddsim
from mqt.core.mlir import compile_program, sample

device = ddsim.open_device(num_qubits=2)
source = """OPENQASM 3;
qubit[2] q;
bit[2] c;
x q[0];
c[1] = measure q[0];
c[0] = measure q[1];
"""
compiled = compile_program(source, target=device)
assert sample(compiled, target=device, shots=32, seed=0) == {"10": 32}
```

For one run, use `sample(source, target=device, shots=32)`. To run on a
configured provider, pass its device ID as `target`. To submit asynchronously,
keep the compiled program and use `submit_program`. Its raw job results still
need the compiled result layout. See the
[execution tutorial](https://mqt.readthedocs.io/projects/core/latest/tutorials/qdmi_execution.html).

### Recover logical results after a restart

A device can return one bit for a program that writes to the third bit of a
three-bit register. Save `compiled.result_width` and, when present,
`compiled.result_layout.raw_width` and `compiled.result_layout.bits` alongside
the job ID and program index. The job ID alone cannot reconstruct the mapping.

```python
from mqt.core.mlir import ResultLayout, decode_counts

# Saved metadata for a program that measures into bit 2.
layout = ResultLayout(raw_width=1, bits=[None, None, 0])
counts = decode_counts({"0": 3, "1": 5}, width=3, shots=8, layout=layout)
assert counts == {"000": 3, "100": 5}
```

Indices start at the least significant bit. Each `None` supplies a zero. Use
`decode_shots` with the same layout for individual shots. If the compiled
program has no layout, save and pass `None`.

### Round-trip an OpenQASM 3 subroutine

The loop skips qubit 1 and stops before qubit 3. Exporting and reading the
program back preserves both decisions, so only qubits 0 and 2 flip.

```python
from mqt.core.mlir import QCProgram, sample

source = """OPENQASM 3;
include "stdgates.inc";
def mark(qubit[4] wires) {
  for int i in [0:3] {
    if (i == 1) { continue; }
    if (i == 3) { break; }
    x wires[i];
  }
}
qubit[4] q;
mark(q);
bit[4] result = measure q;
"""
exported = QCProgram.from_openqasm_str(source).to_openqasm3()
assert sample(exported, shots=8) == {"0101": 8}
```

Use a `let` alias to choose the order of the wires. For example,
`let ends = q[2] ++ q[0];` puts qubit 2 first. Quantum subroutines take
individual qubits or fixed-size registers. Classical subroutines can return a
scalar and borrow `readonly` or `mutable` array slices. Define each subroutine
before calling it and keep quantum and classical parameters in separate
definitions. The
[OpenQASM guide](https://mqt.readthedocs.io/projects/core/latest/mlir/OpenQASM.html)
also covers named delays and ordered slices.

### Recompile QIR with measurement feedback

A QIR file can now be the starting point for another compilation. Here the first
measurement decides whether to flip the second qubit. Both bits should agree
after a round trip through LLVM bitcode.

```python
from mqt.core.mlir import OutputFormat, QIRProfile, compile_program, sample

source = """OPENQASM 3;
include "stdgates.inc";
qubit[2] q;
h q[0];
bit first = measure q[0];
if (first) { x q[1]; }
bit second = measure q[1];
"""
bitcode = compile_program(source, output=OutputFormat.QIR_ADAPTIVE).to_bitcode()
program = compile_program(bitcode)
assert program.profile is QIRProfile.ADAPTIVE
counts = sample(program, shots=100, seed=7)
assert sum(counts.values()) == 100
assert set(counts) == {"00", "11"}
```

Only execute trusted QIR. Pass LLVM assembly, bitcode, a `.ll` or `.bc` path, or
a `QIRProgram` to `compile_program`. Use `QCProgram.from_qir` with text or bytes
to inspect the program before optimization. MQT Core reads QIR 1.0, 2.0, and
2.1, including Adaptive programs with static qubit and result references. See
the
[QIR input requirements](https://mqt.readthedocs.io/projects/core/latest/mlir/mqt_compiler_collection.html#compile-a-qir-program)
for supported calls and control flow.

### Keep the physical qubit assignment in `jeff`

A program placed on hardware qubit 5 still uses that site after you save and
restore it. MQT Core stores the site identifier and any placement and routing
layouts in
[`jeff` metadata](https://mqt.readthedocs.io/projects/core/latest/jeff.html).

```python
from mqt.core.mlir import JeffProgram, QCProgram

program = QCProgram.from_openqasm_str('OPENQASM 3; include "stdgates.inc"; x $5;')
data = program.to_qco().to_jeff().to_bytes()
restored = JeffProgram.from_bytes(data).to_qco()
assert "qco.static 5" in restored.ir
```

The `jeff` importer also understands register splits and joins at runtime,
qubits transferred between slots, and helpers that return new qubits or register
views. To pipe a binary program into another tool, omit `-o` or use `-o -` with
`mqt-core compile --emit=jeff`. To write a file named `-`, pass `-o ./-`
explicitly.

### Read overlapping registers in Qiskit

With `mqt-core[qiskit]`, you can read the same classical bit in two registers.
Here the measured bit is the high bit of `left` and the low bit of `right`.

```python
from qiskit import QuantumCircuit
from qiskit.circuit import ClassicalRegister, Clbit

from mqt.core import ddsim
from mqt.core.plugins.qiskit import DDSIMBackend

backend = DDSIMBackend(device=ddsim.open_device(2))
circuit = QuantumCircuit(1)
circuit.add_bits([Clbit() for _ in range(3)])
circuit.add_register(ClassicalRegister(bits=circuit.clbits[:2], name="left"))
circuit.add_register(ClassicalRegister(bits=circuit.clbits[1:], name="right"))
circuit.x(0)
circuit.measure(0, 1)

sampler = backend.sampler(default_shots=4)
data = sampler.run([circuit]).result()[0].data
assert data.left.get_counts() == {"10": 4}
assert data.right.get_counts() == {"01": 4}
```

Use `backend.sampler()` for overlapping, reordered or partial registers.
Qiskit's generic `BackendSamplerV2` assumes contiguous slices. Raw counts and
memory use flat bitstrings in circuit order for these circuits. To compile for a
primitive, request `backend.compile(circuit, output=OutputFormat.QISKIT)`. The
default `backend.compile(circuit)` produces a payload for `backend.run`. If you
check concrete types, `backend.sampler()` and `backend.estimator()` now return
`QDMISampler` and `QDMIEstimator`.

When exporting a placed program, Qiskit wire indices follow the physical site
IDs. Sites 1, 2 and 5 give a six-wire circuit even though `target.num_sites` is
three.

### Run PennyLane 2 QNodes on DDSIM

Install `mqt-core[pennylane2]` for the PennyLane 2 beta on CPython 3.12–3.14
without free threading. Keep `mqt-core[pennylane]` for PennyLane Classic. This
QNode flips wire 0 and reads it first, so every shot gives `10`.

```python
import pennylane2 as qp

device = qp.device("mqt.ddsim.default", wires=2, seed=0)


@qp.qnode(device, shots=32)
def flip_first_wire():
    qp.X(0)
    return qp.counts(wires=[0, 1])


print(flip_first_wire())
```

Reverse the wire list in `qp.counts` to get `01`. To compile a tape directly,
pass it to `QCProgram.from_pennylane`. The
[PennyLane guide](https://mqt.readthedocs.io/projects/core/latest/qdmi/pennylane_device.html)
also covers temporary wires and Catalyst.

### Exchange a CUDA-Q kernel through Quake

A CUDA-Q kernel can run through the
[QDMI endpoint](https://mqt.readthedocs.io/projects/core/latest/qdmi/cudaq.html)
or travel as Quake bytecode to another Python process. The file route also keeps
the two MLIR runtimes separate when their builds are incompatible.

Install `mqt-core[cudaq]` on a supported platform. In an empty directory, run
this script to save the specialized kernel.

```python
import cudaq


@cudaq.kernel
def flip_first_qubit():
    q = cudaq.qvector(2)
    x(q[0])
    mz(q)


module = cudaq.synthesize(flip_first_qubit).qkeModule
with open("flip.qke", "wb") as stream:
    module.operation.write_bytecode(stream, desired_version=4)
```

In a **new Python process** in the same directory, load and sample the kernel.

```python
from pathlib import Path

from mqt.core import ddsim
from mqt.core.mlir import QCProgram, sample

kernel = QCProgram.from_quake(Path("flip.qke").read_bytes())
counts = sample(kernel, target=ddsim.open_device(2), shots=32)
assert counts == {"01": 32}
```

The first qubit is the one that flipped. MQT Core places bit zero on the right,
so the count string is `01`. The same kernel sampled with `cudaq.sample` reports
`10` in allocation order.

### Score a ripple-carry adder

Use the built-in reference sum to check the observed success probability without
simulating a second circuit. Here the incoming carry turns 3 + 4 into 8.

```python
from mqt.core.bench import from_manifest_json, ripple_carry_adder

adder = ripple_carry_adder.RippleCarryAdder(ripple_carry_adder.Options(addend="011", accumulator="100", carry_in=True))
restored = from_manifest_json(adder.manifest_json)
assert restored.case_id == adder.case_id
assert adder.expected_result == "1000"
print(f"{adder.evaluate({'1000': 8, '0000': 2}).success_probability:.0%}")
```

Eight correct results out of ten give `80%`. The new module-level
`from_manifest_json` and `from_instance_specification_json` readers replace the
class methods. They choose the benchmark family from the JSON. A manifest also
checks the case ID.

### Estimate an amplitude from counts

Prepare a state with probability 0.6 of measuring one of two marked outcomes.
Canonical quantum amplitude estimation uses four phase bits here, so its answer
lies on a discrete grid.

```python
from mqt.core.bench import qae
from mqt.core.mlir import sample

problem = qae.Problem(good_states=["01", "10"], amplitude=0.6)
case = qae.QAE(qae.Options(problem=problem, method=qae.Canonical(precision=4)))
counts = sample(case.generate(), shots=512, seed=17)
print(round(case.evaluate(counts).estimate, 3))
```

With this seed the estimate rounds to `0.5`. Increase `precision` for a finer
grid. The
[benchmark catalog](https://mqt.readthedocs.io/projects/core/latest/benchmarks.html)
also shows how to combine independent rounds for maximum-likelihood estimation
or choose the next round from the previous counts. Other new examples include
Deutsch–Jozsa, Simon, a configurable VQE ansatz and GHZ preparation with
measurement feedback.

### Benchmark a route with a known optimum

How many SWAPs are needed to run a circuit on a given device? Generate a circuit
and its reference route together. Give only the circuit and target to the
router.

```python
from mqt.core.bench.routing import Routing
from mqt.core.mlir import CompilerTarget

gate = CompilerTarget.OperationCapability
target = CompilerTarget(
    sites=6,
    connectivity=CompilerTarget.Connectivity([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5), (1, 4)]),
    native_operations=CompilerTarget.NativeOperations([gate("u", 1, 3), gate("cx", 2, 0), gate("gphase", 0, 1)]),
)
case = Routing(target, depth=16, seed=6, swaps=2)
program = case.generate()
print(case.initial_layout, case.swaps)
```

This circuit needs exactly two adjacent SWAPs when the router preserves the
gates and their order on each wire. Initial and final layouts are free. The
bound no longer applies once synthesis can rewrite gates. See the
[routing benchmark](https://mqt.readthedocs.io/projects/core/latest/benchmarks.html#benchmark-qubit-routing)
for the construction.

Target compilation now compares candidate circuits after native synthesis. It
minimizes the two-qubit gate count first, then two-qubit depth, total wire depth
and total gate count. You may see a deeper circuit with fewer entangling gates.
Revisit tests that assume a particular route or compare total depth alone.

### Build a controlled gate from its matrix

Use one `DDPackage.gate` call for a local gate or its controlled version. This
example prepares a Bell state and reads a single amplitude directly from its
decision diagram.

```python
import numpy as np

from mqt.core.dd import DDPackage

dd = DDPackage(2)
h = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
state = dd.matrix_vector_multiply(dd.gate(h, [0]), dd.zero_state(2))
cx = dd.gate(x, [1], controls=[0])
bell = dd.matrix_vector_multiply(cx, state)
assert np.isclose(bell[3], 1 / np.sqrt(2))
```

### Bind Boolean and integer inputs

Use `bind_parameters` for Boolean and integer inputs as well as floating-point
inputs. If a QC or QCO program has no named inputs, `arg0` refers to the first
remaining argument. Read `parameters` again after a partial binding.

```python
from mqt.core.mlir import QCProgram

program = QCProgram.from_mlir_str("""
module {
  func.func @main(%flag: i1, %n: i64) -> (i1, i64) attributes {mqt.entry_point} {
    return %flag, %n : i1, i64
  }
}
""")
assert program.parameters == ["arg0", "arg1"]
program.bind_parameters({"arg0": True})
assert program.parameters == ["arg0"]
program.bind_parameters({"arg0": 42})
assert program.parameters == []
```

### Update Python program calls

If you pin NumPy 1.x, update that pin before installing the Qiskit or PennyLane
Classic extra. Both require NumPy 2 or newer. The minimum depends on your Python
version.

| In 4.2                                                 | In 4.3                                                                                           |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| `mqt.core.__version__` or `mqt.core.version_info`      | `importlib.metadata.version("mqt.core")` returns the installed version as a string.              |
| `qc.num_gates()` or `qco.gate_counts()`                | `qc.inspect().num_gates` or `qco.inspect().gate_counts`                                          |
| `program.control_flow_counts()`                        | `program.inspect().control_flow_counts`                                                          |
| `qco.sample(shots, seed)` or `qir.sample(shots, seed)` | `sample(program, shots, seed)`                                                                   |
| `qir.simulate()`                                       | `simulate(qir)`                                                                                  |
| `qco.expectation_values(observables)`                  | `expectation_values(qco, observables)`                                                           |
| `target.supported_gates`                               | `target.operations` lists capabilities. Query one with `target.supports_operation(name, arity)`. |
| `backend.validate_circuit(circuit)`                    | `serialize_program(circuit, target=backend.target_environment)` for a placed native circuit.     |

Import `importlib.metadata` for the version check and the program functions from
`mqt.core.mlir`. For several counts, call `inspect()` once and reuse its
snapshot. The single- and two-qubit gate counts are also properties of that
snapshot. Keep `qco.simulate(initial_state, dd_package)` when you want a
decision diagram. When writing OpenQASM or IQM JSON files, catch `OSError` for
operating system I/O errors. Direct QIR execution accepts LLVM text, bitcode and
files. Only execute trusted QIR.

Pass `seed=None` for fresh randomness and an integer from 0 through `2**32 - 1`
to replay a simulator run. Zero is now a reproducible seed. Keep the worker
setting and shot count fixed for replay. Use `seed_simulator` on Qiskit
backends. Set the compilation seed separately in `CompilationOptions`.

### Open a device and reuse the session

Replace `qdmi.device_ids()` and `qdmi.open_device(identifier)` with a session.
For a third-party driver, pass `driver_path` and credentials to `Session`. Build
a target from the open device in place of `CompilerTarget.from_device_id`.

```python
from mqt.core import qdmi
from mqt.core.mlir import CompilerTarget

session = qdmi.Session()
print(session.device_ids)
device = session.get_device("mqt.ddsim.default")
target = CompilerTarget.from_device(device)
print(target.num_sites)
```

With the builtin driver, `qdmi.builtin_driver.registered_device_ids()` lists
configured IDs offline.
`qdmi.builtin_driver.open_device(identifier, **settings)` opens just the
selected device. To see which installed Python packages supply manifests, call
`mqt.core.qdmi_discovery.installed_manifests()`. Register manifests before
opening or listing devices. For compilation-only devices, use
`target.to_qiskit()` to export a Qiskit target. Check
`device.supported_program_formats()` before creating a job. Superconducting
device models now reject job creation immediately.

| Caller                 | Opening by ID                                                         | Reusing an open device               |
| ---------------------- | --------------------------------------------------------------------- | ------------------------------------ |
| Qiskit                 | `QDMIBackend.from_device_id(identifier, session_parameters=settings)` | `QDMIBackend(device=device)`         |
| PennyLane              | `QDMIDevice(device=identifier, wires=2, session_parameters=settings)` | `QDMIDevice(device=device, wires=2)` |
| CUDA-Q Python endpoint | `set_target(identifier, session_parameters=settings)`                 | `set_target(device)`                 |

In Qiskit, wrap former `**settings` in `session_parameters` on both
`from_device_id` and `provider.get_backend_by_device_id`. Drop `device_id` from
the constructor when passing a handle. In PennyLane, replace `device_id=` with
`device=`. Pass session overrides only when opening by ID. With the native
CUDA-Q target, choose a device by ID and configure its manifest.

### Move session and job options to the right call

Replace `custom1` through `custom5` with typed slot mappings. For example, the
low-level replacement for `custom1="2"` on a DDSIM session is
`custom_parameters={CustomSessionParameter.CUSTOM1: "2"}`. Prefer
`ddsim.open_device(2)` for that case. Import `CustomSessionParameter` and
`CustomJobParameter` from `mqt.core.qdmi`.

- Pass `custom_parameters` to `Session`, the builtin driver's `open_device`,
  `device.submit_job`, `device.try_submit_job` and `submit_program`. Session
  keys come from `CustomSessionParameter` and job keys from
  `CustomJobParameter`. Omit unused keys. The JSON manifest still uses `custom1`
  through `custom5`.
- Pass provider job mappings as `job_parameters` to generic Qiskit backends,
  PennyLane devices and the CUDA-Q Python endpoint. For DDSIM,
  `ddsim.job_parameters(max_workers=1)` creates a serial execution mapping. Set
  `seed` separately. PennyLane's `DDSIMDevice` takes `num_qubits`, `max_workers`
  and `seed` directly in place of session and job mappings.
- For Qiskit provider subclasses, declare named defaults in `_job_options`.
  Change `_job_parameters(options)` to accept the effective values as keyword
  arguments and return a mapping keyed by `CustomJobParameter`.
- For remote devices, check `device.job_parameter_support().reservation_id`
  before passing `reservation_id`. Set `request_timeout_ms` in session settings
  to limit each request to the provider. The builtin driver accepts `project_id`
  and `backend` as session overrides. The corresponding manifest fields are
  `request-timeout-ms`, `project-id` and `backend`.
- To resume declined entries in Qiskit or PennyLane, call `job.submit()`. Only
  confirmed execution failures trigger automatic retries. If you built
  `mqt.core.plugins.qdmi_batch.Batch` directly, subclass it and implement
  submission, support checks, decoding and error handling. `JobFailure.stage` is
  a `FailureStage`. String comparisons still work. Call `collect()` without
  indices to read all current attempts.
- Replace PennyLane's `QDMIDevice.execution_time` with a timer around the
  execution call.

### Update compiler targets and custom pipelines

Pass the site count or sequence first, or use `sites=` in place of `num_sites=`.
Move a leading target name to `name=`. For example,
`CompilerTarget("pair", 2, **settings)` becomes
`CompilerTarget(2, name="pair", **settings)`. The `target.num_sites` property
stays available. Inspect `target.operations` for the capabilities of an explicit
gate set and `target.native_operations_kind` for the support model.

Omit `qco_pipeline` or pass `None` to `compile_program` for the default
optimizer and layout tracking. Every string, even `"mqt-qco-default"`, selects a
custom pipeline. Custom pipelines require an untargeted compilation and an
output after QCO optimization.

For `mqt-core run` and `mqt-core simulate`, return at least one measured bit or
Boolean from source programs. To sample the final qubits of an OpenQASM program
without explicit measurements, use `mqt.core.mlir.sample(source)` without a
target. Both commands still submit `.ll` and `.bc` files unchanged.

Move compile-only options to `mqt-core compile`. Use `--pass-pipeline` in place
of `--passes`. Replace
`--decompose-multi-controlled --decompose-multi-controlled-min-qubits=4` with
`--pass-pipeline='decompose-multi-controlled{min-qubits=4},mqt-qco-default'`.
Omit `{min-qubits=4}` for the default threshold of three.

Use `qco.run_pass_pipeline(...)` in Python or `qco.runPassPipeline(...)` in C++
with the same pipeline strings. Read gate counts from `qco.inspect()`.

```python
from mqt.core.mlir import QCProgram, VerificationVerdict, verify

source = 'OPENQASM 3; include "stdgates.inc"; qubit q; rx(0.1) q; rx(0.2) q;'
qco = QCProgram.from_openqasm_str(source).to_qco()
qco.run_pass_pipeline("merge-single-qubit-rotation-gates")
assert qco.inspect().num_gates == 1
assert verify(source, qco).verdict == VerificationVerdict.EQUIVALENT
```

| Previous Python call                            | Pipeline string                             |
| ----------------------------------------------- | ------------------------------------------- |
| `qco.merge_single_qubit_rotation_gates()`       | `"merge-single-qubit-rotation-gates"`       |
| `qco.fuse_single_qubit_unitary_runs(basis="u")` | `"fuse-single-qubit-unitary-runs{basis=u}"` |
| `qco.unroll_quantum_loops()`                    | `"func.func(quantum-loop-unroll)"`          |
| `qco.lift_hadamards()`                          | `"hadamard-lifting"`                        |
| `qco.reuse_qubits()`                            | `"reuse-qubits"`                            |
| `qco.run_qubit_reuse_pipeline()`                | `"mqt-qubit-reuse"`                         |

To partially unroll loops, use
`"func.func(quantum-loop-unroll{unroll-factor=2})"`. For programs with helpers,
try `"quantum-ipo,reuse-qubits"` to specialize calls and share workspace across
them. Release local scratch qubits in their allocating block. Mapping and Base
QIR require allocations in the entry block. Use
`"quantum-ipo,inline,symbol-dce"` to inline helpers that still own scratch.

Replace `elide-terminal-swaps` with `elide-permutations{terminal-only=true}`
after `mqt-target-prepare`. Replace `qco::createElideTerminalSwapsPass()` with
`qco::createElidePermutations({.terminalOnly = true})` in C++.

### Check hand-written OpenQASM and MLIR

- Unwritten OpenQASM 3 bits now read as zero in the default compatibility mode.
  Initialize each bit on every reachable path before reading or returning it for
  strict import. This rule includes bits in output registers.
- Make the types of both operands of `&&` and `||` valid even when the left
  operand determines the result. The importer skips evaluation of the unused
  operand but checks its type. Match the widths when both bitwise operands are
  explicitly sized unsigned integers. Shifting an unsigned integer retains its
  width. Explicit integer casts of constant floating-point values truncate
  toward zero.
- In hand-written QC and QCO MLIR, mark one public, top-level function
  definition with `mqt.entry_point` and make all helpers private. The circuit
  and OpenQASM importers set these attributes for you.

### Migrate decision diagrams

Replace `single_qubit_gate`, `two_qubit_gate` and their `controlled_` and
`multi_controlled_` variants with `gate(matrix, targets, controls=...)`. Order
targets from most to least significant in the local matrix. Integers denote
positive controls. Use `Control` for negative controls. Controlled gates take
one to three targets. Keep qubit indices distinct across both lists.

Drop `inc_ref_vec`, `inc_ref_mat`, `dec_ref_vec` and `dec_ref_mat`. Python
objects keep their diagrams alive. Use one package per calculation. Mixing
package-owned diagrams raises `ValueError`. Match nonzero vector widths for
addition, inner products and fidelity. A matrix must act within the vector's
width. Violating these conditions raises `ValueError` in Python and triggers a
fatal error in C++. To copy a vector into another package on the same platform,
use `VectorDD.from_bytes(other, state.to_bytes())`. Use `MatrixDD.from_bytes`
for matrices. Serialization is binary only. Remove the `binary` argument and
convert any text files to binary in 4.2 before upgrading.

The width for `trace` and the mask for `partial_trace` must cover all
represented qubits. For `matrix_kronecker`, the shifted matrix must fit the
package. Invalid widths now raise `ValueError`.

### Rebuild native clients

Use CMake 3.29 or newer and rebuild against the 4.3 headers. The shared library
ABI version (`SOVERSION`) changes from `4.2` to `4.3`. Update explicit library
filenames and wheel repair exclusions that contain the old suffix. Libraries
inside wheels still use unversioned filenames.

The default SDK uses LLVM and MLIR 23.1.8. Source builds of the Python package
require scikit-build-core 1.2 or newer. When embedding MQT Core, select a
consistent SDK through `LLVM_DIR`. The Development component checks the library
and ABI headers.

For C++ benchmarks, replace the ID-only and family-specific readers with
`mqt::bench::parseInstanceSpecificationJSON` or `mqt::bench::parseManifestJSON`.
Check the returned `llvm::Expected<ParsedBenchmark>` before reading
`benchmarkId`, `caseId` or `instance`.

Rebuild code using `mqt::bench::QPE` because its layout changed. Include
`mqt/Dialect/QCO/Utils/Matrix.h` in place of forward declarations of `Matrix2x2`
and `Matrix4x4`. These now alias `SmallMatrix<2>` and `SmallMatrix<4>`. Use
`DIM` for the dimension and pass a fixed array to `fromDiagonal`, for example
`Matrix4x4::fromDiagonal({1., 1., 1., -1.})`. Include
`mqt/Dialect/MQT/Utils/GatePowering.h` for `isIntegerExponent`. Builds with
`DEPLOY=ON` require the release LLVM and MLIR SDK.

### Update C++ compiler integrations

QC and QCO programs share a `QuantumProgram` base class. Read
`program.inspect().numGates` in place of `program.numGates()` and use the same
snapshot for other counts. In MLIR module passes, replace
`getAnalysis<QuantumProgramAnalysis>().info()` with
`getAnalysis<QuantumProgramInfo>()`.

#### Program construction and traversal

- For `QCProgram::bindParameters` and `QCOProgram::bindParameters`, replace
  named `std::map<std::string, double>` arguments with
  `std::map<std::string, mlir::ParameterValue>`. Inline initializer lists such
  as `{{"theta", 0.5}}` still work.
- In the target-free `runDefaultPipeline`, omit the third argument or pass
  `std::nullopt` to select the default. Replace
  `populateDecomposeMultiControlledPipeline(pm, n)` with
  `pm.addPass(mlir::qco::createDecomposeMultiControlled({.minQubits = n}))`.
  Check that `n >= 3` or let the pass diagnose invalid values.
- In place of `mlir::moveRegion`, check the signature conversion before calling
  `inlineRegionBefore` and `applySignatureConversion`. Replace
  `mqt/Support/PrettyPrinting.h` and the `printBox` helpers with
  `moduleOp.print(stream)` and write headings to the stream.
- Remove `QCProgramBuilder::initialize()`. Construction initializes the builder.
  Keep `finalize()`. The installed libraries no longer include
  `QCOProgramBuilder`. Build QC and call `std::move(program).intoQCO()` or
  create QCO operations directly with an MLIR `OpBuilder`.
- Pass controls as a `ValueRange` when a single control would need an extra
  conversion. For `mlir::mqt::buildModifierBody`, supply the dialect's
  `QubitType` and `YieldOp` template arguments. The callback receives a
  `ValueRange` and returns QCO results or `void` for QC. The helper emits the
  yield.
- Replace `qtensor::TensorIterator` and `MLIRQTensorUtils` with
  `qco::WireIterator` and `MLIRQCOUtils`. Replace `qubit()` and `tensor()` with
  `value()`. Access controls, qubits and parameters through operation instances.
  Wire lookups return a null value for unrelated or classical values. The QCO
  function `walkProgramGraph`, callbacks and `WireTraversalTraits` have no
  direct replacement.
- Mapping handles additional idle wires automatically. In custom rewrites,
  replace `IfOp::replaceWithAdditionalQubits` and
  `IndexSwitchOp::replaceWithAdditionalTargets` by building a replacement with
  the extra wires and moving the regions with
  `RewriterBase::inlineRegionBefore`.

#### Targets and passes

- Check target attributes with `CompilerTarget::create(attribute)` before using
  them. The attribute verifier no longer checks target semantics.
- Pass the optional name last in
  `CompilerTarget::create(sites, connectivity, native, std::nullopt, "pair")`.
  `distanceMatrix()` returns `llvm::ArrayRef<uint32_t>`. Replace
  `mlir::nativeRAlias(name)` with `mlir::nativeGateAlias(name)` from
  `mqt/Compiler/NativeGates.h`. Check the optional result and its
  `canonicalName` before reading the fixed R angle at `*alias->parameters[0]`.
- Call `attachTargetEnvironment(moduleOp, environment)` before running the pass
  manager. Replace `populateTargetCompilationPipeline` with
  `pm.addPass(createLowerForTargetPass(mapping, preserveUnitary))` to route and
  synthesize once. Replace `populateTargetSynthesisPipeline` with
  `pm.addPass(createSynthesizeForTargetPass(mapping))` for synthesis alone. Use
  `createCompileForTargetPass` for automatic site selection and comparison of
  candidate routes.
- Set `.useTarget = true` in the options for `createCombineControlledGates`,
  `createDecomposeMultiControlled`, `createFuseSingleQubitUnitaryRuns` and
  `createFuseTwoQubitGates` in place of passing a target to the factory.
- Register simplifications with `qco::populateFixedGatePatterns(patterns)` and
  `qco::populateSingleQubitRotationPatterns(patterns)` in place of per-gate
  `getOptimizationPatterns` hooks.
- Use `mqt::normalizeGlobalPhases(moduleOp, dropEntryPhase)` to control the
  entry phase. This function and `QCProgram::normalizeGlobalPhases()` return
  `void`. Keep checking the result of `QCOProgram::normalizeGlobalPhases()` for
  wire linearity. `synthesizeUnitary1QEuler` emits phase corrections and returns
  an MLIR wire in place of `SynthesizedUnitary1Q`.
- Build a complete permutation including idle slots with
  `Layout<T>::fromMapping(mapping)` or shuffle it with `random(width, seed)`.
  Replace `nProgramQubits()` and `nHardwareQubits()` with `size()` and remove
  calls to `add` and `hasProgramAt`. `qco::Graph` is an adjacency map. Insert
  edges with `graph[u].push_back(v)` and use `qco::findCycle(graph)`, which
  returns an empty vector when no cycle exists.

#### Gate matrices and native synthesis

- In `mlir::qc::StandardGate`, replace `U3` with `U` and `ISWAP` with `iSWAP`.
  Use `R` with the fixed angle and phase from `mlir::nativeGateAlias("gpi")` or
  `mlir::nativeGateAlias("gpi2")` for GPi and GPi2.
- Replace `hasCompileTimeKnownUnitaryMatrix()` and the subsequent lookup with
  one optional query such as `gate.getUnitaryMatrix<Matrix2x2>()`.
  `GPhaseOp::unitaryMatrix` returns a complex scalar in place of `Matrix1x1`.
  For generic gates, replace `getUnitaryMatrix1x1` with
  `getUnitaryMatrix<DynamicMatrix>()` and check the dimension. For RCCX, replace
  `getUnitaryMatrix8x8(out)` with `getUnitaryMatrix<DynamicMatrix>()` and copy
  the cached matrix before modifying it.
- Use ordinary assignment for dynamic matrices, construct them from adjoints
  directly and supply dynamic blocks to `setBottomRightCorner`. Pass the
  original gate and its wire indices to `premultiplyByEmbedded2Q`, even for two
  wires. Remove preliminary reordering if you also pass reversed indices.
- Use `qco::powerUnitary` for principal powers of unitary matrices. Handle an
  empty result when rounding obscures the side of the negative real axis.
  General complex eigenpair APIs are gone. For finite exponents, replace
  `mlir::mqt::isEvenExponent(p)` with
  `mlir::mqt::reduceGateExponent(p, 2) == 0`.
- Check the optional result of `TwoQubitBasisDecomposer::create(basis)`. It
  supports exact synthesis with super-controlled bases. Pass the target Weyl
  decomposition to `twoQubitDecompose`. Read
  `TwoQubitNativeDecomposition::initial` and `steps` in circuit order in place
  of `singleQubitFactors`, `entanglerParameters` and `numBasisUses`. The free
  matrix reconstruction helper is gone.
- Use `CompilerTarget::supports` for ordered placements in place of
  `NativeCostAnalysis::nativeOrientation` and `entanglerOrientation`. Pass a
  rotation count to the runtime `NativeCostAnalysis::select` overload.
- The QCO helpers `checkDeadGate`, `tryEliminateDeadGateValue`, `remEuclid`,
  `foldPauliAngle` and `FoldedPauliAngle` are now private.
- Pass 16 real entries in row-major order to `symmetricEigenDecomposition4x4`.
  It reads the lower triangle. Replace row, column and component helpers on
  `Matrix4x4` with `entries()` or direct element access.

### Update C++ import and export code

Parse OpenQASM before passing it to a compiler pipeline. `CompilerInput` accepts
`QCProgram`, `QCOProgram`, and `JeffProgram`. For text, call
`QCProgram::fromOpenQASMString(source)` and handle the `llvm::Expected`. For a
path, use `loadCompilerInput`. `OpenQASMProgram` remains an output type. Read
the emitted OpenQASM or IQM JSON string from the `.source` field. Keep its owner
alive when borrowing the string. Use `module()` to borrow the MLIR module. Pass
only QIR to `detectQIRFormat(payload)` and handle the returned
`llvm::Expected<QDMI_Program_Format>`.

Compile for your target or call
`mlir::attachTargetEnvironment(program.module(), env)` before export. Direct
calls to `intoOpenQASM2()`, `intoOpenQASM3()`, and `intoQIR(profile)` read the
target from the module. Handle incompatible versions, profiles, or encodings
when creating a `PayloadSpecification`. Its `compilerOutput()` returns
`std::optional<ProgramFormat>` and is empty for external formats such as QPY.

Use `QCProgram::intoQIR` in place of `QIRProgramBuilder`. Replace both
`intoBitcode` overloads with `intoLLVMIR` for in-memory output. The result is a
binary string that can contain null bytes, so pass its exact size to the
consumer.

```cpp
auto bitcode = std::move(program).intoLLVMIR(mlir::PayloadEncoding::Binary);
if (mlir::succeeded(bitcode)) {
  output.write(bitcode->data(), bitcode->size());
}
```

For file output, keep using `writeBitcode(path)`. The Python methods
`to_bitcode()` and `write_bitcode(path)` are unchanged.

### Update custom compiler passes

| 4.2                                                                 | 4.3                                                                                                                                                                 |
| ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `qc-to-qir-base` or `qc-to-qir-adaptive`                            | `qc-to-qir{profile=base}` or `qc-to-qir{profile=adaptive}`. Adaptive is the default.                                                                                |
| `set-qir-attributes-and-metadata{use-adaptive=false}`               | `set-qir-attributes-and-metadata{profile=base}`. Use `profile=adaptive` for the Adaptive Profile.                                                                   |
| `createQCToQIRBase()`                                               | `mlir::createQCToQIR({.profile = mlir::QIRProfile::Base})` from `mqt/Conversion/QCToQIR/QCToQIR.h`. Link `MLIRQCToQIR` and register with `mlir::registerQCToQIR()`. |
| `drop-global-phases`                                                | `normalize-global-phases{drop-entry-phase=true}` to preserve relative phases in controlled operations.                                                              |
| `translateQCToOpenQASM2` or `translateQCToOpenQASM3`                | Use the consuming `QCProgram` methods or [prepare a verified module for `qc::emitOpenQASM`](https://mqt.readthedocs.io/projects/core/latest/mlir/OpenQASM.html).    |
| `populateQCExportPipeline` and `mqt::legalizePayloadControlFlow`    | Use `populateQCCleanupPipeline` and add `mqt::createLegalizeControlFlow()` to the pass manager.                                                                     |
| `getNumBodyUnitaries()` and `getBodyUnitary(i)`                     | Iterate over `op.getBody()->getOps<UnitaryOpInterface>()` using the QC or QCO interface.                                                                            |
| `getTiedResult`, `getTiedQubit`, or `getTiedTarget` on QCO branches | Pass values to `getOutputForInput` or `getInputForOutput`. Use the branch block for a particular arm.                                                               |

The OpenQASM frontend implementation headers `Frontend.h` and `GateCatalog.h`
are private. Include `mqt/Target/OpenQASM/TranslateOpenQASMToQC.h` for
`translateOpenQASMToQC` and the gate policy. Apply any application-specific
input limits before import. `OpenQASMImportOptions::maxOperations` was removed.

Use `QCProgram::intoOpenQASM2` in place of
`populateOpenQASM2PreparationPipeline`. For a custom pipeline, add
`mlir::mqt::createPromoteClassicalMemory()` and
`mlir::qc::createPrepareOpenQASMExport({.openqasm2 = true})` before emission.

### Update low-level QIR integrations

Recompile saved native QIR if it calls `gpi` or `gpi2` with both angles of an
`R` gate. The new signatures take only the axis angle in radians and the qubit
pointer, as in `__quantum__qis__gpi__body(double, ptr)`.
`__quantum__qis__sqrt_iswap__body(ptr, ptr)` takes just the two qubits.

- Remove dependencies on `MLIRQIRProgramBuilder`, `MLIRQIRTranslation`, and
  `mqt/Target/QIR/Export.h`. Include `mqt/Conversion/QCToQIR/Capabilities.h` for
  the capabilities API and use `qir::MODULE_FLAGS` for the former
  `OPTIONAL_CAPABILITIES` table.
- Pass `mlir::QIRProfile` in place of a Boolean to `populateQIRCleanupPipeline`
  and `runQIRCleanupPipeline`.
- Set `LoweringState::profile` before calling
  `prepareClassicalResults(moduleOp, state)`. Use gate-specific symbol getters
  such as `mlir::qir::getFnNameX(controls)` in place of `selectQISFunctionName`.
  Use `mlir::qir::emitOutputRecording` to emit labels and recording calls
  together.
- Check sampling eligibility with `qir::hasStaticReadout`. The runtime
  determines the readout order during execution. Drop `emitHeader` from JIT
  sampling calls and call `runtime().outputProgramHeader()` if you need a
  header. Measure one qubit per `Runtime::measure` call.
- When reading captured results, accept a QIR 2.0 `ARRAY` header followed by one
  `RESULT` per bit alongside the QIR 2.1 `RESULT_ARRAY` form.

### Update native device and decision diagram code

Rebuild native clients against the new headers. The layouts of `dd::Package`,
`dd::UniqueTable` and DD edges changed.

#### QDMI and simulation

- Replace `qdmi::Session::openDevice(id, config)` with
  `qdmi::Session::create(config)`. Check its `llvm::Expected` before calling
  `session->getDevice(id)`. For the builtin driver, use
  `qdmi::builtin_driver::registeredDeviceIds()` in place of
  `registeredQDMIDeviceIds()` and `qdmi::builtin_driver::openDevice(id)` to open
  a single definition. Replace `compilerTargetFromDeviceId` with
  `compilerTargetFromDevice(device)`.
- Pass `qdmi::JobParameters{.shots = shots, .custom = {c1, c2}}` in place of
  positional shot and custom arguments to `submitJob`, `trySubmitJob`,
  `supportsJob`, `submitProgram` and `trySubmitPrograms`. For source input,
  place the parameters before `format` and `options`. For staged submission, use
  `tryPrepareJob` and then submit the prepared job.
- Pass arrays or vectors to QDMI operation queries that take spans of sites or
  doubles. Replace the removed property traits with standard facilities such as
  `std::ranges::contiguous_range` and `std::optional<T>::value_type`. Use the
  standard operation parameter domain property in place of `CUSTOM2`.
- Use `qdmi::openDDSIMDevice(2)` for a two-qubit session. The implementation
  class `qdmi::dd::Device` and `qdmi::Singleton` are gone. Treat job IDs as
  opaque strings and use the reported buffer size. Set
  `QDMI_DEVICE_JOB_PARAMETER_SEED` to a `uint32_t` for replay.
- `mlir::qco::sample` now returns counts only. Drop `shotResults` and migrate
  calls to `sampleShots` that only need counts. There is no replacement for
  individual QCO shot output. Update function pointers for the optional
  `uint32_t` seed and final worker callback.

#### Decision diagrams

- Replace the fixed-arity builders, `DDAdapter.h` and the QCO gate wrappers with
  `dd::Package::makeGateDD(matrix, targets, controls)`. Use flat row-major
  entries, `dd::CVec` and `dd::getMatrixEntries`. `makeDDFromMatrix` takes a
  flat span or a dimension and an entry callback. For positive control indices
  use `makeControlledGateDD`. Check the returned `llvm::Expected`.
- `dd::Controls` is a vector. Use `emplace_back`, sort explicitly if needed and
  replace `dd::CompareControl` lookups with
  `std::ranges::find(controls, q, &dd::Control::qubit)`.
- Use `a.approximatelyEquals(b)` for the former edge comparison. Equality now
  checks node and weight identity. `dd::ComplexTable` replaces the real-number
  table. Read components with `real()` and `imag()`.
- Include `dd/Package.hpp` and call `package.applyGlobalPhase(state, angle)` to
  update a state in place. Check the result of `measurementProbabilities` in
  place of `determineMeasurementProbabilities`. Replace
  `performCollapsingMeasurement(state, i, p, measureZero)` with
  `collapse(state, i, !measureZero, p)`. Use `resetQubit` for a reset.
- Drop the final `true` argument from `applyOperation`. For a right product
  (formerly `false`), use `multiply(input, operation)`. Retain the result with
  `incRef` before releasing the old input with `decRef`.
- Replace `getRootSet` with `holdsReference` or `numReferencedDDs`. Remove
  compute-table sizes from `DDPackageConfig`. Use `UniqueTable::getStats(level)`
  and check the returned `llvm::Expected<dd::TableStatistics>`. Use `clear()` to
  reset IDs along with the table.
- Include `dd/ComputeTable.hpp` for both arities. Use
  `ComputeTable<Result(L, R)>` in place of `ComputeTable<L, R, Result>` and
  `ComputeTable<Result(T)>` in place of `UnaryComputeTable<T, Result>`.
- Pass `edge, width, callback, threshold` to `dd::traverseMatrix` and handle the
  returned `llvm::Error`. Apply index offsets in the callback and include any
  initial scale in the root weight. Replace `dd::intToBinaryString` with
  `std::format("{:0{}b}", value, width)` for positive widths.
- Replace `Package::transfer` by writing `dd::serialize(edge, stream)` to an
  `llvm::raw_ostream` and reading the bytes in the destination package with
  `deserialize<dd::vNode>(bytes)` or `deserialize<dd::mNode>(bytes)`. Pass an
  `llvm::StringRef` and check the returned `llvm::Expected`. Drop filename
  overloads and format flags.
- Ancilla and garbage reduction, magnitude addition, matrix comparison helpers
  and the package statistics report have no direct replacements.
- Check the `llvm::Expected` returned by `kronecker`, `trace` and `partialTrace`
  before using the result.

## [4.2.1]

Python 3.11 users must upgrade to **3.11.5 or newer**. No migration is required
for public APIs from 4.2.0.

PennyLane integrations that overrode the private `QDMIDevice._prepare` method
should override `prepare_program(tape)` instead. Call
`super().prepare_program(tape)` to obtain the `CompiledProgram`, or `None` when
no device job is needed. This hook runs once per preprocessed tape for ordinary
QNodes; Catalyst-compiled QNodes compile in native code and do not call it. Use
the public `compile_options` constructor argument to configure compilation for
both paths.

## [4.2.0]

### Compilation and program ownership

Replace `compile_program(..., inplace=False)` with `copy=True`. Compilation now
consumes typed MLIR inputs by default, including when compilation fails. Source
text, paths, Qiskit circuits, and `OpenQASMProgram` objects remain reusable.
`QCProgram.to_openqasm3()` also consumes its source; pass `copy=True` to retain
it.

Replace `qir.llvm_ir` with `qir.to_llvm_ir(copy=True)` to retain its previous
non-consuming behavior. `QIRProgram.to_bitcode()` and `write_bitcode()` now also
consume their source, including on failure; pass `copy=True` to preserve it.

Use `output` to select the returned representation. Without it, compilation
preserves the input format family, returns a Qiskit circuit for a Qiskit target,
and returns a `CompiledProgram` for a QDMI device or backend. Request
`output=OutputFormat.QC` explicitly where code relied on the old untargeted
default. Replace `compile_program(..., program_format=...)` with a
`TargetEnvironment.from_device(device, program_format=...)` target. Direct
`submit_program` calls still accept `program_format`.

Custom OpenQASM payload specifications now reject `MULTIWAY_BRANCHING` when
their version constraint only accepts OpenQASM 3.0. Use
`PayloadSpecification.from_program_format(ProgramFormat.QASM3)` for the standard
OpenQASM 3 receiver range, which permits 3.1. If the receiver supports only 3.0,
keep that version constraint and omit `MULTIWAY_BRANCHING`.

`cleanup()` and direct serialization no longer perform quantum optimization. Use
`compile_program` for the default optimization and export preparation, or
request explicit quantum passes in a custom pipeline. For example, compile to
Base QIR while preserving the source program:

```python
from mqt.core.mlir import OutputFormat, QCProgram, compile_program

program = QCProgram.from_openqasm_str("OPENQASM 3.0; qubit q; h q;")
qir = compile_program(program, output=OutputFormat.QIR_BASE, copy=True)
assert program.is_valid
```

Mapping now defaults to at least eight layout trials and two refinement rounds.
Set `options.mapping` explicitly when a fixed search budget matters. Native
synthesis can omit very small runtime entanglers within a per-decomposition
average gate fidelity floor of `1 - 1e-12`. Repeated approximations can
accumulate; this is not a whole-program error budget. The
[target compilation guide](https://mqt.readthedocs.io/projects/core/latest/mlir/target_compilation.html)
covers output selection, ownership, and custom pipelines.

### Qiskit and QDMI execution

Upgrade Qiskit to **2.5 or later**. Bundled adapters cover Qiskit 2.5 and 2.6;
later minor versions use the newest compatible adapter optimistically. Qiskit's
experimental native ABI can change between minors, so pin a tested minor for a
fixed compatibility baseline. See the
[Qiskit guide](https://mqt.readthedocs.io/projects/core/latest/mlir/qiskit.html#version-compatibility).

Remove calls to `register_program_serializer`, `unregister_program_serializer`,
and `program_serializer`, imports of `ProgramSerializer`, and provider
`mqt.core.qiskit.program_serializers` entry points. MQT Core now selects and
serializes supported formats itself. Use `backend.compile(circuit)` followed by
`backend.run(compiled)` for compilation, or pass an already native circuit to
`backend.run`. Native serialization follows the compiler's Qiskit import limits;
lower annotated operations, matrix unitaries, and permutations first. Replace
catches of `UnsupportedFormatError` with `TranslationError`.

For direct QDMI submission, retain the `CompiledProgram` when compilation
changes measurement order. Decode raw job results with `decode_counts` or
`decode_shots` and its `result_layout`; Qiskit and PennyLane apply this mapping
automatically. Source submission that needs a nonidentity result layout now
requires explicit compilation. The
[QDMI backend guide](https://mqt.readthedocs.io/projects/core/latest/qdmi/qdmi_backend.html)
and
[direct submission example](https://mqt.readthedocs.io/projects/core/latest/mlir/target_compilation.html#terminal-readout-and-results)
cover these workflows.

### PennyLane devices

PennyLane tapes now use the native compiler and QDMI execution path shared with
Catalyst. Ordinary QNodes still need only `mqt-core[pennylane]`; install
`mqt-core[pennylane,catalyst]` to use `qjit`. Keep the device alive while using
compiled functions. Replace catches of `PennyLaneUnsupportedFormatError` and
`PennyLaneUnsupportedOperationError` with `PennyLaneTranslationError`. The
[PennyLane guide](https://mqt.readthedocs.io/projects/core/latest/qdmi/pennylane_device.html)
covers supported gates, measurements, and device lifetimes.

### QDMI results and DDSIM sampling

`Job.get_dense_statevector()` and `Job.get_dense_probabilities()` now return
writable NumPy arrays instead of lists. The arrays own their storage and remain
valid after the job is destroyed. Use `.tolist()` when a caller needs a list.

DDSIM assigns program index `i` the seed `seed + i` modulo 2⁶⁴. Reordering or
splitting a batch changes its random streams unless the seeds are adjusted.
Seeded adaptive sampling now depends on the requested worker setting, rather
than the number of worker slots granted during execution. Keep that setting
fixed to reproduce samples; use `custom3=1` for serial sampling. Sampling
optimizations can change exact seeded outcomes from 4.1. The
[DDSIM guide](https://mqt.readthedocs.io/projects/core/latest/qdmi/ddsim_device.html)
describes the session and worker controls.

### Command-line tools and Slurm

Replace `mqt-cc` with `mqt-core compile` and `mqt-core-bench` with
`mqt-core bench`. Use `mqt-core simulate` for local DDSIM execution and
`mqt-core run --qdmi-device=...` for a QDMI device. The same commands are
available through `uvx mqt-core` and `python -m mqt.core`. See the
[command-line guide](https://mqt.readthedocs.io/projects/core/latest/installation.html#command-line-tools).

Replace `mqt-core-cli` with `mqt-core`. The directory flags now use hyphens:
`mqt-core-cli --include_dir` becomes `mqt-core --include-dir`, and
`mqt-core-cli --cmake_dir` becomes `mqt-core --cmake-dir`.

The Slurm Playground has moved to
[MQSC Orchestrator](https://github.com/munich-quantum-software/orchestrator).
Use its deployment guide from a separate checkout instead of `examples/slurm` in
MQT Core.

### C++ libraries and source builds

Upgrade uv to **0.13.4 or later** when working from a development checkout. This
is a project tooling requirement, not a wheel runtime dependency.

The shared-library ABI version (`SOVERSION`) changes from `4.1` to `4.2`.
Rebuild downstream C++ libraries against MQT Core 4.2.0. Update any explicit
library filenames or wheel repair exclusions that contain the old suffix. Wheel
libraries use unversioned filenames.

The QDMI C++ client and benchmark libraries are now static, like the DD library.
Continue to install from source and request `COMPONENTS Development` for C++
use. Use an LLVM/MLIR 23.1.x SDK. The wheel's `Runtime` component needs no SDK.

CMake now downloads a compatible LLVM/MLIR SDK when none is available. Set
`MQT_CORE_AUTO_INSTALL_MLIR=OFF` and supply `MLIR_DIR` for offline or cross
builds. See the
[installation guide](https://mqt.readthedocs.io/projects/core/latest/installation.html#setting-up-mlir)
for supported hosts and download controls.

### C++ interfaces

Fallible DD, QDMI, compiler, benchmark, and QIR runtime APIs now return
`llvm::Expected<T>` or `llvm::Error`. Replace exception handlers with checked
results and consume or propagate every error. Use fallible factories such as
`dd::Package::create(...)` and `qdmi::Session::create(...)` instead of direct
construction. Operations using a caller-owned MLIR context retain
`LogicalResult` or `FailureOr<T>`. The
[C++ guide](https://mqt.readthedocs.io/projects/core/latest/cpp_api.html#handle-native-errors)
provides a checked construction example.

Replace `std::ostream` sinks with `llvm::raw_ostream`, and pass bytes to
`Package::deserialize`. Replace `dd::export2Dot` with `dd::exportToDot`. DD
packages and unique tables can only grow; use `Package::reset()` for a full
reset, which invalidates existing DDs. The partial-reset helpers are removed.

Use LLVM JSON values in native benchmark, statistics, and configuration APIs.
Replace `evaluationToJSON(caseId, shots, result)` with
`evaluateJSON(manifest, counts)`; evaluation results now contain `shots`. Rename
`WeakMeasurementGrover` and its options, header, and JSON helpers to
`GroverWeakMeasurement`. Python benchmark names remain unchanged.

Include OpenQASM translation headers from `mqt/Target/OpenQASM/`, replacing
`TranslateQCToOpenQASM3.h` with `TranslateQCToOpenQASM.h`. Include QCO linearity
helpers from `mqt/Dialect/QCO/Utils/LinearityUtils.h`. Replace
`legalize-control-flow` with `legalize-qco-control-flow` in custom QCO
pipelines; the former now names the generic SCF legalization pass.

`QCProgramBuilder` and `QCOProgramBuilder` no longer add an integer status code
when there is no output data. Omit that status value from their builder calls
unless it is data you want the program to return. Pass output values to
`finalize(values)`; these builders infer their types automatically.
`QIRProgramBuilder` keeps its integer status return by default.

## [4.1.0]

### Compilation options and device targets

When compiling programs, move `enable_timing` and `enable_statistics` into a
`CompilationOptions` object. Direct program compilation, pass pipelines, and
`submit_program` when compiling source input use the same options:

```python
from mqt.core.mlir import CompilationOptions, compile_program

source = "OPENQASM 3.0; qubit q;"
compiled = compile_program(source, options=CompilationOptions(enable_timing=True))
```

Explicit native-operation targets now need a single-qubit synthesis basis
available on every site. Two-qubit synthesis also needs a common entangler on
the routing edges. `synthesis_basis.entangler` now holds an `Entangler` object
or `None`. Read its `gate` field where code previously used the gate kind. To
request a new placement for a Qiskit circuit, compile the original logical
circuit. Target compilation rejects attached layout metadata. The
[target compilation guide](https://mqt.readthedocs.io/projects/core/latest/mlir/target_compilation.html)
describes these requirements and the mapping options.

### Qiskit export ownership

`QCProgram.to_qiskit()` and `QCOProgram.to_qiskit()` now consume their source by
default, including when conversion or export fails. Pass `copy=True` when you
need to reuse the program or retain it after an error:

```python
from mqt.core.mlir import QCProgram

program = QCProgram.from_openqasm_str("OPENQASM 3.0; qubit q; h q;")
circuit = program.to_qiskit(copy=True)
assert program.is_valid
```

The
[Qiskit guide](https://mqt.readthedocs.io/projects/core/latest/mlir/qiskit.html)
describes the supported export subset.

### Quantum program contracts

OpenQASM import no longer inserts runtime assertions. Validate runtime inputs
against the preconditions in the
[OpenQASM guide](https://mqt.readthedocs.io/projects/core/latest/mlir/OpenQASM.html)
before execution. Invalid values have no guaranteed result or diagnostic.
OpenQASM and QIR export reject explicit `cf.assert` operations.

Quantum helpers and structured regions must return quantum values in input
order. Use SWAP gates to exchange states instead of permuting result handles.
See the
[quantum resource contract](https://mqt.readthedocs.io/projects/core/latest/mlir/index.html#quantum-resource-contract)
when building programs.

QC gate totals and single-qubit counts now include measurements and resets.
Update checks that assumed these counts covered only unitary operations.
Barriers remain excluded.

Regenerate saved custom QCO assembly or remove its repeated result-type lists.
For example, `qco.h %q : !qco.qubit` replaces
`qco.h %q : !qco.qubit -> !qco.qubit`.

### QDMI device access

For manifest-based device access, replace imports from `mqt.core.qdmi.driver`
with `mqt.core.qdmi.builtin_driver`. This includes `open_device` and
`registered_device_ids`. Replace runtime `DeviceDefinition` registration with
JSON manifests and register them with `builtin_driver.add_manifest(path)` before
the first device lookup. Top-level `device_ids()` now queries a driver session.
Use `builtin_driver.registered_device_ids()` for the local catalogue. The
[configuration guide](https://mqt.readthedocs.io/projects/core/latest/qdmi/configuration.html)
covers manifest registration and driver selection.

Unset `MQT_CORE_QDMI_CONFIG_FILE` and `MQT_CORE_QDMI_CONFIG_JSON` to use
automatic discovery without an override. Empty strings are no longer ignored:
they cause configuration errors.

The Slurm device-opening adapters are removed. Pass the device ID to
`builtin_driver.open_device` and request its matching license in the job script.
The
[Slurm guide](https://mqt.readthedocs.io/projects/core/latest/qdmi/slurm.html)
covers the shared playground and site setup.

### QDMI jobs and DDSIM sampling

Replace `Job.program` with `Job.get_program()` and `Job.program_bytes` with
`Job.get_program(bytes)`. Result queries default to program index zero. Submit a
program list with one format and shared parameters instead of using
`ProgramFormat.BATCH_JOB`. Calibration APIs and `ProgramFormat.CALIBRATION` are
removed. Use provider-specific APIs for calibration.

DDSIM and direct QCO sampling run eligible programs in parallel by default. A
fixed seed reproduces shots for the same effective worker count. For DDSIM jobs,
use `custom3=1` for serial adaptive sampling. QIR runtime failures now fail the
affected QDMI program rather than propagating C++ exceptions. Handle them
through the job. The
[DDSIM guide](https://mqt.readthedocs.io/projects/core/latest/qdmi/ddsim_device.html)
describes worker controls and result handling.

### C++ libraries and source builds

All source builds now require **LLVM/MLIR 23.1 or newer**. Remove
`BUILD_MQT_CORE_MLIR=OFF` and use the `debug` or `release` presets instead of
their no-MLIR variants. Set `MLIR_DIR` to the SDK's `lib/cmake/mlir` directory.

Python wheels retain the QDMI C runtime and native tools, but no longer provide
the C++ development libraries. For C++ DD, QDMI client, or benchmark use,
install from source and request `COMPONENTS Development`. Use an LLVM SDK with
the same major and minor version as the one used to build MQT Core. The DD
library is now static. Rebuild native consumers and update explicit
shared-library ABI suffixes from `4.0` to `4.1`. Wheel libraries use unversioned
filenames.

Set build policies in the consuming project. The exported policy modules and
`MQT::ProjectOptions`/`MQT::ProjectWarnings` are removed. See the
[installation guide](https://mqt.readthedocs.io/projects/core/latest/installation.html)
for the runtime and development components.

### C++ interfaces

QDMI clients replace `qdmi/Client.hpp` with `qdmi/QDMI.hpp`. Open devices
through `qdmi::Session` or `qdmi::builtin_driver::openDevice` instead of the
removed sessionless raw-handle factory. External QDMI drivers and devices must
use the QDMI 1.4 interfaces. Driver ABI major and minor versions must match MQT
Core.

Replace `qdmi::unreachable()` with `llvm_unreachable("reason")` and include
`llvm/Support/ErrorHandling.h` directly.

DD edge methods such as vector and matrix extraction move to free functions. For
example, replace `edge.getVector()` with `dd::getVector(edge)` and
`edge.getMatrix(n)` with `dd::getMatrix(edge, n)`. Include `dd/Edge.hpp`. Python
DD methods keep their interfaces. Use `dd::ComplexNumbers::setTolerance` to set
a positive normal floating-point tolerance before creating DD packages. Invalid
values now throw `std::invalid_argument`. See the
[DD guide](https://mqt.readthedocs.io/projects/core/latest/dd_package.html).

Replace static calls to `dd::RealNumberUniqueTable::hash(value)` with
`table.hash(value)` on the relevant table instance. Bucket indices now depend on
that table's capacity and indexed tolerance. Table growth and tolerance changes
invalidate bucket iterators and reorder chains returned by `getTable()`; entry
addresses remain valid until collection or reset.

Fallible compiler Program APIs and benchmark generators now return LLVM
`LogicalResult` or `FailureOr<T>`. Replace boolean and `has_value()` checks with
`mlir::failed` or `mlir::succeeded`, then access successful results as before.
C++ compilation methods also take `CompilationOptions` in place of separate
timing and statistics booleans. Direct callers of `qco::verifyLinearity` must
link `MLIRQCOUtils`.

Callbacks passed to `mlir::qco::walkProgramGraph` now accept
`llvm::SmallVectorImpl<mlir::Operation*>&` as their second parameter. Replace
explicit `mlir::qco::ReleasedOps&` callback parameters with this type;
`ReleasedOps` remains available for owning storage. The
[C++ compiler guide](https://mqt.readthedocs.io/projects/core/latest/mlir/target_compilation.html#c-source-tree-api)
covers the source-tree interfaces.

## [4.0.0]

### Migrating from MQT Core 3 to 4

MQT Core 4 makes the **MQT Compiler Collection**, built on **MLIR and LLVM**,
the foundation for quantum program representation, transformation, and
compilation. This is a major architectural and API migration from v3's classic
circuit representation. The compiler represents quantum operations together with
classical arithmetic, reusable functions, structured control flow, and
measurement feedback, then lowers supported programs for exchange or execution.

Python circuit users move from `mqt.core.ir` and `mqt.core.load` to
`mqt.core.mlir`. C++ circuit users adopt the compiler's source-tree interfaces
or stay on the v3 release series. The low-level DD and QDMI libraries remain
available; their migration requirements depend on whether they consume classic
circuits or operate directly on states, matrices, devices, and jobs.

The [v4 release overview](CHANGELOG.md#400---2026-09-11) describes the new
compiler capabilities. This guide explains how to adopt them in existing
applications.

This section describes changes since **v3.10.0**. When upgrading from an older
version, also consult the intervening release sections for changes that affect
APIs you still use. In particular, Python 3.11, Apple silicon on macOS 13.3+,
nanobind 3 split-mode wheels, and the FoMaC, CircuitOptimizer, and neutral-atom
removals were already part of v3.10.0; they are not new v4 migrations.

If a downstream package still needs classic circuits, constrain its dependency
to `mqt-core>=3,<4`. Use a v3 tag or version constraint for C++ consumers too.
Use separate virtual environments or installation prefixes for the two versions.

### Choose a migration path

| Your current use                                                           | Start here                                                                                                                                    |
| -------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Load, construct, or convert Python circuits                                | [Python circuit loading and conversion](#python-circuit-loading-and-conversion)                                                               |
| Pass classic circuits to DD simulation or functionality helpers            | [Decision-diagram simulation and functionality](#decision-diagram-simulation-and-functionality)                                               |
| Link `MQT::CoreIR` or `MQT::CoreQASM`, or embed MQT Core in a native build | [C++ libraries and build requirements](#c-libraries-and-build-requirements)                                                                   |
| Discover QDMI devices, submit OpenQASM/QIR jobs, or query results          | [QDMI submission and QIR execution](#qdmi-submission-and-qir-execution)                                                                       |
| Use raw DD states and matrices without classic circuits                    | Keep the low-level DD API; check [native build requirements](#c-libraries-and-build-requirements) and [other API changes](#other-api-changes) |

Port one representative program through import, compilation, and execution
before migrating the rest of an application. Check its unitary, statevector, or
sampled outputs as appropriate, then update downstream dependencies that still
require the classic circuit types. The
[executable compiler tutorials](https://mqt.readthedocs.io/projects/core/latest/tutorials/index.html)
cover these workflows without requiring prior MLIR knowledge.

### Understand the new compiler model

In v3, circuit-facing APIs shared a `QuantumComputation` object and its mutable
operations. In v4, typed program objects own compiler representations:

- **QC** uses references to qubits and serves as the interoperability
  representation for frontends such as OpenQASM and Qiskit.
- **QCO** uses linear quantum values, with each value consumed exactly once. It
  is the main representation for quantum transformations. QTensor and CBit
  provide quantum and classical registers; MLIR supplies classical arithmetic,
  functions, and structured control flow.
- **Output programs** carry the requested representation: QC or QCO for further
  compiler work, OpenQASM source, jeff for structured exchange, or QIR that can
  be serialized as LLVM text or bitcode.

Use `compile_program` to run the shared pipeline and choose where it stops with
`OutputFormat`. Supplying a device target adds compilation for its operations,
topology, and payload contract. Submission is a separate step, so a compiled
payload can be reused while that contract still matches the destination. The
[compiler guide](https://mqt.readthedocs.io/projects/core/latest/mlir/mqt_compiler_collection.html)
also covers explicit passes and custom pipelines.

Code that rewrites operation lists must be adapted to program builders or
compiler passes that preserve the representations' type, control-flow, and
quantum-value invariants. Representation-changing methods can consume their
input, so ownership is also part of the migration. Each frontend, conversion,
and execution path has a supported subset; representing a program in MLIR does
not guarantee that every output format or device can execute it.

### Python circuit loading and conversion

MQT Core removes `mqt.core.ir`, `mqt.core.load`, and the classic `mqt_to_qiskit`
and `qiskit_to_mqt` converters. There are no compatibility aliases for
`QuantumComputation` or its operation and register types.

| Previous use                         | MQT Core 4 replacement                                                                  |
| ------------------------------------ | --------------------------------------------------------------------------------------- |
| `mqt.core.load(path)` for OpenQASM   | `QCProgram.from_openqasm_file(path)` or `compile_program(Path(path), ...)`              |
| Import OpenQASM source text          | `QCProgram.from_openqasm_str(source)`                                                   |
| `qiskit_to_mqt(circuit)`             | `QCProgram.from_qiskit(circuit)` or `compile_program(circuit, ...)`                     |
| `mqt_to_qiskit(circuit)`             | `QCProgram.to_qiskit()` or `QCOProgram.to_qiskit()` on the corresponding program        |
| Construct or edit classic operations | QC/QCO program builders and compiler passes; there is no drop-in operation-list adapter |
| Dump classic operations as OpenQASM  | `compile_program(program, output=OutputFormat.OPENQASM3).source`                        |

Pass a `Path` for file input to `compile_program`; a plain string denotes source
text. This example loads, compiles, and inspects a circuit without a file:

```python
from mqt.core.mlir import OutputFormat, QCProgram, compile_program

source = 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];'
qc = QCProgram.from_openqasm_str(source)
qco = compile_program(qc, output=OutputFormat.QCO_OPTIMIZED)
assert qc.is_valid and qco.is_valid
print(qco.ir)
```

Supported OpenQASM and Qiskit inputs are described in the
[OpenQASM guide](https://mqt.readthedocs.io/projects/core/latest/mlir/OpenQASM.html)
and
[Qiskit guide](https://mqt.readthedocs.io/projects/core/latest/mlir/qiskit.html).

`compile_program` preserves input program objects by default. Direct
representation-changing methods such as `qc.to_qco()` consume their source; pass
`copy=True` when retaining it. Do not use a consumed program or borrowed MLIR
handles from it. Converting to a Qiskit circuit preserves the source.

### Decision-diagram simulation and functionality

The classic circuit-taking functions in `mqt.core.dd`, including `simulate`,
`simulate_statevector`, `sample`, `build_unitary`, and `build_functionality`,
are removed. So are `DDPackage` methods that take classic operation objects. Use
the compiler-backed functions in `mqt.core.mlir`:

| Previous `mqt.core.dd` call        | Compiler-backed replacement                            |
| ---------------------------------- | ------------------------------------------------------ |
| `simulate_statevector(qc)`         | `mqt.core.mlir.simulate(source)`                       |
| `build_unitary(qc)`                | `mqt.core.mlir.build_functionality(source)`            |
| `sample(qc, shots, seed)`          | `mqt.core.mlir.sample(source, shots=shots, seed=seed)` |
| `simulate(qc, initial, package)`   | `qco.simulate(initial, package)` for a `QCOProgram`    |
| `build_functionality(qc, package)` | `qco.build_functionality(package)` for a `QCOProgram`  |

```python
import numpy as np

from mqt.core.mlir import build_functionality, sample, simulate

source = 'OPENQASM 3.0; include "stdgates.inc"; qubit q; h q;'
state = simulate(source)
unitary = build_functionality(source)
counts = sample(source, shots=128, seed=17)
np.testing.assert_allclose(state, np.array([1, 1]) / np.sqrt(2), atol=1e-12)
np.testing.assert_allclose(unitary, np.array([[1, 1], [1, -1]]) / np.sqrt(2), atol=1e-12)
assert set(counts) <= {"0", "1"} and sum(counts.values()) == 128
```

The top-level `simulate` and `build_functionality` functions return dense NumPy
arrays; they do not return DD handles. Dense statevectors and matrices require
space exponential in the number of qubits. Statevector simulation starts a
closed program in the all-zero state and rejects measurement-dependent
computation and resets. Functionality construction requires a supported unitary
program; measurements and resets are not supported.

For DD results, compile to `QCOProgram` and use `build_functionality(package)`
or `simulate(initial_state, package, seed=...)`. The latter consumes one live
reference to the input DD, even when execution fails after input validation.
Keep the package alive and release returned vector or matrix references with
`dec_ref_vec` or `dec_ref_mat`. Raw vector/matrix constructors and DD operations
remain in `mqt.core.dd`.

`sample` returns declared classical outputs in count-string order: the last
returned register first, with each register most-significant-bit first. If the
program has no classical-bit result, it samples all final qubits. A seed of zero
selects nondeterministic seeding for these QCO helpers; nonzero seeds make the
same execution path reproducible. Do not expect the classic simulator's random
sequence to remain unchanged.

### C++ libraries and build requirements

Remove dependencies on `MQT::CoreIR` and `MQT::CoreQASM`, all `ir/` and `qasm3/`
public headers, and the `qc::QuantumComputation` hierarchy. The circuit-facing
`dd/Simulation.hpp` and `dd/FunctionalityConstruction.hpp` headers are also
removed. Use low-level matrix/vector APIs from `MQT::CoreDD` or the compiler's
QC/QCO interfaces for circuit work.

The compiler C++ interfaces are source-tree APIs. `mqt/Compiler/Programs.h` owns
program types; `mqt/Compiler/Pipeline.h` owns compilation;
`mqt/Compiler/QDMIAdapter.h` provides device compilation and submission. Link
the corresponding `MQTCompilerPrograms`, `MQTCompilerPipeline`, or
`MQTCompilerQDMIAdapter` target in an embedded source build. These are not
installed public-header replacements for `MQT::CoreIR`. See the
[C++ compiler example](https://mqt.readthedocs.io/projects/core/latest/mlir/target_compilation.html#c-source-tree-api).

Rebuild downstream native libraries against v4. The shared-library ABI version
changes from `3.10` to `4.0`; update any explicit library filenames or wheel
repair exclusions that contain the old suffix.

Source builds now require **CMake 3.28+** and build the compiler by default,
which requires **LLVM/MLIR 23.1+**. The Python build backend selects CMake
4.4.1+ itself. Wheels already contain the compiler and local simulator; wheel
users do not need to install LLVM separately.

For an LLVM-free C++ build, set `BUILD_MQT_CORE_MLIR=OFF`. This retains the DD
and QDMI libraries and the superconducting device model, but omits the compiler,
compiler-backed benchmark generation, `mqt-cc`, and the DDSIM device. DDSIM
requires MLIR for OpenQASM as well as QIR execution. Do not rely on an old DDSIM
build option to enable it without MLIR.

Prebuilt LLVM/MLIR distributions are available from
[setup-mlir](https://github.com/munich-quantum-software/setup-mlir).
Set `MLIR_DIR` to their `lib/cmake/mlir` directory. A repository-local `.env`
can supply `MLIR_DIR` when it is not set in CMake. The supplied macOS LLVM/MLIR
builds require Clang rather than GCC; AppleClang 17+ is required for MQT's MLIR
code.

#### CMake presets on Windows

All CMake presets now use Ninja. On Windows, remove `-windows` from preset names
when configuring, building, and testing:

| Previous preset           | Replacement       |
| ------------------------- | ----------------- |
| `debug-windows`           | `debug`           |
| `release-windows`         | `release`         |
| `debug-windows-no-mlir`   | `debug-no-mlir`   |
| `release-windows-no-mlir` | `release-no-mlir` |

Install Ninja and run CMake from a Visual Studio developer shell for the target
architecture. Use a new build directory if an existing directory uses the Visual
Studio generator.

### QDMI submission and QIR execution

Existing QDMI device discovery and job APIs remain in `mqt.core.qdmi`. DDSIM now
imports OpenQASM through QC and executes QCO. Inputs must satisfy the compiler's
supported OpenQASM subset. In particular, initialize classical output bits
before reading or returning them. The Qiskit backend preserves Qiskit's
zero-initialized classical-bit semantics during serialization.

Device-directed compilation is separate from submission. Reuse a compiled
payload while its target contract still matches the destination:

```python
from mqt.core.mlir import compile_program, submit_program
from mqt.core.qdmi.driver import open_device

device = open_device("mqt.ddsim.default")
source = 'OPENQASM 3.0; include "stdgates.inc"; qubit q; x q; bit c = measure q;'
compiled = compile_program(source, target=device)
job = submit_program(compiled, target=device, num_shots=32, custom1=17)
assert job.wait()
assert job.get_counts() == {"1": 32}
```

The standalone QIR runner is removed. Its runtime and JIT are internal DDSIM
implementation details. Submit QIR through QDMI instead. Use `str` with
`QIR_BASE_STRING`/`QIR_ADAPTIVE_STRING` and `bytes` with
`QIR_BASE_MODULE`/`QIR_ADAPTIVE_MODULE` from `ProgramFormat`.

Regenerate QIR for the current QIR 2.1 runtime and QIS signatures; legacy
allocator and output overloads are rejected. Each job now owns its runtime,
random-number generator, and output sink. Jobs no longer write QIR records to
process stdout. To retrieve records, submit a positive-shot QIR job with
`custom2=True`, then call `job.get_custom_result(CustomProperty.CUSTOM1, str)`.
Import `CustomProperty` from `mqt.core.qdmi`. Job parameter `custom1` remains
the positive integer seed; it is separate from result `CUSTOM1`.

Statevector extraction supports **both Base and Adaptive QIR**. Zero shots
request state extraction; eligible terminal-sampling jobs also retain the
uncollapsed state. Base extraction requires the first measurement boundary to be
marked `irreversible` and a terminal irreversible region. Adaptive extraction
can execute classical control flow, dynamic allocations, and direct helpers
while deferring terminal Z measurements. It rejects measurement-dependent
computation, resets, and subsequent operations on measured wires. Capturing
output forces per-shot execution and does not retain an uncollapsed state;
OpenQASM and zero-shot jobs reject capture.

For the exact resource, result-use, and lifetime restrictions, see the
[QIR execution contracts](https://mqt.readthedocs.io/projects/core/latest/qir/index.html)
and
[DDSIM guide](https://mqt.readthedocs.io/projects/core/latest/qdmi/ddsim_device.html).

### Other API changes

`dd::toDot` and `dd::export2Dot` keep their signatures, but their node IDs now
follow traversal order. Direct users of `modernNode`, `classicNode`, and
`memoryNode` must pass a node ID between the edge and output-stream arguments.
Direct users of `bwEdge`, `coloredEdge`, and `memoryEdge` must replace the
source/destination edge pair with the destination edge and explicit
source/destination IDs. Prefer `toDot` to assign IDs for a complete graph.

The new typed benchmark API is available through `MQT::CoreBench` and
`mqt.core.bench`; generation also requires the compiler. `mqt-core-bench` is its
command-line interface. These are not drop-in replacements for the circuit
factories removed in v3.10.0. See the
[benchmark guide](https://mqt.readthedocs.io/projects/core/latest/benchmarks.html)
for family options, instance specifications, and result evaluation.

## [3.10.0]

### Shared-library ABI version

The shared-library ABI version (`SOVERSION`) changes from `3.9` to `3.10`.
Rebuild downstream C++ libraries against MQT Core 3.10.0. In `cibuildwheel`
configurations that exclude bundled MQT Core libraries from wheel repair,
replace each `libmqt-core-*.so.3.9` entry with the corresponding
`libmqt-core-*.so.3.10` entry.

### Removal of the `spdlog` dependency

MQT Core no longer discovers, downloads, builds, installs, or exports `spdlog`.
The installed CMake package no longer calls `find_dependency(spdlog)`, and the
Python wheels no longer contain the `spdlog` headers or shared library. QDMI
diagnostics continue to use standard error.

Downstream projects that use `spdlog` must declare and package the dependency
themselves. Stop passing `MQT_CORE_SPDLOG_INSTALL` or `SPDLOG_*` cache variables
when configuring MQT Core. Configure the downstream project's own `spdlog`
dependency instead.

### CircuitOptimizer removal

MQT Core no longer provides `qc::CircuitOptimizer`. Replace the two generic
transformations with `QuantumComputation` member calls:

- Replace `qc::CircuitOptimizer::flattenOperations(qc, customGatesOnly)` with
  `qc.flattenOperations(customGatesOnly)`.
- Replace `qc::CircuitOptimizer::removeFinalMeasurements(qc)` with
  `qc.removeFinalMeasurements()`.

Include `ir/QuantumComputation.hpp` and link `MQT::CoreIR`. MQT QCEC and MQT
QMAP each own their single-qubit gate-fusion implementation. MQT Core provides
no replacement for `singleQubitGateFusion` outside those packages.

MQT QCEC now owns the equivalence-checking transformations `swapReconstruction`,
`removeDiagonalGatesBeforeMeasure`, `eliminateResets`, `deferMeasurements`,
`backpropagateOutputPermutation`, and `elidePermutations`. Use MQT QCEC's
equivalence-checking flow for this behavior, or keep a package-specific
transformation with the consumer that needs it.

MQT QMAP now owns the mapping transformations `decomposeSWAP`, `cancelCNOTs`,
and `replaceMCXWithMCZ`. Replace calls to the corresponding
`qc::CircuitOptimizer` methods with `qmap::decomposeSWAP`, `qmap::cancelCNOTs`,
and `qmap::replaceMCXWithMCZ`, respectively. Include
`datastructures/CircuitOptimizations.hpp` and link `MQT::QMapDS`.

The public `constructDAG` function and the `DAG`, `DAGIterator`,
`DAGReverseIterator`, `DAGIterators`, and `DAGReverseIterators` aliases have no
MQT Core replacement. Build the small traversal structure in the package that
consumes it. MQT QMAP and MQT QuSAT demonstrate this migration.

The public `removeIdentities`, `removeOperation`, `collectBlocks`, and
`collectCliffordBlocks` functions have no replacement. Erase operations through
`QuantumComputation` where needed.

The `MQT::CoreCircuitOptimizer` CMake target and the
`circuit_optimizer/CircuitOptimizer.hpp` header are removed. The
`circuit_optimizer/mqt_core_circuit_optimizer_export.h` header is no longer
generated or installed.

### Pruned DD construction helpers

MQT Core no longer provides `dd::GenerationWireStrategy`,
`dd::generateExponentialState`, or `dd::generateRandomState`. These APIs
generated decision diagrams with selected shapes for tests and have no direct
replacement.

MQT Core also removed `dd::buildFunctionalityRecursive`. The Python
`mqt.core.dd.build_unitary` and `mqt.core.dd.build_functionality` functions no
longer accept the `recursive` argument and always use sequential construction.
Use MQT DDSIM's unitary simulator when recursive pairwise construction is
required.

MQT Core also removed `dd/GateMatrixDefinitions.hpp`,
`dd::opToSingleQubitGateMatrix`, `dd::opToTwoQubitGateMatrix`,
`dd::opToThreeQubitGateMatrix`, `dd::getStandardOperationDD`,
`dd::MEAS_ZERO_MAT`, and `dd::MEAS_ONE_MAT`. Low-level consumers must pass raw
matrices to `dd::Package::makeGateDD` or `makeDDFromMatrix`. Circuit-facing DD
functions continue to translate CoreIR operations internally.

The zero, basis, GHZ, W, dense-vector, dense-matrix, raw gate-matrix, and
sequential circuit constructors remain available.

### macOS support

MQT Core no longer supports x86 macOS. Use Apple silicon with macOS 13.3 or
newer. The new deployment target enables `std::format` in libc++.

### Removal of CoreAlgorithms

MQT Core no longer installs `MQT::CoreAlgorithms` or the headers below
`algorithms/`. MQT Core provides no direct replacement for the removed circuit
factories. Move required implementations to the package that uses them. The
`BUILD_MQT_CORE_BENCHMARKS` option and its legacy DD evaluation target were also
removed.

### Removal of the FoMaC compatibility APIs

MQT Core no longer provides `mqt.core.fomac` or `mqt.core.qdmi.driver.Session`.
Import QDMI entities such as `Device`, `Job`, and `ProgramFormat` from
`mqt.core.qdmi`. Import `DeviceDefinition` and the module-level registry
functions from `mqt.core.qdmi.driver`. Use `registered_device_ids()` to discover
devices and `open_device()` to open a fresh device session. Pass provider
configuration overrides to `open_device()` when a device needs per-open
configuration.

MQT Core also removes the FoMaC name from its C++ API. Apply these replacements:

- `fomac::` becomes `qdmi::`.
- `fomac/FoMaC.hpp` becomes `qdmi/Client.hpp`.
- `fomac/Slurm.hpp` becomes `qdmi/Slurm.hpp`.
- `MQT::CoreFoMaC` becomes `MQT::CoreQDMI`.

The class and function names do not change. For example:

```cpp
#include "qdmi/Client.hpp"

auto device = qdmi::Session::openDevice("mqt.ddsim.default");
```

### Qiskit 2.1 minimum

The minimum Qiskit version increases from **1.1.0 to 2.1.0**, dropping support
for all Qiskit 1.x releases and Qiskit 2.0. Upgrade Qiskit to 2.1.0 or newer.

### Native QDMI Qiskit primitives

`QDMISampler` and `QDMIEstimator` are removed. Use Qiskit's `BackendSamplerV2`
and `BackendEstimatorV2`, or the backend factories with native options:

```python
sampler = backend.sampler(default_shots=2048)
estimator = backend.estimator(default_precision=0.01)
```

Estimator uses positive precision, not `default_shots`: its default is `1/64`
(4096 shots). Grouping, metadata, broadcasting, and standard errors now follow
Qiskit. Sampler requires genuine QDMI `SHOTS`, which DDSIM supports. Counts-only
devices remain usable for Estimator but cannot run Sampler. No shot
reconstruction is available.

`backend.run(memory=True)` preserves shot order. Results include classical
register boundaries; failed jobs and invalid results raise on collection, and
unsupported execution options are rejected. See the
[circuit execution guide](https://mqt.readthedocs.io/projects/core/stable/qdmi/qdmi_backend.html#circuit-execution).

### Private `nlohmann_json` dependency

MQT Core uses `nlohmann_json` only inside its implementation. It no longer
installs the library, exports it, or looks for it in its package configuration.
Depend on `nlohmann_json` directly if your project uses it.

No installed header includes a `nlohmann` header any more. MQT Core removed the
following names:

- `dd::Statistics::json`, `dd::MemoryManagerStatistics::json`,
  `dd::TableStatistics::json`, and `dd::UniqueTableStatistics::json`. Read the
  individual counters instead.
- `dd::UniqueTable::getStatsJson`, `dd::getStatistics`, and
  `dd::getDataStructureStatistics`. Read the counters that the `getStats()`
  functions of the tables and memory managers return.
- The `MQT_CORE_JSON_INSTALL` CMake option.

### Removal of the neutral-atom stack

MQT Core no longer contains neutral-atom functionality. The complete stack moved
to [MQT QMAP](https://github.com/munich-quantum-toolkit/qmap), which is now its
sole owner. Depend on MQT QMAP to keep using this functionality.

MQT Core removed the following names:

- The `MQT::CoreNA`, `MQT::CoreNAFoMaC`, `MQT::CoreQDMINaDevice`, and
  `MQT::CoreQDMINaDeviceConfig` CMake targets.
- The `BUILD_MQT_CORE_QDMI_NA_DEVICE` CMake option.
- The `na/NAComputation.hpp`, `na/entities/*.hpp`, `na/operations/*.hpp`,
  `na/fomac/Device.hpp`, `qdmi/devices/na/Configuration.hpp`, and
  `ir/operations/AodOperation.hpp` headers.
- The `na` C++ namespace.
- The `mqt.core.na` Python module and its `mqt.core.na.qdmi` and
  `mqt.core.na.fomac` submodules.
- The `Move`, `Bridge`, `AodActivate`, `AodDeactivate`, and `AodMove`
  `qc::OpType` values, together with `QuantumComputation::move`,
  `QuantumComputation::cmove`, `QuantumComputation::mcmove`,
  `QuantumComputation::bridge`, and the OpenQASM names `move`, `bridge`,
  `aod_activate`, `aod_deactivate`, and `aod_move`.
- The bundled `mqt.na.default` QDMI device.

### Removal of the ZX-calculus library

MQT Core no longer provides the `mqt-core-zx` library, the `MQT::CoreZX` CMake
target, the `mqt-core/zx` headers, or the global `zx` namespace. Remove these
from downstream includes and link dependencies. Equivalence-checking users
should use [MQT QCEC]; QCEC's ZX implementation is internal and is not a
replacement public API.

The build-tree `MQT::Multiprecision` alias, the installed `MQT::multiprecision`
target, the `USE_SYSTEM_BOOST`, `MQT_CORE_WITH_GMP`, and
`MQT_CORE_ZX_SYSTEM_BOOST` CMake options, and the `BOOST_MIN_VERSION` cache
variable have also been removed. MQT Core no longer discovers, fetches, or
exports configuration for Boost.Multiprecision or GMP.

### Removal of density matrix support from the DD package

MQT Core no longer provides density matrix decision diagrams or the related
deterministic and stochastic noise functionality. [MQT DDSIM] 2.5.0 and newer
provide this functionality in the `dd::ddsim` namespace. Downstream code that
used the MQT Core APIs must migrate to MQT DDSIM or provide the functionality
directly. The `ATrue`, `AFalse`, `MultiATrue`, and `MultiAFalse` operation types
have also been removed.

### Removal of DD approximation support

MQT Core no longer provides the decision-diagram approximation algorithm. The
algorithm had no production owner in the MQT ecosystem. Remove uses of the
`dd/Approximation.hpp` header, the `dd::ApproximationMetadata` type, and the
`dd::approximate` function. MQT Core does not provide a replacement.

### CoreIR API cleanup

The CoreIR API cleanup requires the following migrations:

- Replace `getNmeasuredQubits()` and `num_measured_qubits` with
  `getNoutputQubits()` and `num_output_qubits`, respectively.

- Replace permutation-aware `Operation::equals()` and `getUsedQubitsPermuted()`
  calls by applying the permutation to cloned operations before comparing them.

- Replace `getHighestLogicalQubitIndex()`, `printStatistics()`, and
  `printPermutation()` with `initialLayout.maxValue()`, the individual count
  accessors, and direct `Permutation` iteration, respectively.

- Construct output-permutation measurements explicitly instead of calling
  `appendMeasurementsAccordingToOutputPermutation()`.

- Replace direct `Operation::dumpOpenQASM2()`, `dumpOpenQASM3()`, or
  `dumpOpenQASM()` calls with `qasm3::Serializer`. The register-map aliases
  moved from `ir/Register.hpp` to `qasm3/Serializer.hpp`:

  ```cpp
  #include "qasm3/Serializer.hpp"

  qasm3::Serializer(stream, qc::Format::OpenQASM2)
      .serialize(operation, qubitMap, bitMap);
  ```

  Use `qc::Format::OpenQASM3` for OpenQASM 3 output. The relocated maps own
  their register metadata instead of retaining references to the registers used
  to construct them. Packages that define custom `Operation` subclasses must own
  serialization for their extended syntax; in particular, MQT QMAP owns
  neutral-atom OpenQASM serialization.

The register lookup helpers `getQubitRegister()`, `getPhysicalQubitIndex()`, and
`physicalQubitIsAncillary()` are now private implementation details.

### QuantumComputation random-number generator

`QuantumComputation` no longer stores a random-number generator or seed. Remove
the third `seed` argument from C++ and Python constructor calls. C++ callers
that used `QuantumComputation::getGenerator()` must create and own a
random-number generator instead. Randomized circuit generators continue to
accept a seed and now own a separate generator for each call.

### Removal of the `datastructures` (sub)library

MQT Core no longer provides the `datastructures` (`ds`) sublibrary. [MQT QMAP]
3.8.0 and newer provide the moved code under `datastructures/` through the
`MQT::QMapDS` CMake target. Downstream users must depend on MQT QMAP or provide
the required data structures directly.

### Python 3.11 and Stable ABI wheels

MQT Core now requires Python 3.11 or newer. Upgrade the Python environment
before installing this release.

MQT Core now publishes one `cp311-abi3` wheel for GIL-enabled CPython 3.11 and
newer. Free-threaded support starts with CPython 3.15 in a separate
`cp315-abi3t` wheel. MQT Core no longer publishes free-threaded CPython 3.13 or
3.14 wheels.

This release updates `nanobind` to 3.0.1, which changes the `nanobind` ABI.
Rebuild downstream native Python extensions that use MQT Core's `nanobind`-bound
C++ types. Pure Python consumers do not need to recompile anything.

The Python bindings depend on `nanobind-backend`, which supplies the
interpreter-specific `nanobind` runtime. This dependency does not change the C++
API or the Python import paths.

## [3.9.2]

### Optional QDMI shot counts

QDMI jobs whose repetition count is encoded in the program can now omit
`num_shots`. Existing C++ calls that pass a `size_t` keep the same ABI and
behavior; new C++ overloads omit the argument, while Python accepts `None` and
uses it by default.

## [3.9.1]

### Program serializers for the Qiskit backend

The Qiskit backend no longer decides in its own code how to turn a circuit into
a program. It takes every program format from a registered _program serializer_,
and MQT Core registers its own OpenQASM 2 and OpenQASM 3 serializers the same
way as everyone else.

A serializer takes the circuit and the backend. It returns `str` for a text
format and `bytes` for a binary format;
{py:func}`~mqt.core.qdmi.is_binary_program_format` states which kind a format
carries. Register one at run time:

```python
import io

from qiskit import qpy

from mqt.core.plugins.qiskit import register_program_serializer
from mqt.core.qdmi import ProgramFormat


def my_qpy_serializer(circuit, backend) -> bytes:
    buffer = io.BytesIO()
    qpy.dump(circuit, buffer)
    return buffer.getvalue()


register_program_serializer(ProgramFormat.QPY, my_qpy_serializer)
```

A package that owns a device advertises its serializer through the
`mqt.core.qiskit.program_serializers` entry point group instead, so MQT Core
finds it without importing the package:

```toml
[project.entry-points."mqt.core.qiskit.program_serializers"]
IQM_JSON = "iqm.qdmi.serializers:qiskit_to_iqm_json"
```

`mqt.core.plugins.qiskit.serializers.PROGRAM_FORMAT_PREFERENCE` states which
format the backend picks when a device accepts several. Pass `replace=True` to
`register_program_serializer` to take over a format that already has a
serializer, including OpenQASM 2 and OpenQASM 3.

A backend subclass that must represent a device-native operation outside
Qiskit's standard gate library sets `_EXTRA_GATES`:

```python
class MyBackend(QDMIBackend):
    _EXTRA_GATES = {"move": MoveGate()}
```

### IQM JSON serialization moved to QDMI-on-IQM

MQT Core no longer provides `qiskit_to_iqm_json` or `MoveGate`.
[QDMI-on-IQM](https://github.com/iqm-finland/QDMI-on-IQM) owns both. Import them
from `iqm.qdmi` instead:

```python
from iqm.qdmi.serializers import qiskit_to_iqm_json
from iqm.qdmi.gates import MoveGate
```

Installing `iqm-qdmi` is enough to keep submitting IQM JSON. The package
advertises its serializer through the entry point group described above, so a
backend over an IQM device needs no code change.

## [3.9.0]

### Shared-library ABI version

The shared-library ABI version (`SOVERSION`) changes from `3.8` to `3.9`.
Rebuild downstream C++ libraries against MQT Core 3.9.0. In `cibuildwheel`
configurations that exclude bundled MQT Core libraries from wheel repair,
replace each `libmqt-core-*.so.3.8` entry with the corresponding
`libmqt-core-*.so.3.9` entry.

### `nanobind` updated to version 2.15.0

`nanobind` 2.15.0 changes the `nanobind` ABI. Rebuild downstream native Python
extensions that use MQT Core's `nanobind`-bound C++ types. Pure Python consumers
do not need to recompile anything.

### QDMI updated to version 1.3.3

The minimum supported QDMI version changes from 1.3.2 to 1.3.3. CMake builds
that use a system installation of QDMI must provide version 1.3.3 or newer.
Builds that let MQT Core fetch QDMI need no change.

### QDMI calibration runs and batch jobs

`Device::submitJob` used to reject `CALIBRATION` and `BATCH_JOB` together, which
left MQT Core reporting that a device needs calibration through
`needs_calibration()` without any way to trigger one. The two formats are
different cases and are now treated as such.

A calibration run has its own entry point. QDMI does not require a program for
one, so the payload is optional; when it is present, the device defines what it
means:

```python
device.submit_calibration_job()
device.submit_calibration_job("configuration")
```

In C++, use `Device::submitCalibrationJob`. A calibration run executes no
circuit, so neither form takes a shot count.

Batch jobs are explicitly unsupported. A batch job's program is a list of job
handles rather than a byte payload, which `submitJob` cannot express. Passing
`ProgramFormat.BATCH_JOB` to `submit_job` raises `ValueError` in Python and
`std::invalid_argument` in C++.

### Removal of QDMI configuration through `pyproject.toml`

MQT Core no longer reads QDMI device definitions from a `[tool.qdmi]` table in
`pyproject.toml`. Project discovery now looks only for `qdmi.json`. Move an
existing table into a `qdmi.json` file beside the `pyproject.toml`. For example,
replace this `pyproject.toml` table:

```toml
[tool.qdmi]
devices = [
  { id = "example.device", library = "libexample-device.so", prefix = "EXAMPLE" },
]
```

with this `qdmi.json`:

```json
{
  "schema-version": 1,
  "qdmi": {
    "devices": [
      {
        "id": "example.device",
        "library": "libexample-device.so",
        "prefix": "EXAMPLE"
      }
    ]
  }
}
```

The JSON document adds the `"schema-version": 1` key and nests the device array
under `qdmi`. Every other key keeps its name and meaning. Relative paths still
resolve against the file that declares them. `MQT_CORE_QDMI_CONFIG_FILE`,
`MQT_CORE_QDMI_CONFIG_JSON`, the system and user files, and the packaged
`*.qdmi.json` fragments do not change.

### QDMI Qiskit primitive options

`QDMISampler` and `QDMIEstimator` no longer accept the MQT-specific `options`
mapping. Pass shot and precision defaults directly, preferably through the
backend factories:

```python
sampler = backend.sampler(default_shots=2048)
estimator = backend.estimator(default_precision=0.01, default_shots=2048)
```

Replace `QDMIEstimator(..., options={"default_shots": shots})` with
`QDMIEstimator(..., default_shots=shots)`. The sampler ignored its former
`options` mapping, so remove that argument without replacement.

### Runtime-configurable SC QDMI device

The built-in superconducting QDMI provider now parses its device description
when each session is initialized. The `mqt-core-qdmi-sc-device-gen` target,
SC-specific generator executable, `sc::writeHeader`, `sc::writeJSONSchema`, and
generated `DeviceMemberInitializers.hpp` file have been removed. Replace
generator API use with `sc::Device` and the `sc::readJSON` functions declared in
`qdmi/devices/sc/Configuration.hpp`.

### Runtime-configurable neutral-atom QDMI device

The built-in neutral-atom QDMI provider now parses its device description when
each session is initialized. The `mqt-core-qdmi-na-device-gen` target,
`mqt-core-qdmi-na-device-generator` executable, `na::writeHeader`, and generated
`DeviceMemberInitializers.hpp` file have been removed. Replace generator API use
with the `na::Device` configuration type and the `na::readJSON` functions in
`qdmi/devices/na/Configuration.hpp`.

At runtime, use the registry `session.device-config` field or Python
`device_config` and `device_config_file` arguments. Direct low-level QDMI
clients pass inline JSON through CUSTOM1 or a file path through CUSTOM2.

### QDMI Python namespace

The native Python module has moved from `mqt.core.fomac` to `mqt.core.qdmi`.
QDMI entities such as `Device`, `Job`, and `ProgramFormat` are in
`mqt.core.qdmi`. Import functions and classes from `mqt.core.qdmi.driver` for
device discovery, registration, and opening:

```python
from mqt.core.qdmi.driver import open_device

device = open_device("mqt.ddsim.default")
```

`mqt.core.fomac` remains available in MQT Core v3 and re-exports the same
objects. Importing that module emits a `DeprecationWarning`. It will be removed
in MQT Core 4.0. The legacy `driver.Session` class also emits a
`DeprecationWarning` when constructed and will be removed in 4.0. Replace
session-based discovery with `registered_device_ids()` and `open_device()` from
`mqt.core.qdmi.driver`.

The neutral-atom specialization has moved from `mqt.core.na.fomac` to
`mqt.core.na.qdmi`. The former submodule remains a v3 compatibility alias and
will be removed in MQT Core 4.0.

The C++ FoMaC namespace, headers, library, and `MQT::CoreFoMaC` target do not
change.

### Python binding CMake helper

The `add_mqt_python_binding_nanobind` function is now called
`add_mqt_python_binding`. Rename the calls in downstream `CMakeLists.txt` files:

```cmake
add_mqt_python_binding(
  MYPACKAGE
  py_mypackage
  ${SOURCES}
  MODULE_NAME
  _core
  INSTALL_DIR
  .
  LINK_LIBS
  MQT::Core)
```

The old `add_mqt_python_binding` function built modules with `pybind11` and has
been removed. MQT Core now uses that name for its `nanobind` helper. The
arguments to the renamed helper do not change.

## [3.8.0]

The shared library ABI version (`SOVERSION`) is increased from `3.7` to `3.8`.
Thus, consuming libraries need to update their wheel repair configuration for
`cibuildwheel` to ensure the `mqt-core` libraries are properly skipped in the
wheel repair step.

### QDMI updated to version 1.3.2

MQT Core already bundled QDMI 1.3.2 in the previous release, but now also
requires at least that version when using a system-provided QDMI installation.

### Bundled QDMI devices in embedded builds

The bundled QDMI devices now have individual CMake options:
`BUILD_MQT_CORE_QDMI_DDSIM_DEVICE`, `BUILD_MQT_CORE_QDMI_NA_DEVICE`, and
`BUILD_MQT_CORE_QDMI_SC_DEVICE`. All three remain enabled by default in a
standalone MQT Core build. They default to disabled when MQT Core is consumed
through CMake's `FetchContent` or `add_subdirectory`; embedded consumers can
enable only the devices they need before making MQT Core available. The QDMI
driver and FoMaC libraries remain available independently.

### QDMI runtime device registration

The unstable runtime-loading helpers have been replaced with registration by a
stable device ID followed by an explicit open. In Python, replace
`add_dynamic_device_library(library_path, prefix, ...)` with:

```python
from mqt.core.fomac import DeviceDefinition, open_device, register_device

definition = DeviceDefinition("my.device", library_path, prefix, base_url="https://device.example")
register_device(definition)
device = open_device("my.device")
```

Per-backend session values can be passed directly to
`open_device("my.device", base_url=..., token=...)`. Every call creates a fresh
device session without registering another device ID. Repeated integration setup
can use `register_device_if_absent(definition)` instead of suppressing
duplicate-ID errors; invalid definitions are still rejected, and a device
disabled by higher-precedence configuration remains reserved.

The equivalent C++ flow is:

```cpp
qdmi::DeviceDefinition definition{.id = "my.device",
                                  .library = libraryPath,
                                  .prefix = prefix};
auto& driver = qdmi::Driver::get();
driver.registerDevice(definition);
auto device = fomac::Session::openDevice("my.device");
```

Registration validates and stores metadata without loading native code. Opening
an unknown or disabled ID fails. `fomac::Session::openDevice` creates a fresh
owned session on every call. `qdmi::Driver::open(id)` retains its cached-device
behavior for client callers.

See the {doc}`QDMI device configuration guide <qdmi/configuration>` for the
versioned JSON and TOML formats, configuration precedence, and relocatable
device manifests.

### FoMaC program payload handling

FoMaC now distinguishes textual programs from exact binary payloads. In C++, use
`Device::submitJob(const std::string&, ...)` for text formats and
`Device::submitJob(std::span<const std::byte>, ...)` for binary formats. In
Python, pass `str` for text and `bytes` for binary payloads. In particular, QIR
`*_STRING` formats are text, while QIR `*_MODULE` formats are LLVM bitcode and
must be submitted as bytes.

`Job::getProgram()` and Python's `Job.program` remain the textual accessors and
now reject binary or non-null-terminated payloads. Use `Job::getProgramBytes()`
or `Job.program_bytes` to retrieve the exact submitted bytes. Calibration and
batch-job formats cannot be submitted through these generic program APIs because
their QDMI payloads have specialized representations.

### QDMI child devices

The QDMI driver now translates device-library-specific `QDMI_Child_Device`
handles into client-facing `QDMI_Device` handles backed by dedicated child
sessions. Direct child devices can be queried through
`fomac::Device::getChildDevices()` in C++ and `Device.child_devices()` in
Python. Devices without child-device support continue to behave unchanged.

## [3.7.0]

The shared library ABI version (`SOVERSION`) is increased from `3.6` to `3.7`.
Thus, consuming libraries need to update their wheel repair configuration for
`cibuildwheel` to ensure the `mqt-core` libraries are properly skipped in the
wheel repair step.

### `nanobind` updated to version 2.13.0

This release updates the `nanobind` dependency to version 2.13.0, which includes
an ABI bump. Any existing code that uses the `mqt-core` Python bindings will
need to be recompiled with the new `nanobind` version.

### QDMI updated to version 1.3.2

While not a breaking change, this release updates the QDMI dependency to version
1.3.2

### CMake presets

[CMake presets] have been added to provide a standardized and reproducible way
to configure builds across different platforms. These presets are also used in
our CI. They assume that `MLIR_DIR` is defined in your environment and pointing
to an MLIR installation.

On Unix systems, the `debug`, `release`, and `coverage` presets can be used to
configure, build, and test MQT Core.

```console
cmake --preset release
cmake --build --preset release
ctest --preset release
```

Additionally, the `lint` preset can be used to configure and build MQT Core in
preparation for a `clang-tidy` run.

If you are on Windows, use the `debug-windows` and `release-windows` presets.

## [3.6.0]

The shared library ABI version (`SOVERSION`) is increased from `3.5` to `3.6`.
Thus, consuming libraries need to update their wheel repair configuration for
`cibuildwheel` to ensure the `mqt-core` libraries are properly skipped in the
wheel repair step.

### Changes to builtin QDMI devices

The builtin QDMI devices (with prefixes `MQT_SC`, `MQT_NA`, and `MQT_DDSIM`) are
now all built as shared libraries by default. In turn, the shared library
wrappers (with prefixes `MQT_SC_DYN` and `MQT_NA_DYN`) have been removed
entirely. MQT Core's QDMI driver will automatically load the shared libraries of
the builtin devices if they are available in the library search path. If you
were previously using the statically builtin devices, no changes should be
necessary as the shared libraries are now the default. If you were previously
using the shared library wrappers, you should switch to using the builtin
devices instead, which are now shared libraries by default.

### Broader operation support in QDMI Qiskit converter

The QDMI Qiskit converter now supports a broader range of operations, including
multi-controlled gates such as `mcx`, `mcz`, `mcrx`, and more. As a consequence,
these operations can now be directly used without requiring decomposition, for
example, with the builtin `DDSIM` QDMI device.

### Minimum supported Qiskit version

From this release onwards, MQT Core requires Qiskit version 1.1.0 or higher.
This is due to the fact that we are relying on some fixes to Qiskit primitives
that were introduced in that version. If you are using MQT Core with Qiskit,
please ensure that you have updated to Qiskit 1.1.0 or higher to avoid any
compatibility issues.

## [3.5.1]

No breaking changes.

### Component-based CMake installs

Fixed exported `nlohmann_json` CMake metadata so `find_package(mqt-core CONFIG)`
no longer propagates an invalid `.../COMPONENT` include directory in
component-based installations. Anyone relying on an installed version of
`mqt-core` should update from 3.5.0 to 3.5.1.

## [3.5.0]

The shared library ABI version (`SOVERSION`) is increased from `3.4` to `3.5`.
Thus, consuming libraries need to update their wheel repair configuration for
`cibuildwheel` to ensure the `mqt-core` libraries are properly skipped in the
wheel repair step.

### `nanobind` updated to version 2.12.0

This release updates the `nanobind` dependency to version 2.12.0, which includes
an ABI bump. Any existing code that uses the `mqt-core` Python bindings will
need to be recompiled with the new `nanobind` version.

## [3.4.0]

The shared library ABI version (`SOVERSION`) is increased from `3.3` to `3.4`.
Thus, consuming libraries need to update their wheel repair configuration for
`cibuildwheel` to ensure the `mqt-core` libraries are properly skipped in the
wheel repair step.

### Python wheels

This release contains two changes to the distributed wheels.

First, we have removed all wheels for Python 3.13t. Free-threading Python was
introduced as an experimental feature in Python 3.13. It became stable in Python
3.14.

Second, for Python 3.12+, we are now providing Stable ABI wheels instead of
separate version-specific wheels. This was enabled by migrating our Python
bindings from `pybind11` to `nanobind`.

Both of these changes were made in the interest of conserving PyPI space and
reducing CI/CD build times. The full list of wheels now reads:

- 3.10
- 3.11
- 3.12+ Stable ABI
- 3.14t

### QDMI-Qiskit integration

This release introduces a Qiskit `BackendV2`-compatible interface to QDMI
devices. The `mqt.core.plugins.qiskit` module has been extended with
`QDMIProvider`, `QDMIBackend`, and `QDMIJob` classes that allow running Qiskit
circuits on QDMI-compliant devices.

Users can now execute Qiskit circuits directly on QDMI devices:

```python
from mqt.core.plugins.qiskit import QDMIProvider

provider = QDMIProvider()
backend = provider.get_backend("MQT Core DDSIM QDMI Device")
job = backend.run(circuit, shots=1024)
result = job.result()
```

The backend automatically converts circuits to QASM, introspects device
capabilities, validates circuits, and formats results. The existing FoMaC
interface (`mqt.core.fomac`) remains fully supported for direct, low-level
access to QDMI devices.

Install with Qiskit support: `uv pip install "mqt-core[qiskit]"`

See the
[Qiskit Backend documentation](https://mqt.readthedocs.io/projects/core/stable/qdmi/qdmi_backend.html)
for details.

### Argument name changes in `QuantumComputation` and `CompoundOperation` dunder methods

Since we enabled `ty` for type checking, it revealed that some of the dunder
methods of `QuantumComputation` and `CompoundOperation` had incorrect argument
names, which would prevent these classes from properly implementing the
`MutableSequence` protocol. This release fixes these issues by renaming the
arguments of the following methods:

- `QuantumComputation.__getitem__`
- `QuantumComputation.__setitem__`
- `QuantumComputation.__delitem__`
- `QuantumComputation.insert`
- `QuantumComputation.append`
- `CompoundOperation.__getitem__`
- `CompoundOperation.__setitem__`
- `CompoundOperation.__delitem__`
- `CompoundOperation.insert`
- `CompoundOperation.append`

All index arguments are now named `index` instead of `idx` (or `i` or `slice`)
and all values are now named `value` instead of `val` (or `op` or `ops`).

### DD Package evaluation

This release moves the DD Package evaluation functionality from within the
`mqt.core` package to a dedicated script in the `eval` directory. In the
process, the `mqt-core-dd-compare` entry point as well as the `evaluation` extra
have been removed. The `eval/dd_evaluation.py` script acts as a drop-in
replacement for the previous CLI entry point. Since the `eval` directory is not
part of the Python package, this functionality is only available via source
installations or by cloning the repository.

## [3.3.0]

The shared library ABI version (`SOVERSION`) is increased from `3.2` to `3.3`.
Thus, consuming libraries need to update their wheel repair configuration for
`cibuildwheel` to ensure the `mqt-core` libraries are properly skipped in the
wheel repair step.

### IfElseOperation

This release introduces an `IfElseOperation` to the C++ library and the Python
package to support Qiskit's `IfElseOp`. The new operation replaces the
`ClassicControlledOperation`.

An `IfElseOperation` can be added to a `QuantumComputation` using `if_else()`.

```python
qc.if_else(
    then_operation=StandardOperation(target=0, op_type=OpType.x),
    else_operation=StandardOperation(target=0, op_type=OpType.y),
    control_bit=0,
)
```

If no else operation is needed, the `if_()` method can be used.

```python
qc.if_(op_type=OpType.x, target=0, control_bit=0)
```

### End of support for Python 3.9

Starting with this release, MQT Core no longer supports Python 3.9. This is in
line with the scheduled end of life of the version. As a result, MQT Core is no
longer tested under Python 3.9 and no longer ships Python 3.9 wheels.

## [3.2.0]

The shared library ABI version (`SOVERSION`) is increased from `3.1` to `3.2`.
Thus, consuming libraries need to update their wheel repair configuration for
`cibuildwheel` to ensure the `mqt-core` libraries are properly skipped in the
wheel repair step.

With this release, the minimum required C++ version has been raised from C++17
to C++20. The default compilers of our test systems support all relevant
features of the standard. Some frameworks we plan to integrate with even require
C++20 by now.

The `dd.BasisStates`, `ir.operations.ComparisonKind`,
`ir.operations.Control.Type`, and `ir.operations.OpType` enums are now exposed
via `pybind11`'s new `py::native_enum`, which makes them compatible with
Python's `enum.Enum` class (PEP 435). As a result, the enums can no longer be
initialized using a string. Instead of `OpType("x")`, use `OpType.x`.

## [3.1.0]

The shared library ABI version (`SOVERSION`) is increased from `3.0` to `3.1`.
Thus, consuming libraries need to update their wheel repair configuration for
`cibuildwheel` to ensure the `mqt-core` libraries are properly skipped in the
wheel repair step.

Even though this is not a breaking change, it is worth mentioning to developers
of MQT Core that all Python code (except tests) has been moved to the top-level
`python` directory. Furthermore, the C++ code for the Python bindings has been
moved to the top-level `bindings` directory.

### DD Package

The `makeZeroState`, `makeBasisState`, `makeGHZState`, `makeWState`, and
`makeStateFromVector` methods have been refactored to functions taking the DD
package as an argument. These functions reside in the `StateGeneration` header.
Any existing code that uses these methods must replace the respective calls with
their function counterpart.

## [3.0.0]

This major release introduces several breaking changes, including the removal of
deprecated features and the introduction of new APIs. In preparation for this
release, most direct dependents of MQT Core have been updated to use the new
APIs. The following sections describe the most important changes and how to
adapt your code accordingly. We intend to provide a more comprehensive migration
guide for future releases.

### Intermediate Representation (IR)

The OpenQASM parser has been encapsulated in its own library, which is now a
dedicated target in the CMake build system. Any use of
`qc::QuantumComputation::import...` needs to be replaced with the respective
`qasm3::Importer::load...` function.

Several parsers have been removed, including the `.real`, `.qc`, `.tfc`, and
`GRCS` parsers. The `.real` parser lives on as part of the [MQT SyReC] project.
All others have been removed without replacement.

The `Teleportation` gate has been removed from the IR. This was a placeholder
gate and was only used in a single method (in [MQT QMAP]), which is bound to be
removed as part of [MQT QMAP] `v3.0.0`.

[MQT QCEC], [MQT QMAP], and [MQT DDSIM] have been updated to use the new API,
which will be released in [MQT QCEC] `v3.0.0`, [MQT QMAP] `v3.0.0` and
[MQT DDSIM] `v2.0.0`.

### DD Package

The DD package has undergone some initial refactoring to streamline the
implementation and prepare it for future extensions. The `Config` template has
been removed in favor of a constructor that takes the configuration as a
parameter. Any existing code using `dd::Package<...>` needs to be updated to use
`dd::Package` or `dd::Package(numQubits, ...)` instead. The `MemoryManager` and
adjacent classes have been refactored to remove the template parameters. This
should not have user-visible effects, but it is a breaking change nonetheless.
Depending libraries may now also use the `mqt-core` Python package to interact
with the DD package.

[MQT QCEC] and [MQT DDSIM] have been updated to use the new API, which will be
released in [MQT QCEC] `v3.0.0` and [MQT DDSIM] `v2.0.0`.

### Neutral Atom Quantum Computing

The `NAComputation` class hierarchy has been refactored to use an MLIR-inspired
design. This will act as a foundation for future extensions and improvements.

[MQT QMAP] has been updated to use the new API, which will be released in
[MQT QMAP] `v3.0.0`.

### General

MQT Core has moved to the
[munich-quantum-toolkit](https://github.com/munich-quantum-toolkit) GitHub
organization under <https://github.com/munich-quantum-toolkit/core>. While most
links should be automatically redirected, please update any links in your code
to point to the new location. All links in the documentation have been updated
accordingly.

MQT Core now ships all its C++ libraries as shared libraries with the `mqt-core`
Python package. Depending packages can now solely rely on the Python package for
obtaining the C++ libraries. This is demonstrated in [MQT QCEC] `v3.0.0`,
[MQT QMAP] `v3.0.0` and [MQT DDSIM] `v2.0.0`, which will be released in the near
future.

MQT Core now requires CMake 3.24 or higher. Most modern operating systems should
have this version available in their package manager. Alternatively, CMake can
be conveniently installed from PyPI using the
[`cmake`](https://pypi.org/project/cmake/) package.

It also requires the `uv` library version 0.5.20 or higher.

<!-- Version links -->

[4.3.0]: https://github.com/munich-quantum-toolkit/core/compare/v4.2.1...v4.3.0
[4.2.1]: https://github.com/munich-quantum-toolkit/core/compare/v4.2.0...v4.2.1
[4.2.0]: https://github.com/munich-quantum-toolkit/core/compare/v4.1.1...v4.2.0
[4.1.0]: https://github.com/munich-quantum-toolkit/core/compare/v4.0.0...v4.1.0
[4.0.0]: https://github.com/munich-quantum-toolkit/core/compare/v3.10.0...v4.0.0
[3.10.0]: https://github.com/munich-quantum-toolkit/core/compare/v3.9.2...v3.10.0
[3.9.2]: https://github.com/munich-quantum-toolkit/core/compare/v3.9.1...v3.9.2
[3.9.1]: https://github.com/munich-quantum-toolkit/core/compare/v3.9.0...v3.9.1
[3.9.0]: https://github.com/munich-quantum-toolkit/core/compare/v3.8.0...v3.9.0
[3.8.0]: https://github.com/munich-quantum-toolkit/core/compare/v3.7.0...v3.8.0
[3.7.0]: https://github.com/munich-quantum-toolkit/core/compare/v3.6.0...v3.7.0
[3.6.0]: https://github.com/munich-quantum-toolkit/core/compare/v3.5.1...v3.6.0
[3.5.1]: https://github.com/munich-quantum-toolkit/core/compare/v3.5.0...v3.5.1
[3.5.0]: https://github.com/munich-quantum-toolkit/core/compare/v3.4.0...v3.5.0
[3.4.0]: https://github.com/munich-quantum-toolkit/core/compare/v3.3.0...v3.4.0
[3.3.0]: https://github.com/munich-quantum-toolkit/core/compare/v3.2.0...v3.3.0
[3.2.0]: https://github.com/munich-quantum-toolkit/core/compare/v3.1.0...v3.2.0
[3.1.0]: https://github.com/munich-quantum-toolkit/core/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/munich-quantum-toolkit/core/compare/v2.7.0...v3.0.0

<!-- Other links -->

[MQT DDSIM]: https://github.com/munich-quantum-toolkit/ddsim
[MQT QMAP]: https://github.com/munich-quantum-toolkit/qmap
[MQT QCEC]: https://github.com/munich-quantum-toolkit/qcec
[MQT SyReC]: https://github.com/munich-quantum-toolkit/syrec
[CMake presets]: https://cmake.org/cmake/help/latest/manual/cmake-presets.7.html
