---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
  output_stderr: remove
---

# PennyLane

Run a QNode on a QDMI device by passing the device to `@qp.qnode`. MQT Core
compiles the circuit for that device and returns the measurements in the wire
order you requested. The examples use PennyLane 2 and the local
{doc}`DDSIM simulator <ddsim_device>`.

## Install

For the PennyLane 2 beta, use CPython 3.12–3.14 without free threading. On
Python 3.11 or 3.15, the command below installs only MQT Core. See
[supported platforms and PennyLane Classic](#supported-platforms-and-pennylane-classic)
for other options.

```console
uv pip install "mqt-core[pennylane2]"
```

## Sample a Bell state

Select DDSIM by its device ID and give the QNode two wires. Set the number of
shots on the QNode.

```{code-cell} ipython3
import pennylane2 as qp

device = qp.device("mqt.ddsim.default", wires=2, seed=7)


@qp.qnode(device, shots=1000)
def bell_state():
    qp.Hadamard(0)
    qp.CNOT(wires=[0, 1])
    return qp.counts(wires=[0, 1])


bell_counts = bell_state()
print({str(key): int(value) for key, value in sorted(bell_counts.items())})
```

You should see roughly 500 shots each for `00` and `11`. To check the wire
order, replace the two gates with `qp.X(0)`. With `wires=[0, 1]`, every shot
gives `10`. Reversing the wires in `qp.counts` gives `01`.

## Compile a QNode with Catalyst

Use `@qp.qjit` on the same device to compile a QNode with Catalyst:

```{code-cell} ipython3
@qp.qjit
@qp.qnode(device, shots=1000)
def compiled_expectation(angle):
    qp.RY(angle, 0)
    qp.CNOT(wires=[0, 1])
    return qp.expval(qp.Z(0))


value = compiled_expectation(0.4)
print(f"Compiled expectation: {value}")
```

The example measures Z in the computational basis. For other bases, apply
[measurement transforms](#supported-gate-level-scope) before compilation.

## Supported platforms and PennyLane Classic

The following platforms support the PennyLane 2 integration.

| Platform                          | Ordinary QNodes | Catalyst (`@qp.qjit`) |
| --------------------------------- | --------------- | --------------------- |
| Linux (x86-64 or AArch64)         | Yes             | Yes                   |
| macOS 15 or newer (Apple silicon) | Yes             | Yes                   |
| Windows (x86-64)                  | Yes             | No                    |
| Windows (ARM64)                   | No              | No                    |

On Windows, use Windows Subsystem for Linux (WSL) to run compiled QNodes.
PennyLane 2 installs Catalyst 0.16.0b3 or newer on supported Linux and macOS
systems. MQT Core warns when loading a Catalyst minor version newer than 0.16.
An incompatible native interface can crash the process.

For PennyLane Classic on CPython 3.11.5–3.15, use `mqt-core[pennylane]` and
`import pennylane as qp`. To compile PennyLane Classic QNodes, use CPython
3.11.5–3.14 and install Catalyst 0.15 in a separate environment.

```console
uv pip install "mqt-core[pennylane,catalyst]" "pennylane-catalyst==0.15.*"
```

If both SDKs are installed, import the one you want before loading the MQT Core
plugin. Direct plugin imports default to PennyLane Classic. Restart Python to
switch SDKs.

## Configure DDSIM

The device gives every program its own random stream. Program `i` uses seed
`7 + i`, where `i` counts programs across all earlier executions of this device
instance. Each shot-vector copy of a preprocessed tape counts as one program.
Thus, one execution of five programs gives the same samples as several smaller
executions of the same programs in the same order, and repeated executions do
not restart the same random stream. Seeds wrap modulo $2^{32}$. Omit the seed or
pass `None` for fresh randomness. A generic QDMI device accepts the same option
when the provider supports seeded execution. Use `job_parameters` for a mapping
of `CustomJobParameter` members to provider-specific values.

DDSIM uses the number of declared wires as its session width. To expose two
wires on a simulator with spare capacity, pass `wires=2, num_qubits=12`. Omit
both to use the configured width. Set `max_workers=1` for serial sampling. See
[session width](ddsim_device.md#session-width).

## Choose another device

[Configure your provider](index.md#connect-to-a-provider) and set `device_id` to
the ID of a device that accepts gate-based circuits.

With PennyLane Classic or PennyLane 2, use `mqt.qdmi` to select the device by
ID. In the Bell example, replace the DDSIM device before defining the QNode. The
decorator binds the QNode to the device when you define it.

```python
device = qp.device("mqt.qdmi", device=device_id, wires=2)
```

The `mqt.qdmi` plugin creates a
{py:class}`~mqt.core.plugins.pennylane.device.QDMIDevice`. If your provider also
offers a PennyLane plugin, you can use its name for provider-specific options.

The device must describe its gates and topology, accept a
[supported executable format](../mlir/target_compilation.md#choose-a-format),
and return computational-basis samples or counts.

### Set session and job parameters

Pass [session settings](driver.md#set-session-parameters) when you create the
device. For example, allow up to 30 seconds for each request to the provider.

```python
settings = {"request_timeout_ms": 30_000}
device = qp.device("mqt.qdmi", device=device_id, wires=2, session_parameters=settings)
```

Use `job_parameters` for
[provider options](driver.md#custom-job-parameter-types) that apply to each job
submitted through this device.

### Retry failed jobs

Automatic retries are disabled (`max_retries=0`). To retry confirmed failed jobs
up to three times, set the option when creating the device:

```python
device = qp.device("mqt.ddsim.default", wires=2, max_retries=3)
```

Retries create additional executions and can incur charges. Successful jobs are
reused; errors that do not confirm job failure require
[explicit recovery](#recovering-results-after-a-failure).

### Collect jobs concurrently

A batch or gradient can span several jobs. Set `collection_threads` when
creating the device to
[collect their results concurrently](driver.md#concurrent-result-collection).
Threads may call the same custom measurement's `process_samples()` for different
shot partitions at the same time. Keep the default if it requires serial calls.

### Reuse an open device

Pass an open device to `qp.device("mqt.qdmi", device=device)` to keep its
session settings. See
[Reuse a device across SDKs](driver.md#reuse-a-device-across-sdks) for an
example.

## Run and track QNodes

Ordinary QNodes accept arbitrary PennyLane wire labels. Compiled QNodes require
contiguous integer labels starting at zero. Every execution requires finite
shots: set them on the QNode or override them with `qp.set_shots`. Devices do
not accept a `shots` argument or provide a default shot count.

Ordinary QNode execution groups tapes and shot partitions with the same program
format and shot count into native QDMI jobs. For devices that limit the size of
a list, see [multi-program jobs](driver.md#multi-program-jobs). All jobs are
submitted before waiting for results, which retain the input tape and
shot-partition order. `submitted_jobs` counts QDMI jobs.

Use `with qp.Tracker(device) as tracker:` to record accepted program executions
(`executions`), requested shots, batches, and the number of tapes in each batch
(`batch_len`). Shot-vector copies count as separate executions even when grouped
in one native job. The tracker receives one update per accepted job after
submission, including any jobs accepted before a submission error.

Keep the device alive while using compiled functions. They use its open QDMI
session and job parameters; saved executables cannot restore that session in
another process. Compiled calls are synchronous and do not use the Python
tracker. Catalyst's `async_qnodes=True` schedules separate QNodes without
combining them into one QDMI job. Concurrent calls require a provider that
supports them on the shared session; see the
[QDMI thread-safety requirements](driver.md#python-bindings). QDMI waits and
result retrieval release the Python GIL.

## Program conversion

PennyLane preprocesses ordinary QNode tapes by decomposing unsupported
operations, splitting incompatible measurements, changing measurement bases, and
expanding parameter broadcasts. MQT Core then synthesizes gates and routes the
circuits for the selected QDMI target. Programs need not use the provider's
native gate names or physical qubit placement. Invalid target metadata and
unsupported target configurations fail before submission; all programs in an
ordinary QNode batch are prepared before any jobs are submitted. The device
retains one target snapshot for its lifetime.

The compiler uses MQT Core's
[format preference](../mlir/target_compilation.md#choose-a-format). IQM targets
must provide physical site names and supported gate metadata. Terminal readout
follows ascending physical site IDs; the compiled result layout restores the
input circuit's output order. Results follow PennyLane's wire order regardless
of physical placement. If the provider returns only counts, samples are
reconstructed without temporal shot order. Terminal measurements of a compiled
circuit share one provider readout.

An ordinary QNode compiles the wires used by its tape, unless a measurement
requests all device wires. Wires that no operation touches have a known zero
value, so MQT Core supplies those values without device readout. A tape
containing only untouched wires needs no provider job. The compiler's result
mapping keeps the returned values in PennyLane wire order. See
[terminal readout](../mlir/target_compilation.md#terminal-readout-and-results).

Hardware parameter constraints come from the provider's QDMI operation metadata.
Both execution modes use the same compiler target, including fixed angles and
bounded parameters when the provider advertises them.

Catalyst compiles the host control flow ahead of time. MQT Core records and
compiles the quantum program at execution time using the current parameter
values. Include this device compilation cost when measuring repeated calls.

### Compiler options and compiled programs

To control compilation, pass {py:class}`~mqt.core.mlir.CompilationOptions` as
`compile_options` when you create the device. The options apply to every program
that the device compiles, in ordinary and Catalyst-compiled QNodes. For example,
a seed makes compiler randomness reproducible, and `enable_timing` writes an
MLIR pass timing report to standard error. The compiler seed is separate from
the DDSIM sampling `seed`:

```python
from mqt.core.mlir import CompilationOptions

device = qp.device(
    "mqt.ddsim.default",
    wires=2,
    compile_options=CompilationOptions(seed=11, enable_timing=True),
)
```

Ordinary QNodes compile preprocessed tapes in parallel. To inspect the programs
before submission, prepare a job from one tape or an iterable of tapes. Use
`trace_file` with a single tape only. A batch or stream of several tapes would
overwrite earlier traces.

```python
job = device.prepare(tapes)
for program in job.programs:
    record(program.program_format, program.payload, program.result_layout)
job.submit()
results = job.result()
```

Each shot copy sent to the device has one entry in `job.programs` and reserves
one simulator seed on a seeded device. Use those indices to select submissions
or inspect attempts. `job.result()` restores the tape order and includes results
computed locally, such as measurements of an untouched register.
Catalyst-compiled QNodes use the native runtime directly.

For a large iterable of preprocessed tapes, use
`device.submit_batches(tapes, batch_size=100)`. This bounds the number of tapes
before shot expansion. MQT Core probes the device using the first tape's shot
count when it has a single shot partition. Mixed counts and shot vectors can
still require multiple provider jobs. Each iteration returns a submitted
PennyLane job. MQT Core prepares at most one more batch while the device accepts
the current one. It submits the next batch only when you advance the iterator.
Keep the jobs as they arrive. A later error can leave earlier jobs running. See
[streaming submission](qdmi_backend.md#streaming-submission) for the failure and
ownership rules.

To inspect or transform a circuit without opening a device session, import a
preprocessed tape with {py:meth}`~mqt.core.mlir.QCProgram.from_pennylane`:

```{code-cell} ipython3
from pennylane2.core import QuantumScript

from mqt.core.mlir import QCProgram

tape = QuantumScript(
    [qp.Hadamard("a"), qp.CNOT(wires=["a", "b"])],
    [qp.sample(wires=["a", "b"])],
)
program = QCProgram.from_pennylane(tape, wires=["a", "b"])
print(program.to_openqasm3())
```

The importer accepts supported gates and measurement expressions. It appends
computational-basis outputs in the supplied wire order, filling untouched wires
with zeros. Use PennyLane's device preprocessing for decomposition, basis
changes, and deferred measurements. The resulting
{py:class}`~mqt.core.mlir.QCProgram` supports compiler transformations and
export; {py:func}`~mqt.core.mlir.compile_program` prepares it for a QDMI target.

## Supported gate-level scope

Supported gates include identity and Pauli gates; H, S, T, SX; RX, RY, RZ, phase
shift, global phase, and U gates; controlled Pauli, rotation, and phase gates;
Toffoli, SWAP, CSWAP, ISWAP, ECR; and Ising XX, YY, and ZZ rotations. Adjoints
and controls, including negative controls, are supported. PennyLane decomposes
higher-level operations, and MQT Core lowers the circuit to the target's
operations and topology.

Probabilities, counts, expectations, and variances are finite-shot estimates.
Ordinary QNodes support scalar products of observables, including sampled values
and variances. PennyLane splits incompatible observables into separate circuits
and applies the required measurement-basis changes. Pulse programming, arbitrary
Hermitian observables, and analytic execution are unsupported.

When a device reports forward branching for its selected program format,
ordinary QNodes can use measurement expressions to control gates. For example,
`qp.cond(qp.measure(0) + qp.measure(1) == 1, qp.CNOT)(wires=[2, 3])` applies a
CNOT if exactly one measurement returns one. MQT Core calls PennyLane's
processing function with symbolic measurement results. Consecutive gates that
share one predicate reuse its result. A direct measurement needs no tracing. Use
logical operators (`~`, `&`, `|`, `^`), integer arithmetic (`+`, `-`, `*`) and
comparisons. Intermediate integers must fit in signed 64 bits. Python control
flow, division and floating-point predicates are unsupported.

Tracing a 32-bit parity condition takes 31 XORs. Reusing an expression can
duplicate work inside PennyLane's processing function, so the importer bounds
the expanded expression at 16,384 nodes. The compiler checks whether the target
supports the condition, gates and placement. A measured wire also supplies its
final sample if no later operation touches it.

Use `mcm_method="deferred"` to request PennyLane's measurement deferral
explicitly. The device also uses deferral for targets without reported branching
and for conditions that combine multiple measurements on targets that require
register equality. It also defers unsupported conditional gates, measurement
resets, dynamic allocations and returned measurement values. Deferral may
require extra wires. Postselection, `one-shot` and `tree-traversal` execution
are unsupported.

Catalyst reads a measurement result immediately to decide which host code to
run. The QDMI runtime is still recording the circuit at that point. For native
feedback, use an ordinary QNode. Catalyst also rejects `mcm_method="deferred"`.
For a fixed circuit you can defer its measurements **before** tracing with
Catalyst. This uses coherent controls and may need spare wires. For example, to
sample the original two wires:

```python
def circuit():
    qp.H(0)
    qp.cond(qp.measure(0), qp.X)(1)
    return qp.sample(wires=[0, 1])


(deferred,), _ = qp.defer_measurements(qp.tape.make_qscript(circuit)())


@qp.qjit
@qp.qnode(qp.device("mqt.ddsim.default", wires=3), shots=32)
def sample():
    for op in deferred.operations:
        qp.apply(op)
    return qp.sample(wires=[0, 1])
```

Use `qp.allocate` as a context manager for temporary PennyLane wires. Release
them before terminal readout. Direct tape import and the Catalyst device reuse
released slots after resetting them. Ordinary QNodes can need additional wires
for deferred resets. Catalyst accepts single or batched allocations and partial
releases. Released IDs become invalid. For a captured Catalyst circuit with two
persistent wires and one temporary wire, use
`qp.device("mqt.ddsim.default", wires=2, num_qubits=3)`.

With Catalyst, `BasisState` accepts runtime bit arrays and reordered wire
subsets. It must precede every other operation; repeated preparation and resets
are unsupported. `QubitUnitary` accepts runtime matrices on at most two wires,
including controls, and supports adjoints and negative controls. Larger matrices
and general `StatePrep` require decomposition, which ordinary QNodes apply
automatically.

Ordinary QNodes support ECR, SX, U1, U2, and U3 directly. With PennyLane 2,
Catalyst captures the program and decomposes gates for the device by default.
With PennyLane Classic, use the default tape frontend. If you enable capture,
apply `qp.transforms.decompose` to the QNode with the operations from
`qp.devices.DeviceCapabilities.from_toml_file(device.config_filepath, "qjit")`
as the gate set.

Computational-basis samples, counts, probabilities, and expectations and
variances of Z products work directly under capture. Catalyst can warn about
missing measurement transforms even for these observables. To measure a sum in
different bases, split the observable and diagonalize each term.

```{code-cell} ipython3
@qp.qjit
@qp.transform(pass_name="diagonalize-final-measurements")
@qp.transform(pass_name="split-non-commuting")
@qp.qnode(device, shots=1000)
def captured_expectation(angle):
    qp.Hadamard(0)
    qp.S(0)
    qp.RY(angle, 1)
    return qp.expval(0.5 * qp.Y(0) + qp.Z(1))


value = captured_expectation(0.4)
```

For a variance, apply diagonalization alone. The legacy tape frontend
(`@qp.qjit(capture=False)`) applies measurement-basis changes automatically.

Both modes support parameter-shift gradients of expectations and probabilities.
Do not differentiate `qp.var` under capture. Catalyst 0.16.0b3 can return an
[incorrect gradient](https://github.com/PennyLaneAI/catalyst/issues/3598).
For a Pauli observable, compute the variance as one minus the squared
expectation and differentiate that expression instead.

Catalyst returns counts as arrays. For shot vectors, use `capture=False` and
return samples. The device does not provide native gradients. Parameter
broadcasting requires an explicit supported transform. Compiled counts and
probabilities allocate $2^{n}$ entries for $n$ measured wires; use samples for
large registers. A `qp.qjit(seed=...)` invocation uses Catalyst's random stream
and leaves the device's seed sequence available for other executions. Without a
Catalyst seed, compiled QNodes draw from the device's seed sequence. See
[Catalyst's limitations](https://docs.pennylane.ai/projects/catalyst/en/latest/dev/sharp_bits.html).

## Recovering results after a failure

For ordinary QNodes, the device keeps accepted jobs and successful results after
a failure. Compiled QNodes do not use this recovery or automatic retry
interface.

Retrieve the batch handle from `error.job` on a
{py:class}`~mqt.core.plugins.pennylane.exceptions.PennyLaneExecutionError`, or
from `device.last_job` after an interruption inside `device.execute()`. Each
`submit()` or `execute()` call clears this attribute until its batch is
prepared. QNode preprocessing happens before `execute()` and does not update it.

To recover a QNode's measurement values, save its executable tapes and
postprocessor **before execution**. For the Bell-state QNode above, use
PennyLane's
[`construct_batch`](https://docs.pennylane.ai/en/latest/code/api/pennylane2.workflow.construct_batch.html):

```{code-cell} ipython3
tapes, postprocess = qp.workflow.construct_batch(bell_state, level="device")()
job = device.submit(tapes)
# Accepted QDMI handles are available before waiting for results.
job_ids = [submission.handle.id for submission in job.submissions]
counts = postprocess(job.result())[0]
```

`submit()` accepts the same preprocessed tapes and execution configuration as
`execute()`, which submits and collects in one call. Job IDs identify provider
work; their availability does not guarantee retrieval after process termination.

If this execution stops, keep the same Python session. After resolving a
connection or result-read problem, recover the measurement values from the
retained jobs:

```{code-cell} ipython3
job = device.last_job
assert job is not None  # A batch was prepared by submit().
partial_results = job.collect()
counts = postprocess(job.result())[0]
```

`collect()` returns one result per entry in `job.programs`, with `None` for
missing results. It starts no new executions. Use `job.attempts(i)` for the
provider history of a flat input index and `job.read_errors` for decoding errors
from the last collection. A tape with multiple measurements retains their tuple;
a single measurement retains its scalar, array, or counts dictionary. Aggregate
readout computes wire marginals natively from provider histograms, falling back
to shots when histograms are unavailable. Mixed sample tapes and custom
measurements use ordered samples. If needed, use `job.submit()` for untouched
inputs or `job.resubmit([i])` to replace a failed or cancelled attempt, then
retrieve the result again. Successful results are reused. See
{py:class}`~mqt.core.plugins.pennylane.job.PennyLaneJob` for uncertain
submissions and explicit cancellation.

This workflow recovers forward measurements, including broadcasts and shot
vectors. It does not restore arbitrary QNode return containers or resume an
interrupted gradient or optimizer.

## API reference

- {py:class}`~mqt.core.plugins.pennylane.device.DDSIMDevice`
- {py:class}`~mqt.core.plugins.pennylane.device.QDMIDevice`
- {py:class}`~mqt.core.plugins.pennylane.job.PennyLaneJob`
