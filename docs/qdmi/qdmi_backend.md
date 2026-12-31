---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
  output_stderr: remove
---

# Qiskit

{py:class}`~mqt.core.plugins.qiskit.backend.QDMIBackend` exposes a QDMI device
as a Qiskit {py:class}`~qiskit.providers.BackendV2`. Compile circuits for that
backend before calling
{py:meth}`~mqt.core.plugins.qiskit.backend.QDMIBackend.run`.

## Install

The extra installs Qiskit 2.5 or later in the 2.x series. To work with Qiskit
circuits without submitting a job, see {doc}`../mlir/qiskit`.

```console
uv pip install "mqt-core[qiskit]"
```

## Sample a Bell state

Use {py:class}`~mqt.core.plugins.qiskit.backend.DDSIMBackend` to run a two-qubit
circuit on the local {doc}`DDSIM simulator <ddsim_device>`. Compile the circuit
once, then submit it with the number of shots you want.

```{code-cell} ipython3
from qiskit import QuantumCircuit
from mqt.core.plugins.qiskit import DDSIMBackend

backend = DDSIMBackend(num_qubits=2, max_workers=1)
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()
native = backend.compile(qc)
job = backend.run(native, shots=1000, memory=True, seed_simulator=71)
result = job.result()
print(f"Bell counts: {result.get_counts()}")
```

You should see roughly 500 shots each for `00` and `11`. To check the bit order,
replace the two gates with `qc.x(0)`. Every shot now gives `01`. Here,
`measure_all()` maps qubit 0 to classical bit 0, which Qiskit displays on the
right.

## Configure DDSIM

`seed_simulator` accepts `None` for fresh randomness or an unsigned 32-bit
integer. `max_workers=0` selects automatic concurrency and `1` runs serially.
Set it on the backend or override it for a single `run`. Circuit `i` uses
`(seed_simulator + i) % 2**32`, including on retry. Each run starts again at
`seed_simulator`. Fixed seeds reproduce samples with the same program, build,
execution path, shot count, and worker configuration. Use `backend.sampler()`
and `backend.estimator()` for Qiskit V2 primitives.

Choose `num_qubits` to cover the circuit width. It limits target construction
and the idle qubits added by Qiskit for an explicit layout. Omitting it uses the
[configured width](ddsim_device.md#session-width), which defaults to 65,535.

Use `DDSIMBackend.from_device_id("mqt.ddsim.default")` to select DDSIM by ID. To
reuse an open DDSIM session, pass `DDSIMBackend(device=device)` and omit
`num_qubits`. The session fixes the width. In both cases, you can set
`max_workers` on each call to `backend.run`.

## Choose another device

[Configure your provider](index.md#connect-to-a-provider) and set `device_id` to
the ID of a device that accepts gate-based circuits.

Compile the original circuit for the new backend. Leave out the DDSIM sampling
seed unless the device supports it.

```python
from mqt.core.plugins.qiskit import QDMIBackend

backend = QDMIBackend.from_device_id(device_id)
native = backend.compile(qc)
job = backend.run(native, shots=1000)
print(job.result().get_counts())
```

### Set session and job parameters

Pass [session settings](driver.md#set-session-parameters) when you open the
backend. For example, allow up to 30 seconds for each request to the provider.

```python
settings = {"request_timeout_ms": 30_000}
backend = QDMIBackend.from_device_id(device_id, session_parameters=settings)
```

To [reuse an open session](driver.md#reuse-a-device-across-sdks), pass the
device to `QDMIBackend(device=device)`. The backend reports the open device's ID
as `backend.device_id`.

In either case, pass [job parameters](#device-specific-execution-options) to
`backend.run` when you submit the circuit.

### Discover backends

Use `QDMIProvider` to list the backends you can open without passing credentials
explicitly. Unlike listing registered IDs, this opens device sessions.

```{code-cell} ipython3
from mqt.core.plugins.qiskit import QDMIProvider

provider = QDMIProvider()
print([backend.name for backend in provider.backends()])
```

`provider.backends(name="DDSIM")` filters names. Open a known device directly
with `QDMIBackend.from_device_id`. For registry setup, see {doc}`configuration`.

### Authentication

`QDMIBackend.from_device_id` and `QDMIProvider.get_backend_by_device_id` accept
{py:class}`~mqt.core.typing.QDMISessionParameters`, including `base_url`,
`token`, and `auth_file`. The driver defines their meaning and precedence;
provider libraries may also use environment variables or credential stores.
Discovery opens fresh sessions without explicit authentication parameters.

## Inspect the backend target

Use `backend.target` to inspect the gates and placements available to Qiskit's
transpiler. Qubit indices are physical site IDs and can have gaps. Placement
requires a native single-qubit gate on the site. If the device supports
measurement, that site must also support readout. Qiskit reports durations and
coherence times in seconds when the device supplies a physical time unit.

The target gives distinct names to fixed-parameter variants. It represents
unrecognized fixed-arity operations as opaque gates. Control flow and classical
assignment follow the capabilities of the selected payload format. Query an
instruction with `backend.target.instruction_supported(...)`.

To check an already-placed circuit and prepare its payload and readout layout,
use {py:func}`~mqt.core.mlir.serialize_program` with
`target=backend.target_environment`. This reuses the backend's compiler target
and payload specification. Pass `target=backend.device` for a fresh snapshot.
Submit the resulting program with `backend.run`. Native circuits can use device
operations that Qiskit's transpiler cannot represent, including device-specific
gates with a variable number of operands.

Devices with computational resonators expose single-qubit gates and measurement
in the Qiskit target. Use `backend.run(backend.compile(qc))` for circuits with
two-qubit gates; MQT Core inserts the required MOVE operations. Qiskit
`transpile` and primitives with two-qubit gates are unsupported on these
devices. See
[resonator routing](../mlir/target_compilation.md).

## Run circuits

`run` expects gates and qubit placements that the device can execute. It checks
the circuit and submits it, so compile first with Qiskit's `transpile` or
`backend.compile`. Bind parameters before compilation when the device restricts
their values. Some services require a provider-specific backend.

All parameters must be bound before submission. `parameter_values` can bind
already-native parameterized circuits; it cannot make a non-native angle legal.
`shots` and `collection_threads` must be positive integers, `max_retries` a
nonnegative integer, and `memory` a boolean. The backend exposes
`seed_simulator` in `backend.options` when the device supports the QDMI seed
parameter. Passing `None` clears a seed configured with `set_options` for that
run.

On devices with reservation support, use
`backend.run(circuit, reservation_id=...)` or set a default with
`backend.set_options(reservation_id=...)`. The same reservation applies to all
parts of a batch and to retries.

Pass a list of circuits to submit a batch. Equal-format, equal-shot circuits use
a native program list when the device supports it. The backend validates the
whole batch before submission and returns results in input order. For devices
that limit the size of a list, see
[multi-program jobs](driver.md#multi-program-jobs).

### Optional retries

Retries are disabled by default. `max_retries=3` retries confirmed failed jobs
up to three times and can incur additional charges. Successful results are
reused. Use `backend.set_options(...)` to change defaults for subsequent runs
and primitives.

## Track jobs

`job.status()` returns Qiskit's job status. `job.result()` waits and returns
counts, optional shot memory, and the circuit's name and metadata. The adapter
checks widths, binary digits, and shot totals. When you request memory, it
derives counts from individual samples.

Sampling requires a positive shot count and at least one classical output bit
per program. To request a statevector with zero shots, use the
[DDSIM device](ddsim_device.md) directly.

For batches split across several jobs, set `collection_threads` to
[collect results concurrently](driver.md#concurrent-result-collection).

Results use Qiskit's classical-bit order (`clbits[0]` on the right), preserving
leading zeros and correlations across registers. When concatenating the
registers gives exactly `circuit.clbits`, spaces separate registers in counts
and memory. Otherwise, each shot is a single bit string with one position per
circuit bit. This includes loose bits and counts each shared bit once. Compiled
programs retain a
[result layout](../mlir/target_compilation.md#terminal-readout-and-results) that
maps measured site results to the input circuit's classical bits.

### Recovering a failed batch

```python
from mqt.core.plugins.qiskit import JobExecutionError, JobSubmissionError

try:
    job = backend.run([native, native], shots=64)
    result = job.result()
except (JobSubmissionError, JobExecutionError) as error:
    job = error.job
    partial_results = job.collect()
```

Explicit submission failures raise `JobSubmissionError`. A failure during
`result()`, including an automatic replacement or final result assembly, raises
`JobExecutionError`. Both exceptions retain the job. An assembly error applies
to the whole batch.

`job.submissions` lists each accepted job once. Each submission contains a
native `handle` and the original `inputs` in program order. Use
`job.attempts(i)` for the history of circuit `i`. Each attempt's `job_index`
identifies its submission when known. `collect()` returns the individual
experiment results in circuit order, with `None` for missing results.
`job.read_errors` holds decoding exceptions from the last collection.

After an interruption, `backend.last_job` retains the most recently prepared
batch. `collect()` reads accepted work without starting executions. A repeated
`result()` reuses successful results; `submit()` submits untouched inputs and
`resubmit([index])` replaces failed or cancelled attempts. Recovery currently
requires the same Python process. See
{py:class}`~mqt.core.plugins.qiskit.job.QDMIJob` for uncertain submissions and
cancellation.

## Use Qiskit primitives

Use `backend.sampler()` to collect individual shots and `backend.estimator()` to
estimate observables. The factories return
{py:class}`~mqt.core.plugins.qiskit.sampler.QDMISampler` and
{py:class}`~mqt.core.plugins.qiskit.estimator.QDMIEstimator`. Both support PUB
broadcasting. To compile for a primitive, request a Qiskit circuit with
`output=OutputFormat.QISKIT`. The default `backend.compile(qc)` produces a
serialized program for `backend.run`.

```{code-cell} ipython3
from qiskit.quantum_info import SparsePauliOp
from mqt.core.mlir import OutputFormat

circuit = backend.compile(qc, output=OutputFormat.QISKIT)
sampler = backend.sampler(default_shots=128)
samples = sampler.run([circuit]).result()[0]
print(f"Sample counts: {samples.data.meas.get_counts()}")

circuit = circuit.remove_final_measurements(inplace=False)
observable = SparsePauliOp("ZZ").apply_layout(circuit.layout)
estimator = backend.estimator(default_precision=0.1)
estimate = estimator.run([(circuit, observable)]).result()[0]
print(f"Sampled ZZ expectation: {estimate.data.evs}")
```

For the estimator, apply the circuit's layout to the observable so it acts on
the sites chosen during compilation.

You can also construct the sampler directly with the same options. Try measuring
a single set bit into two registers that share it. The bit occupies position 1
in `a` and position 0 in `b`.

```{code-cell} ipython3
from qiskit.circuit import ClassicalRegister, Clbit
from mqt.core.plugins.qiskit import QDMISampler

shared = QuantumCircuit(1)
shared.add_bits([Clbit() for _ in range(3)])
shared.add_register(ClassicalRegister(bits=shared.clbits[:2], name="a"))
shared.add_register(ClassicalRegister(bits=shared.clbits[1:], name="b"))
shared.x(0)
shared.measure(0, 1)
data = QDMISampler(backend, default_shots=4).run([shared]).result()[0].data
print(data.a.get_counts(), data.b.get_counts())
```

All four shots give `10` in `a` and `01` in `b`. Both registers read the same
shots in declaration order. Qiskit's generic `BackendSamplerV2` assumes
contiguous register slices. Use `backend.run(..., memory=True)` to read all bits
in circuit order, including loose bits.

By default, the estimator measures qubit-wise commuting Pauli terms together. It
reads only the bits it appends. Use `backend.estimator()` for shared, reordered,
or loose bits. Qiskit's generic `BackendEstimatorV2` can read the wrong bits
when the counts have no register separators.

The backend must support the basis rotations and measurements. Apply the
circuit's layout to logical observables after routing. Sampler requires QDMI
`SHOTS`; counts-only execution and sampled Estimator require `HIST_KEYS` /
`HIST_VALUES`. DDSIM supports both.

### Exact local expectations

{py:class}`~mqt.core.plugins.qiskit.estimator.DDEstimator` evaluates real sparse
Pauli sums with MQT Core's local DD engine. It imports each PUB once, then
prepares one state per parameter binding for all its broadcast observables
without materializing a dense state or observable matrix. This entry point does
not use a QDMI device; `backend.estimator()` remains the sampled estimator
above.

```{code-cell} ipython3
from mqt.core.plugins.qiskit import DDEstimator

exact = DDEstimator().run([(circuit, ["XX", "ZZ"])]).result()[0]
print(f"Exact XX and ZZ expectations: {exact.data.evs}")
```

Qiskit's PUB parameter ordering and observable/binding broadcasting apply. PUB
precision overrides run precision, which overrides `default_precision=0`. Every
finite nonnegative precision uses the same exact numerical calculation. Zero
`stds` means zero sampling uncertainty, not zero quantum variance or
floating-point error. Metadata records the requested precision and circuit
metadata without a shot count.

Eligible terminal measurements are deferred, so expectations describe the
uncollapsed state before readout. Resets, feedback and other nonterminal
measurements are rejected. For bound OpenQASM or existing compiler programs,
{py:func}`~mqt.core.mlir.expectation_values` exposes the same native calculation
with a sequence of mappings from Pauli strings to real coefficients. Labels span
all program wires; the rightmost character acts on wire zero.

## Compiled programs

The backend keeps one device environment and uses MQT Core's format selection.
`backend.compile(circuit)` returns a {py:class}`~mqt.core.mlir.CompiledProgram`.
Use `backend.run(backend.compile(circuit))` to compile and submit it. An
iterable returns an ordered list of programs. The lower-level
{py:func}`~mqt.core.mlir.compile_program` also accepts `target=backend`. Both
entry points apply provider preprocessing to bound Qiskit circuits when
compiling for execution.

`run()` also accepts native `QuantumCircuit` inputs. It serializes them with
{py:func}`~mqt.core.mlir.serialize_program` without synthesis or routing.
Serialization checks operations, parameter values, and placements against the
device snapshot, including operations on resonators that Qiskit cannot place. An
unsupported operation raises `UnsupportedOperationError`. For devices that
advertise `delay`, native Qiskit circuits can be serialized to QPY or OpenQASM 3
with constant delays in device clock ticks or SI time units. Bind the duration
before submission. Use `run()` directly to preserve an existing physical
schedule. `compile()` can also map a circuit that contains explicit delays.
Compiled programs retain their exact serialized program and result layout.
Programs from another environment are checked for compatibility before any job
in the batch is submitted.

Serialized programs, result layouts, and copied circuit headers survive retries
without reserialization. Persist all three for cross-process recovery; a remote
job ID alone cannot recover frontend outputs.

### Streaming submission

Use `backend.submit_batches` to submit the first results of compilation while
your application generates more circuits. Supply bound logical Qiskit circuits
or other inputs accepted by {py:func}`~mqt.core.mlir.compile_program`. For
example, an application that produces independent measurement circuits can
submit up to 100 at a time.

```python
jobs = []
for job in backend.submit_batches(circuits, batch_size=100, shots=100):
    jobs.append(job)
results = [job.result() for job in jobs]
```

`batch_size` bounds how many inputs MQT Core prepares together. It probes the
device with the selected format and shot count before compiling a group. For a
finite workload you can pass the total circuit count as the bound. Use a smaller
bound to start earlier on devices that accept the entire workload. More jobs can
incur additional fees.

Each SDK job retains its ordered compiled inputs in `job.programs`. The actual
payload can require further splitting into provider jobs. Simulator seeds
advance across group boundaries.

Generation and compilation can run one batch ahead of submission. Stopping
iteration leaves the next batch unsubmitted. Typed compiler inputs in that batch
may already have been consumed. Keep each job as it arrives so that a later
generator or compilation error leaves the accepted jobs accessible. A submission
error carries the affected job, including any accepted handles, on `error.job`
and `backend.last_job`. Check its attempts before retrying.

If every input must compile before any work starts, use
`backend.run(backend.compile(circuits))` instead.

## Device-specific execution options

For a generic `QDMIBackend`, including one returned by discovery, pass a slot
mapping with `backend.run(circuit, job_parameters=parameters)` or set the
default with `backend.set_options(job_parameters=parameters)`. The job keeps a
copy for retries. Provider backends expose named options such as
`DDSIMBackend(max_workers=1)` or `backend.run(circuit, max_workers=1)`.

Backend subclasses declare named defaults in `_job_options`. The backend passes
their effective values as keyword arguments to `_job_parameters` once per run. A
provider can use its direct submission helper here, as DDSIM does with
`_job_parameters = staticmethod(ddsim.job_parameters)`. The helper returns a
mapping keyed by `CustomJobParameter`. Invalid options raise
`CircuitValidationError` before submission. The backend handles `shots`,
`memory`, `seed_simulator`, `reservation_id`, `max_retries`, and
`collection_threads` itself.

`backend.set_options(...)` also sets defaults for the sampler and estimator.
Both use the backend's current `seed_simulator` unless you pass a seed to
`backend.sampler()` or `backend.estimator()`. Pass `seed_simulator=None` to
clear it. The sampler also accepts `run_options={...}`. A seed passed directly
to `backend.sampler()` takes precedence over one in `run_options`.

## API reference

- {py:class}`~mqt.core.plugins.qiskit.provider.QDMIProvider`
- {py:class}`~mqt.core.plugins.qiskit.backend.QDMIBackend`
- {py:class}`~mqt.core.plugins.qiskit.job.QDMIJob`
- {py:class}`~mqt.core.plugins.qiskit.sampler.QDMISampler`
- {py:class}`~mqt.core.plugins.qiskit.estimator.QDMIEstimator`
- {py:class}`~mqt.core.plugins.qiskit.estimator.DDEstimator`
- {py:mod}`~mqt.core.plugins.qiskit.exceptions`
