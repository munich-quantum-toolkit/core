# CUDA-Q

Use {py:func}`~mqt.core.plugins.cudaq.set_target` to select a QDMI device. You
can then sample your kernel with the usual `cudaq.sample` call.

## Install

Use Python 3.11.5–3.14 on Linux (x86-64 or AArch64) or macOS (Apple silicon).
The extra installs CUDA-Q 0.17 or later in the 0.x series. The Python example
works with the standard wheel.

```console
uv pip install "mqt-core[cudaq]"
```

## Sample a Bell state

Select the local {doc}`DDSIM simulator <ddsim_device>` and run the kernel 1,000
times.

```python
import cudaq
from mqt.core.plugins.cudaq import set_target


@cudaq.kernel
def bell():
    q = cudaq.qvector(2)
    h(q[0])
    x.ctrl(q[0], q[1])
    mz(q)


set_target("mqt.ddsim.default")
counts = cudaq.sample(bell, shots_count=1000)
print(dict(counts.items()))
```

You should see roughly 500 shots each for `00` and `11`. To see which bit
belongs to which qubit, replace the two gates with `x(q[0])`. Every shot now
gives `10`. CUDA-Q lists the measured qubits from left to right in allocation
order, even if you measure only some of them or reverse the `mz` calls.

## Choose another device

[Configure your provider](index.md#connect-to-a-provider) and choose a device
that accepts gate-based circuits. For example, set `device_id` to
`"amazon.braket.sv1"` for Amazon Braket, `"ibm.berlin"` for IBM Quantum, or
`"iqm.emerald"` for IQM Resonance.

Select the target before sampling. The kernel stays the same.

```python
set_target(device_id)
counts = cudaq.sample(bell, shots_count=1000)
print(dict(counts.items()))
```

### Set session and job parameters

With the standard CUDA-Q wheel, pass
[session settings](driver.md#set-session-parameters) to `set_target`. For
example, allow up to 30 seconds for each request to the provider.

```python
set_target(device_id, session_parameters={"request_timeout_ms": 30_000})
```

If CUDA-Q includes the [native QDMI target](#use-the-native-qdmi-target),
configure the session in the
[device manifest](configuration.md#device-definitions). Passing a nonempty
`session_parameters` dictionary raises a `ValueError` in that case.

With the standard wheel, you can also reuse an open device. For example, limit
each DDSIM job to one worker while keeping the same device session.

```python
from mqt.core import ddsim

device = ddsim.open_device(2)
set_target(device, job_parameters=ddsim.job_parameters(max_workers=1))
```

Set session parameters when you open the device. You can pass
[custom job parameters](driver.md#custom-job-parameter-types) with either an
open device or a device ID. The native target requires an ID and string values.
The string options `job_custom1` through `job_custom5` still work on both
targets. Use either those options or `job_parameters` in a single call.

By default, MQT Core selects a program format the device accepts. To request
OpenQASM 3, pass `program_format="qasm3"` to `set_target`.

## What happens when you call `cudaq.sample`?

With the standard CUDA-Q wheel, `set_target` registers a Python endpoint. CUDA-Q
specializes the kernel for the arguments you pass. MQT Core compiles the
resulting program for the device and submits it. The call waits for the job to
finish and returns aggregate counts.

Use a kernel that returns `None`. Measure each qubit at most once, after its
last gate or reset, or omit `mz` to sample all qubits. The Python endpoint does
not support feed-forward, `explicit_measurements=True`, or asynchronous
sampling. To inspect the program without submitting a job, see
[Compile a CUDA-Q kernel](../mlir/mqt_compiler_collection.md#compile-a-cuda-q-kernel).

## Use the native QDMI target

If CUDA-Q includes the native QDMI target, `set_target` selects it
automatically. You can also call
`cudaq.set_target("qdmi", device="mqt.ddsim.default")` directly. The native
target also supports observable estimation and asynchronous execution. Retrieve
asynchronous results in the process that submitted the job. You cannot reopen a
saved QDMI future.

For C++, select the device when you compile your kernel with `nvq++`.

```console
nvq++ --target qdmi --qdmi-device mqt.ddsim.default bell.cpp -o bell
./bell
```

See the
[native target build instructions and bell.cpp example](https://github.com/munich-quantum-toolkit/core/blob/main/mlir/lib/Runtime/CUDAQ/README.md).

## API reference

- {py:func}`~mqt.core.plugins.cudaq.set_target`
