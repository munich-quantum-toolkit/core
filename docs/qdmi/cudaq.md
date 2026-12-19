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

Install the provider package in the same Python environment as CUDA-Q and MQT
Core. The packages register their device manifests automatically. Use
`mqt.core.qdmi.builtin_driver.registered_device_ids()` to list the available IDs
before opening a device.

- **IQM Resonance.** Install `iqm-qdmi` and set `IQM_TOKEN` or
  `IQM_TOKENS_FILE`. Call `set_target("iqm.emerald")` for Emerald or
  `set_target("iqm.emerald.mock")` for its Resonance mock. The mock also
  requires authentication.
- **Amazon Braket.** Install `amazon-braket-qdmi` and select credentials through
  the AWS SDK credential chain. For a profile, set `AWS_PROFILE`. Call
  `set_target("amazon.braket.sv1")` for SV1 or select a registered QPU ID. Jobs
  also need access to an S3 result bucket. See the
  [Braket device configuration guide](https://amazon-braket-qdmi-device.readthedocs.io/stable/configuration.html)
  for credential and result destination settings.

By default, MQT Core selects a program format the device accepts. To request
OpenQASM 3, pass `program_format="qasm3"` to `set_target`. If your provider
defines custom job parameters, pass their values as strings using `job_custom1`
through `job_custom5`.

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
