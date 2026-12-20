# QDMI in MQT Core

The
[Quantum Device Management Interface (QDMI)](https://munich-quantum-software-stack.github.io/QDMI/)
lets you query a device, submit a program, and retrieve the results. The device
can be a local simulator, a physical quantum computer, or a cloud service.

## SDK adapters

Already have a circuit, a QNode, or a kernel? You can run it on a QDMI device
from the SDK you use to write it. Each guide starts with the same experiment on
{doc}`DDSIM <ddsim_device>`, the simulator included in MQT Core. Prepare a Bell
state and measure both qubits. You can try it without an account or access to
hardware.

- {doc}`Qiskit <qdmi_backend>` — Compile a circuit for a backend, submit a job,
  or use the Sampler and Estimator primitives.
- {doc}`PennyLane <pennylane_device>` — Run a QNode with PennyLane 2 or
  PennyLane Classic and compile it with Catalyst on supported platforms.
- {doc}`CUDA-Q <cudaq>` — Sample a kernel with the Python wheel or use the
  native QDMI target from Python or C++.

If you already have an open QDMI device, you can
[reuse its session across SDKs](driver.md#reuse-a-device-across-sdks).

## Connect to a provider

You can install the provider package, MQT Core, and your SDK with a single
command. If you already have MQT Core and your SDK, install just the provider
package in the same Python environment.

| Provider                                                                  | Package                                                                                           | Example device ID                                                                                  | Guides                                                                                                                                                                                  |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Amazon Braket](https://amazon-braket-qdmi-device.readthedocs.io/latest/) | [`amazon-braket-qdmi`](https://amazon-braket-qdmi-device.readthedocs.io/latest/installation.html) | [`amazon.braket.sv1`](https://amazon-braket-qdmi-device.readthedocs.io/latest/device_catalog.html) | [Configuration](https://amazon-braket-qdmi-device.readthedocs.io/latest/configuration.html) · [Capabilities](https://amazon-braket-qdmi-device.readthedocs.io/latest/capabilities.html) |
| [IBM Quantum](https://ibm-qdmi-device.readthedocs.io/latest/)             | [`ibm-qdmi`](https://ibm-qdmi-device.readthedocs.io/latest/installation.html)                     | [`ibm.berlin`](https://ibm-qdmi-device.readthedocs.io/latest/device_catalog.html)                  | [Configuration](https://ibm-qdmi-device.readthedocs.io/latest/configuration.html) · [Capabilities](https://ibm-qdmi-device.readthedocs.io/latest/capabilities.html)                     |
| [IQM Resonance](https://iqm-finland.github.io/QDMI-on-IQM/)               | [`iqm-qdmi`](https://iqm-finland.github.io/QDMI-on-IQM/installation.html)                         | [`iqm.emerald.mock`](https://iqm-finland.github.io/QDMI-on-IQM/device_catalog.html)                | [Configuration](https://iqm-finland.github.io/QDMI-on-IQM/configuration.html) · [Capabilities](https://iqm-finland.github.io/QDMI-on-IQM/capabilities.html)                             |
| [Pasqal](https://pasqal-qdmi-device.readthedocs.io/latest/)               | [`pasqal-qdmi`](https://pasqal-qdmi-device.readthedocs.io/latest/installation.html)               | [`pasqal.emu-free`](https://pasqal-qdmi-device.readthedocs.io/latest/device_catalog.html)          | [Configuration](https://pasqal-qdmi-device.readthedocs.io/latest/authentication.html) · [Capabilities](https://pasqal-qdmi-device.readthedocs.io/latest/capabilities.html)              |

For gate-based circuits, set `provider` in your shell and run the command for
your SDK. Check the [SDK guides](#sdk-adapters) for supported platforms and
Python versions.

```sh
provider=amazon-braket-qdmi  # or ibm-qdmi or iqm-qdmi
```

| To use            | Run                                        |
| ----------------- | ------------------------------------------ |
| Qiskit            | `uv pip install "${provider}[qiskit]"`     |
| PennyLane 2       | `uv pip install "${provider}[pennylane2]"` |
| PennyLane Classic | `uv pip install "${provider}[pennylane]"`  |
| CUDA-Q            | `uv pip install "${provider}[cudaq]"`      |

For Pasqal, run `uv pip install "pasqal-qdmi[pulser]"`. This installs Pulser and
MQT Core together. Pasqal accepts pulse sequences. MQT Core cannot translate a
gate-based circuit into a Pulser sequence.

All four providers offer the `mqt-core` extra for direct access to the
[QDMI driver](driver.md). Set `provider` to the package name, including
`pasqal-qdmi` for Pasqal, and run `uv pip install "${provider}[mqt-core]"`.

Start a new Python session after installation. You can list the registered IDs
without contacting the providers. If an ID is missing, check the
[installed manifests](configuration.md#installed-device-manifests) in this
environment.

```python
from mqt.core.qdmi import builtin_driver

print(builtin_driver.registered_device_ids())
```

Before opening a device,
[configure access to your provider](configuration.md#provider-credentials). Your
account determines which devices you can use. Even a remote mock or emulator may
require credentials. Check the provider's pricing before submitting a job. See
[Run and recover a job](driver.md#run-and-recover-a-job) for the difference
between waiting for a result and submitting new work.

- **Gate-based circuits.** To run the Bell experiment on Amazon Braket, IBM
  Quantum, or IQM Resonance, choose a device in
  [Qiskit](qdmi_backend.md#choose-another-device),
  [PennyLane](pennylane_device.md#choose-another-device), or
  [CUDA-Q](cudaq.md#choose-another-device).
- **Pulse sequences.** Follow the
  [Pasqal usage guide](https://pasqal-qdmi-device.readthedocs.io/latest/usage.html)
  to build and submit a sequence.

## What QDMI standardizes

QDMI defines a C interface between software clients and device implementations.
Its [specification](https://munich-quantum-software-stack.github.io/QDMI/)
covers three parts of an interaction:

- **Sessions:** configure and initialize access to a device.
- **Queries:** inspect device properties, sites, supported operations, and
  available calibration data.
- **Jobs:** set a program and its parameters, submit it, check its status,
  cancel it when supported, and retrieve results.

## How MQT Core uses QDMI

| Layer                                        | Responsibility                                                                           |
| -------------------------------------------- | ---------------------------------------------------------------------------------------- |
| {doc}`Compiler <../mlir/target_compilation>` | Query a target's capabilities and compile a compatible program.                          |
| Native runtime                               | Keep device sessions open, submit compiled programs, and restore result order.           |
| {doc}`Driver and application APIs <driver>`  | Load device libraries and provide C++ and Python access to sessions, queries, and jobs.  |
| Device implementation                        | Translate QDMI calls into simulator operations or a provider's API.                      |

You can compile a program once and submit it several times. `compile_program`
prepares a `CompiledProgram` and `submit_program` sends it to a compatible
device. The {doc}`compilation and execution guide <../compilation/index>`
explains when to use each function. Try both steps with DDSIM in the
{doc}`hardware compilation tutorial <../tutorials/hardware_compilation>` or see
how to retrieve QIR output records in the {doc}`QIR guide <../qir/index>`.

## Work directly with QDMI

- Follow the {doc}`QDMI tutorial <../tutorials/qdmi_execution>` to inspect a
  device, reuse a compiled program, and relate shots, counts, and simulator
  states.
- Use the {doc}`driver <driver>` and {doc}`configuration <configuration>` guides
  to register a device library and open a session from Python or C++.
- Compile for a {doc}`superconducting device model <sc_device>` to see how
  topology, native operations, and calibration affect your circuit. These models
  do not execute programs.
- See {doc}`slurm` to coordinate hybrid workflows on a cluster.

## Further reading and device implementations

The
[QDMI specification and examples](https://munich-quantum-software-stack.github.io/QDMI/)
are the reference for implementing the interface. These case studies explain how
that interface maps to real services and hardware:

- **Amazon Braket:**
  [Standardizing Access to Heterogeneous Quantum Backends](https://arxiv.org/abs/2603.05138)
  treats the cloud service as one QDMI device, with backend selection and a job
  lifecycle covering authentication, submission, and result retrieval. It also
  discusses constraints imposed by the underlying service.
- **IQM systems:**
  [Practical HPCQC Integration with QDMI](https://arxiv.org/abs/2604.19869)
  describes capability and calibration queries, job handling, and Slurm
  integration for cloud and on-premise deployment.

To register your own device library with MQT Core, see {doc}`configuration`.

```{toctree}
:hidden:

Qiskit <qdmi_backend>
PennyLane <pennylane_device>
CUDA-Q <cudaq>
QDMI driver <driver>
Device configuration <configuration>
DDSIM simulator <ddsim_device>
Superconducting device models <sc_device>
Slurm integration <slurm>
```
