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

To try another device, install its provider package and
[list the registered device IDs](driver.md#opening-configured-devices).
The ID tells MQT Core which device to open. The operations you can run and the
results you can request depend on the device.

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
  describes capability and calibration queries, job handling, Qiskit workflows,
  and Slurm integration for cloud and on-premise deployment. The
  [QDMI-on-IQM implementation](https://github.com/iqm-finland/QDMI-on-IQM)
  provides the corresponding device library.

These integrations share the QDMI boundary while retaining provider-specific
program formats, authentication, and scheduling constraints. See
{doc}`configuration` to register an external device library with MQT Core.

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
