---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
---

# Quantum benchmarks

Use MQT Core's benchmarks to generate quantum programs and compare results
across backends. Most families provide a reference for evaluating results. To
evaluate a router, use a
[circuit with a known minimum SWAP count](#benchmark-qubit-routing).

Each benchmark family in the catalog describes an algorithm or circuit, such as
quantum phase estimation or a QFT adder. Choosing its parameters creates an
instance that you can compile and execute.

An instance provides both the program and a benchmark manifest: a JSON record of
the parameters, expected output, and any evaluation reference. Its stable case
ID identifies that benchmark configuration independently of the output format.
Generated programs return one classical register named `result`. Outcome strings
put the highest-index result bit on the left (big-endian order).

For an end-to-end device example, start with {doc}`getting_started`, which
factors 21 with Shor's algorithm. The
[repeat-until-success example](#repeat-until-success) below demonstrates an
adaptive retry loop and a phase-sensitive readout.

## Discover the catalog

List the available benchmark families with the command-line interface. For each
family, you can also request a JSON schema describing its parameters and allowed
values:

```{code-cell} ipython3
import json
import subprocess

catalog = subprocess.run(["mqt-core", "bench", "list"], check=True, capture_output=True, text=True)
print(json.dumps(json.loads(catalog.stdout), indent=2))
```

```{code-cell} ipython3
description = subprocess.run(["mqt-core", "bench", "describe", "qft"], check=True, capture_output=True, text=True)
print(json.dumps(json.loads(description.stdout), indent=2))
```

## Configure a typed instance

Python exposes each benchmark through a family-specific type. Parameterized
families also expose option types. The QFT input below is the uniform
superposition of multiples of two. Both circuit methods use the same logical
output and reference.

```{code-cell} ipython3
from mqt.core.bench import qft


benchmark = qft.QFT(
    qft.Options(
        qubits=3,
        period_exponent=1,
        method=qft.Method.SEMICLASSICAL,
    )
)
print("Method:", benchmark.options.method)
print("Output:", benchmark.output.name)
print("Width:", benchmark.output.width)
```

Each family validates its instance when it creates one and resolves omitted
options to their defaults. Fixed families need no options. The resulting object
describes the output and generates the program.

## Inspect the canonical instance specification and manifest

An **instance specification** is MQT Core's JSON input for selecting a benchmark
family and its parameters. It may omit documented defaults; the canonical form
shown below includes every resolved default. Reading a specification creates a
benchmark instance without generating or executing its program.

A **benchmark manifest** adds the output description, evaluation reference,
benchmark-definition version, and case ID. It describes the configuration, not
the generated program's filename, format, or bytes. Save it with the generated
program so you can identify the configuration and evaluate results later.
Benchmark manifests use a different schema and purpose from the
[device manifests](qdmi/driver.md) used for QDMI discovery.

```{code-cell} ipython3
import json


instance_specification = json.loads(benchmark.instance_specification_json)
manifest = json.loads(benchmark.manifest_json)
print("Instance specification:")
print(json.dumps(instance_specification, indent=2))
print("\nManifest summary:")
print(
    json.dumps(
        {
            "case_id": manifest["case_id"],
            "outputs": manifest["outputs"],
            "reference": manifest["reference"],
        },
        indent=2,
    )
)
```

## Query and evaluate the reference

For three output bits and period exponent one, QFT has two equal peaks.

```{code-cell} ipython3
probabilities = {
    outcome: benchmark.probability(outcome) for outcome in ("000", "100", "010")
}
assert probabilities == {"000": 0.5, "100": 0.5, "010": 0.0}
print(json.dumps(probabilities, indent=2))
```

```{code-cell} ipython3
evaluation = benchmark.evaluate({"000": 500, "100": 500})
print(
    json.dumps(
        {
            "total_variation_distance": evaluation.total_variation_distance,
            "squared_hellinger_fidelity": evaluation.squared_hellinger_fidelity,
            "success_probability": evaluation.success_probability,
        },
        indent=2,
    )
)
```

Total variation distance zero and squared Hellinger fidelity one identify an
exact distribution. Some benchmark families also report a success probability
for a distinguished success outcome.

The [VQE ansatz](#vqe-ansatz) leaves the choice of Hamiltonian to you. Its
manifest records `{"kind": "none"}` as the reference. The instance has no
`probability` or `evaluate` method, and `mqt-core bench evaluate` rejects the
manifest.

## Generate structured IR

Generation returns a {py:class}`~mqt.core.mlir.QCProgram`, the program type used
by the [MQT Compiler Collection](mlir/mqt_compiler_collection.md). The program
can enter the normal compiler pipeline.

```{code-cell} ipython3
program = benchmark.generate()
assert program.is_valid
structured_ir = program.ir
assert program.copy().to_qco().is_valid
print(structured_ir)
```

The [QAOA](#qaoa) and [VQE ansatz](#vqe-ansatz) benchmarks generate reusable
circuit templates. QC and binary `jeff` both preserve the named inputs. Bind the
angles before execution. Pass `copy=True` to
{py:meth}`~mqt.core.mlir.QCProgram.bind_parameters` to reuse the template for
other angles. The manifest and case ID identify the template. Record the bound
angles separately to reproduce a run.

For Qiskit export, convert the bound program to QCO and run
`func.func(quantum-loop-unroll)` with
{py:meth}`~mqt.core.mlir.QCOProgram.run_pass_pipeline` to resolve loop-indexed
qubits before calling {py:meth}`~mqt.core.mlir.QCOProgram.to_qiskit`.

### Arithmetic during execution

Some generated programs compute rotation angles while they run. This keeps large
arithmetic circuits compact, but contributes to execution time as well as
compilation time.

QPE keeps phase residues as exact unsigned integers and converts them to `f64`
angles after modular reduction. Constant QFT addition and modular multiplication
consume bits from least to most significant using
$\theta \gets \theta/2 \pm \pi b$, with angles in $[-2\pi, 2\pi]$. Constant
addition stores the input bits; Shor stores modular powers and their inverses.
Iterative QPE, semiclassical QFT, and Shor carry one measurement correction:
$c \gets c/2 \pm \pi b/2$. The correction stays in $[-\pi, \pi]$ and needs
constant work per measurement. Measure compilation and sampling costs separately
when comparing these programs.

## Run the command-line workflow

The CLI writes the program first and its manifest last. A manifest is therefore
the completion marker. Existing output files always cause an error.

```{code-cell} ipython3
:tags: [hide-input]

import tempfile
from pathlib import Path


temporary = tempfile.TemporaryDirectory()
root = Path(temporary.name)
instance_specification_path = root / "instance-specification.json"
counts_path = root / "counts.json"
output_directory = root / "generated"
```

```{code-cell} ipython3
:tags: [remove-output]

instance_specification_path.write_text(
    benchmark.instance_specification_json, encoding="utf-8"
)
```

```{code-cell} ipython3
generation = subprocess.run(
    ["mqt-core", "bench", "generate", "--instance-specification", str(instance_specification_path),
     "--format", "qc", "--output", str(output_directory)],
    check=True, capture_output=True, text=True,
)
generated = json.loads(generation.stdout)
print("Generated", generated["benchmark"], "as", generated["format"])
```

```{code-cell} ipython3
manifest_path = next(output_directory.glob("*.manifest.json"))
program_path = next(output_directory.glob("*.qc.mlir"))
print("Program:", program_path.name)
print("Manifest:", manifest_path.name)
```

Compile the generated program for DDSIM, then simulate its Adaptive QIR program.
Simulation prints counts JSON that the evaluator accepts directly.

```{code-cell} ipython3
compiled_path = root / "circuit.bc"
subprocess.run(
    ["mqt-core", "compile", str(program_path),
     "--qdmi-device=mqt.ddsim.default", "-o", str(compiled_path)],
    check=True, capture_output=True, text=True,
)
simulation = subprocess.run(
    ["mqt-core", "simulate", str(compiled_path), "--shots", "1024", "--seed", "42"],
    check=True, capture_output=True, text=True,
)
counts_path.write_text(simulation.stdout, encoding="utf-8")
print(simulation.stdout)
```

```{code-cell} ipython3
evaluation_result = subprocess.run(
    ["mqt-core", "bench", "evaluate", "--manifest", str(manifest_path), "--counts", str(counts_path)],
    check=True, capture_output=True, text=True,
)
metrics = json.loads(evaluation_result.stdout)["metrics"]
assert metrics["total_variation_distance"] < 0.1
print(json.dumps(metrics, indent=2))
```

```{code-cell} ipython3
:tags: [remove-cell]

temporary.cleanup()
```

Use `--format jeff` instead of `--format qc` to write a binary `jeff` program.
The output format changes the file name, but not the semantic case ID.

## C++ API

A source installation provides the `MQT::CoreBench` target with typed
parameters, references, evaluation, instances, instance specifications, and
manifests. Use `create` to construct validated instances. Fallible operations
return `llvm::Expected<T>`. Native `probability` and `cutSize` queries require
binary outcomes of `output().width` bits. Python queries and count evaluation
validate their inputs. Evaluation results include the total `shots` used.

```cpp
#include "bench/Grover.hpp"

#include "llvm/Support/Error.h"

#include <cassert>

int main() {
  const auto benchmark =
      llvm::cantFail(mqt::bench::Grover::create({.markedBitstring = "101"}));
  const auto evaluation = llvm::cantFail(benchmark.evaluate({{"101", 1000}}));
  assert(evaluation.successProbability == 1.0);
}
```

```cmake
find_package(mqt-core CONFIG REQUIRED COMPONENTS Development)
target_link_libraries(my-benchmark PRIVATE MQT::CoreBench)
```

The source build also provides `MQT::CoreBenchGenerate`. It exposes typed
`mqt::bench::generate(...)` overloads from `mqt/bench/Generate.h` and returns a
`llvm::FailureOr<mlir::QCProgram>`. This target is only available in source
builds.

## Add a benchmark

Adding a family requires five extension points:

1. Add one `(TYPE, STEM, ID, DEFINITION_VERSION)` row to
   `include/mqt-core/bench/BenchmarkFamilies.inc`. Include the family header and
   add its type to `BenchmarkInstance` in `include/mqt-core/bench/JSON.hpp`.
2. Define the instance and its options under `include/mqt-core/bench/` and
   `src/bench/`. For flat options, list the parameters in `FIELDS`. This table
   supplies the JSON parser, serializer, schema, and Python options. Call
   `validateFields` in `create()` before checking constraints across fields.
   Define the reference in `src/bench/JSON.cpp`. If the family provides
   `probability()`, `BenchmarkBase` supplies the default evaluation.
3. Implement the structured emitter under `mlir/bench/` and add its source to
   the program library. The catalog supplies the emitter declaration and the
   typed `generate(...)` overload. JSON inputs use the same overload.
4. Define the Python submodule and its types under `bindings/bench/`. Name the
   registration function after the C++ type, as in `registerBV`, and return the
   bound benchmark class. Use `registerOptions` for flat options and
   `registerBenchmarkAPI` for construction, properties, and any analytical
   distribution. The catalog attaches generation and JSON methods.
5. Test validation, circuit behavior, any reference, `jeff` conversion, and the
   Python bindings.

## Reproducibility

Instance specifications reject unknown fields and invalid values. The case ID
does not depend on a path or output format. Parsing a manifest checks its
resolved parameters, logical output, reference, definition version, and case ID.
JSON APIs use the C numeric locale (`LC_NUMERIC=C`). Normalize backend results
to the manifest's big-endian `result` order before evaluation.

## Benchmark qubit routing

Use {py:class}`~mqt.core.bench.routing.Routing` to test placement and routing on
a hardware-efficient ansatz. Each layer of single-qubit rotations alternates
with disjoint native entanglers. A random permutation hides the initial layout.
The instance has a reference route instead of a sampled output, so it lives
outside the measured benchmark catalog.

Choose a device with a common single-qubit synthesis basis and an entangler on
every edge of its placement graph. MQT Core uses the same site selection as
target compilation, including readout and calibration restrictions. Keep the
reference separate and give the compiler only the program and target.

```{code-cell} ipython3
import numpy as np
from qiskit.quantum_info import Operator

from mqt.core.bench.routing import Routing
from mqt.core.mlir import (
    CompilationOptions, CompilerTarget, MappingOptions, PayloadFormat,
    PayloadSpecification, TargetEnvironment,
)

graph = CompilerTarget.Connectivity(
    [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5), (1, 4)]
)
target = CompilerTarget(
    6,
    connectivity=graph,
    native_operations=CompilerTarget.NativeOperations([
        CompilerTarget.OperationCapability("u", 1, 3),
        CompilerTarget.OperationCapability("cx", 2, 0),
        CompilerTarget.OperationCapability("gphase", 0, 1),
    ]),
)
case = Routing(target, depth=16, seed=6, swaps=2)
print(case.initial_layout, case.swaps)
```

The reference minimizes **inserted adjacent SWAPs** with free initial and final
layouts. It preserves all gates and their order on each wire. Entry
`initial_layout[i]` gives the site ID of program qubit `i`. For each triple
`(n, a, b)` in `swaps`, exchange the contents of sites `a` and `b` after `n`
source gates. Other routes can attain the same minimum.

- With `swaps=0` (the default), a dependency chain spans all layers, as in
  [QUEKO](https://arxiv.org/abs/2002.09783). The reference also attains the
  minimum depth when every gate takes one time step.
- For a positive cost, the placement graph must have at least three sites and no
  triangles. Following the idea of ordered sections in
  [QUBIKOS](https://arxiv.org/abs/2502.08839), each six-layer section contains
  interactions AB, BC, AC in that order. No fixed layout fits all three on the
  graph. Placing A, B, C along a path and exchanging A and B before AC suffices.
  Consecutive sections share a wire between the last and first interactions, so
  one exchange cannot serve two sections. Only the SWAP count is certified.

### Check the compiled circuit

Compare mapping settings on identical inputs. Before native lowering, count
insertions and the extra layers over the source depth. Use the same graph with
unrestricted gates only to export the intermediate SWAPs. Independently compile
a fresh copy for the device and measure the native two-qubit count, two-qubit
depth and total depth. Here CX is the only native two-qubit gate.

```{code-cell} ipython3
payload = PayloadSpecification(PayloadFormat("openqasm", "3.1"))
env = TargetEnvironment(target, payload)
intermediate = CompilerTarget(
    6, connectivity=graph,
    native_operations=CompilerTarget.NativeOperations.unrestricted(),
)
reference = Operator(case.generate().to_qiskit()).data
print("Minimum SWAP count", len(case.swaps))
rows = ["Trials  SWAPs  Extra layers  CX  Two-qubit depth  Total depth"]
for trials, iterations in [(1, 1), (8, 2)]:
    mapping = MappingOptions(trials=trials, iterations=iterations)
    options = CompilationOptions(seed=7, mapping=mapping)
    routed = case.generate().to_qco()
    routed.run_pass_pipeline(
        "mqt-target-prepare", target_environment=env, options=options
    )
    routed.run_pass_pipeline(
        f"place-and-route{{ntrials={trials} niterations={iterations}}}",
        options=options, preserve_layout=True,
    )
    mapped = routed.to_qiskit(target=intermediate)
    inserted = mapped.count_ops().get("swap", 0)
    extra = mapped.depth() - case.depth

    full = case.generate().to_qco()
    full.compile_for_target(env, options=options)
    circuit = full.to_qiskit(target=target)
    for result in (mapped, circuit):
        actual = Operator.from_circuit(result).data
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-10)
    depth_2q = circuit.depth(filter_function=lambda gate: len(gate.qubits) == 2)
    rows.append(
        f"{trials:6} {inserted:6} {extra:13} {circuit.count_ops()['cx']:3}"
        f" {depth_2q:16} {circuit.depth():12}"
    )
print(*rows, sep="\n")
```

Synthesis can absorb exchanges and change the interactions. Fewer inserted SWAPs
can therefore coincide with more CX gates. Check the same settings on your
application before choosing one. For a small case with a separate native bound,
set `depth=2` and `swaps=0` on this target. Each disjoint CX can entangle its
pair on a suitable product input. Any equivalent unitary must touch those qubits
with at least one two-qubit gate per pair, even with a free output permutation.
The source attains that count.

For replay, save the target, depth, seed and requested SWAP count with the MQT
Core version. Save the source program and reference route separately for
comparisons across versions.

## Benchmark families

### Deutsch–Jozsa

The `dj` benchmark uses an affine Boolean oracle
$f(x)=(a\cdot x)\bmod 2 \oplus b$. Set `mask` to a binary string $a$ of
1–1,000,000 bits and `offset` to the Boolean $b$ (default `False`). An all-zero
mask gives a constant oracle. Any other mask gives a balanced oracle that
computes the parity of the selected input bits, optionally inverted. The circuit
uses one extra qubit for the oracle. The measured input register always returns
the mask in an ideal run.

```{code-cell} ipython3
from mqt.core.bench import dj

balanced = dj.DJ(dj.Options(mask="110"))
counts = {"110": 90, "000": 10}
print(f"Fraction of shots returning the mask: {balanced.evaluate(counts).success_probability:.0%}")
```

### Fan-out

The `fan-out` family implements the Hamming-weight rotation in Figure 5 of
[Høyer and Špalek](https://arxiv.org/html/quant-ph/0208043), with a fixed phase
of $\pi/2$. It prepares uniform control qubits and a target in $|+\rangle$.
{term}`Quantum fan-out <quantum fan-out>` distributes the controlled phase gates
over the target and clean ancillas. Uncomputing the fan-out restores all
ancillas to zero. A final Hadamard on the target makes the phase observable.

Set `controls` to $n\in[1, 1073]$. The circuit uses $2n$ qubits and returns the
control string $x$ followed by the target bit. For Hamming weight $w=|x|$,

```{math}
P(x,0)=2^{-n}\cos^2(\pi w/4),\qquad
P(x,1)=2^{-n}\sin^2(\pi w/4).
```

The width limit keeps every nonzero reference probability representable as a
double. The circuit uses linear space and gate count; its structured loops do
not enumerate input bitstrings. Fan-out is decomposed into CNOT gates, so the
paper's constant-depth bound for an unbounded fan-out primitive does not apply
to the generated circuit.

With $S$ shots, empirical TVD is at least $\max(0,1-S/2^n)$, even for ideal
execution. Large widths are useful for generation and compilation workloads;
keep $n$ small for sampled-distribution comparisons. For example, 30 controls
and 16,384 shots give TVD of at least 0.9999847.

```{code-cell} ipython3
from mqt.core.bench import fan_out

benchmark = fan_out.FanOut(fan_out.Options(controls=3))
assert benchmark.output.width == 4
assert benchmark.probability("0000") == 0.125
assert benchmark.probability("0011") == 0.0625
assert benchmark.generate().is_valid
```

### GHZ state preparation

The `ghz` family prepares an equal superposition of the all-zero and all-one
states. Choose `linear` for a chain of CNOTs or `star` to connect the first
qubit directly to all remaining qubits.

The `measurement_based` option uses only nearest-neighbor gates on a line. Each
interior odd qubit records whether its two even neighbors differ. The circuit
measures these parities and uses their running XOR to align each even qubit with
qubit zero. It then entangles each odd qubit with its left neighbor. Only the
final measurements contribute to the score.

In the Z basis, the all-zero and all-one strings each have probability one half.
In the X basis, the outcomes are uniform over strings with even parity.

```{code-cell} ipython3
from mqt.core.bench import ghz
from mqt.core.mlir import sample

state = ghz.GHZ(ghz.Options(qubits=5, topology=ghz.Topology.MEASUREMENT_BASED))
print(sample(state.generate(), shots=1024, seed=17))
```

### Grover search with weak measurement

The `grover-weak-measurement` family implements the weakly measured Grover
search from [Andrés-Martínez and Heunen](https://arxiv.org/html/2009.08832v4).
It prepares the uniform state and applies one Grover iteration before each
$\kappa$-measurement. The search register controls a probe rotation
$R_y(2\arcsin(\sqrt{\kappa}))$ on the marked basis state. The probe starts in
$|0\rangle$. A measurement of $0$ leaves it ready for the next iteration. A
measurement of $1$ ends the loop with the search register in the marked state.

For $n$ search qubits, the default measurement strength is

```{math}
\kappa=2^{-n/2}.
```

The big-endian marked bitstring has 2–2044 bits; at this limit, the default
strength remains a normal double. The benchmark accepts $0<\kappa\leq 2^{-n/2}$,
the range in which the paper proves the Grover step robust to the measurements.
A smaller value disturbs the search state less but makes each successful probe
outcome less likely. The analytic reference scores the marked search state after
the loop terminates; it does not score the number of iterations.

```{code-cell} ipython3
import math

from mqt.core import mlir
from mqt.core.bench import grover_weak_measurement

benchmark = grover_weak_measurement.Grover(
    grover_weak_measurement.Options(marked_bitstring="101")
)
assert math.isclose(benchmark.options.measurement_strength, 2 ** (-3 / 2))
assert mlir.sample(benchmark.generate(), shots=128, seed=17) == {"101": 128}
```

### Logical state preparation

The `logical-state-preparation` family prepares logical zero in the
[planar surface code](https://arxiv.org/abs/quant-ph/0110143). Set `distance` to
an integer $d$ of at least two. The circuit uses $d^2+(d-1)^2$ data qubits and
$d(d-1)$ ancillas. The data register size must fit a signed 64-bit circuit
dimension and, for `jeff` export, a signed 32-bit loop bound.

All data qubits start in $|0\rangle$. Each ancilla measures an $X$ site
stabilizer. A $-1$ outcome marks a defect. Starting at the topmost defect in
each column, the circuit applies $Z$ to the edge below each site whenever the
running defect count is odd. This pairs defects or connects them to the bottom
rough boundary. The circuit assumes ideal measurements. A single round does not
protect against faulty syndrome measurements.

The circuit decodes the state to check all $X$ site stabilizers, all $Z$
plaquette stabilizers, and logical $Z$. The one-bit `result` is `0` if all
checks give $+1$, as they do in ideal execution.

```{code-cell} ipython3
from mqt.core.bench import logical_state_preparation
from mqt.core.mlir import sample

preparation = logical_state_preparation.LogicalStatePreparation(
    logical_state_preparation.Options(distance=3)
)
counts = sample(preparation.generate(), shots=128, seed=17)
assert counts == {"0": 128}
print(counts)
```

### Magic-state distillation

The `magic-state-distillation` family implements concatenated 15-to-1
distillation with the five-qubit circuit in
[Litinski, Figure 3](https://arxiv.org/html/1905.06903v3#S0.F3).
Each block starts in $|+\rangle^{\otimes 5}$ and applies the figure's 15 Pauli
rotations $P_{\pi/8}=e^{-i\pi P/8}$ in order. It measures the last four qubits
in the X basis and accepts only when all four outcomes are $+1$. The first qubit
retains $T^\dagger|+\rangle$ in the ideal case, which is Clifford-equivalent to
$T|+\rangle$.

Set `levels` to a positive integer (default 1). The first level uses ideal
rotations; higher levels consume lower-level output states through Clifford
gates and measurement feedback. Each level resets and reuses five qubits. The
circuit uses `5 * levels` qubits. Each shot executes `15**levels` leaf
rotations. The qubit count must fit signed 64-bit circuit dimensions.
Generation, compilation and execution remain subject to available resources and
backend limits. Inlining function calls can expand the circuit exponentially.

The two-bit `result` reports any rejected block in bit 1 and a failed root-state
check in bit 0. The root check applies $T$ then $H$ before measurement. Ideal
execution returns `00`. All blocks execute once, regardless of rejection. The
benchmark models ideal logical circuits without input noise, physical error
correction, or retries.

#### Sample the five-qubit circuit directly

This example samples the deterministic ideal output with 16 shots.

```{code-cell} ipython3
from mqt.core.bench import magic_state_distillation
from mqt.core.mlir import sample

distillation = magic_state_distillation.MagicStateDistillation()
direct_counts = sample(distillation.generate(), shots=16, seed=17)
assert direct_counts == {"00": 16}
print(direct_counts)
```

For device execution, see {doc}`qdmi/ddsim_device`.

### Measurement-based quantum computation

The `mbqc` family rotates one logical qubit by measuring a linear cluster of $n$
qubits. Set `qubits` to at least five. The first four measurements implement the
rotation described by
[Raussendorf, Browne, and Briegel](https://arxiv.org/abs/quant-ph/0301052).
Each additional cluster qubit adds one adaptive measurement that implements
$H R_Z(\pi/4)$, following the
[quantum wire construction](https://arxiv.org/abs/1605.08053).
The target rotation is

```{math}
U_n = \bigl(H R_Z(\pi/4)\bigr)^{n-5} R_X(\zeta) R_Z(\eta) R_X(\xi),
\qquad (\xi,\eta,\zeta)=(\pi/4,\pi/3,\pi/6).
```

The first qubit starts in $|+i\rangle=(|0\rangle+i|1\rangle)/\sqrt{2}$ and the
others in $|+\rangle$. A CZ gate entangles each neighboring pair. The circuit
measures the first $n-1$ qubits in order in the basis
$(|0\rangle\pm e^{i\varphi}|1\rangle)/\sqrt{2}$, where the plus sign gives
outcome zero. For outcomes $s_1,\ldots,s_4$, the first four angles are

```{math}
\varphi_1=0,\quad
\varphi_2=-(-1)^{s_1}\xi,\quad
\varphi_3=-(-1)^{s_2}\eta,\quad
\varphi_4=-(-1)^{s_1\oplus s_3}\zeta.
```

After these measurements, two bits track the pending Pauli corrections,
$x=s_2\oplus s_4$ and $z=s_1\oplus s_3$. Each additional measurement uses the
current $x$ to choose its angle and the outcome $s$ to update both bits.

```{math}
\varphi=-(-1)^x\pi/4,\qquad (x,z)\leftarrow(z\oplus s,x).
```

On the last qubit, the circuit applies $X$ if $x=1$ and then $Z$ if $z=1$. To
check the corrected state $U_n|+i\rangle$, it undoes the rotation and measures
in the Y basis. Only this last measurement contributes to the one-bit `result`.
Ideal execution returns `0` for every combination of earlier outcomes.

The qubit count must fit a signed 64-bit circuit dimension. For `jeff` export,
it must fit a signed 32-bit loop bound.

```{code-cell} ipython3
from mqt.core.bench import mbqc
from mqt.core.mlir import sample

rotation = mbqc.MBQC(mbqc.Options(qubits=8))
counts = sample(rotation.generate(), shots=128, seed=17)
assert counts == {"0": 128}
print(counts)
```

### Modular multiplier

The `modular-multiplier` family uses the controlled modular arithmetic circuit
from Figures 5 and 6 of
[Beauregard's circuit for Shor's algorithm](https://arxiv.org/abs/quant-ph/0205095).
It computes `control || multiplicand || product`, where

```{math}
\mathtt{product} = \mathtt{control} \cdot \mathtt{multiplier} \cdot
\mathtt{multiplicand} \bmod \mathtt{modulus}.
```

The product register starts at zero and retains its leading overflow bit; a work
qubit must return to zero. This is an out-of-place multiplier.

The classical `multiplier` and canonical `modulus` are equal-width binary
strings with $0 < \mathtt{multiplier} < \mathtt{modulus}$. The required
`multiplicand` has the same width and accepts `0`, `1`, and `+`, as in the QFT
adder. A `+` prepares an independent $|+\rangle$ qubit. The `control` accepts
`"0"`, `"1"`, or `"+"`, and defaults to `"1"`. Widths range from 2 to 63 bits.

```python
from mqt.core.bench import modular_multiplier

benchmark = modular_multiplier.ModularMultiplier(
    modular_multiplier.Options(multiplier="011", modulus="101", multiplicand="111")
)
assert benchmark.expected_result == "11110001"  # control=1, input=7, product=1
assert benchmark.evaluate({"11110001": 100}).success_probability == 1.0
```

For computational-basis inputs, `expected_result` gives the unique correct
output. TVD and success probability then compare the samples with that outcome,
regardless of the circuit width.

For superposed inputs, `expected_result` is `None`. The reference assigns
probability $2^{-k}$ to each allowed input and its correct product, where $k$ is
the number of `+` input bits, including the control. `success_probability` is
the shot-weighted fraction matching both the configured inputs and the
arithmetic relation. With $S$ shots, empirical TVD is at least
$\max(0,1-S/2^k)$, even for ideal execution. Keep $k$ small for sampling-based
distribution checks at large widths.

These scores check the arithmetic relation in the measured basis. They cannot
detect arbitrary relative-phase errors or certify the circuit's action on every
possible input.

### Quantum amplitude estimation

The `qae` family has three methods for estimating the probability of measuring a
good state. Give `qae.Problem` the distinct good bitstrings and their total
probability. Each bitstring has the same width, from 1 through 1023 bits. At
least one state must remain outside the good set. Preparation is uniform within
each group. In a JSON instance specification, set exactly one of `precision` for
canonical QAE, `round_index` for maximum-likelihood QAE, or `iterations` for an
iterative circuit.

[Canonical QAE](https://arxiv.org/abs/quant-ph/0005055) uses one extra qubit per
phase bit. Its evaluation combines counts for opposite phases and returns the
probability estimate alongside the distribution scores.

```{code-cell} ipython3
from mqt.core.bench import qae
from mqt.core.mlir import sample

problem = qae.Problem(good_states=["01", "10"], amplitude=0.6)
benchmark = qae.QAE(qae.Options(problem=problem, method=qae.Canonical(precision=4)))
counts = sample(benchmark.generate(), shots=512, seed=17)
print(benchmark.evaluate(counts).estimate)
```

[Maximum-likelihood QAE](https://arxiv.org/abs/1904.10246) uses independent
rounds. Round zero measures the prepared state directly. Round one applies a
single Grover iteration, and each subsequent round doubles that power. You can
submit these circuits in parallel. To fit the probability, pair each round with
its counts and include every round from zero through the chosen depth. The pairs
can appear in any order. The deepest circuit and the classical search both grow
exponentially with the number of rounds.

```{code-cell} ipython3
rounds = [qae.QAE(qae.Options(problem=problem, method=qae.MaximumLikelihood(i))) for i in range(3)]
batches = [(r, sample(r.generate(), shots=512, seed=17 + i)) for i, r in enumerate(rounds)]
print(qae.QAE.estimate_maximum_likelihood(batches))
```

[Iterative QAE](https://arxiv.org/abs/1912.05559) starts with zero Grover
iterations and chooses each subsequent power from the measurements. Give it a
fresh, independent batch of the same size at every round. On success, the
confidence interval is at most `2 * epsilon` wide. Estimation ends with an error
if the observed intervals are disjoint or `max_batches` is exhausted. Each round
is a regular benchmark with its own manifest, so you can save or submit it like
any other circuit.

```{code-cell} ipython3
from itertools import count

estimation = qae.IterativeEstimation(problem, epsilon=0.03, confidence=0.95)
seeds = count(17)
while (experiment := estimation.next_round) is not None:
    estimation.observe(sample(experiment.generate(), shots=512, seed=next(seeds)))
print(estimation.interval)
```

### QAOA

The `qaoa` family implements the
{term}`quantum approximate optimization algorithm <QAOA>` for MaxCut on an
unweighted cycle, as in
[Farhi, Goldstone, and Gutmann, Section IV](https://arxiv.org/html/1411.4028#S4).
Starting from $|+\rangle^{\otimes n}$, each layer applies the cost unitary
$e^{-i\gamma_\ell C}$ then the mixer $e^{-i\beta_\ell B}$, with

```{math}
C=\sum_{j=0}^{n-1}\frac{1-Z_jZ_{(j+1)\bmod n}}{2},\qquad B=\sum_{j=0}^{n-1} X_j.
```

Set `qubits` to at least three and `depth` to the number of layers, which
defaults to one. For depth $d$, the generated program takes two arrays of $d$
angles in radians: `gammas` and `betas`. The benchmark does not run an
optimizer.

The verification reference reports the shot-weighted mean cut and its ratio to
the cycle's maximum cut, $n-(n\bmod 2)$. These scores measure solution quality,
not agreement with an ideal distribution. Qubit counts and depths must fit
signed 64-bit circuit dimensions; practical limits depend on compilation and
execution resources.

Generate a reusable four-vertex template, bind angles to a copy, and score its
sampled cuts:

```{code-cell} ipython3
import numpy as np

from mqt.core.bench import qaoa
from mqt.core.mlir import sample

benchmark = qaoa.QAOA(qaoa.Options(qubits=4))
template = benchmark.generate()
program = template.bind_parameters({"gammas": [np.pi / 4], "betas": [np.pi / 8]}, copy=True)
counts = sample(program, shots=1024, seed=17)
evaluation = benchmark.evaluate(counts)
print(f"Mean cut: {evaluation.mean_cut:.3f} of 4 edges")
print(f"Approximation ratio: {evaluation.approximation_ratio:.3f}")
```

### QFT addition

The `qft-adder` family adds two equal-width operands. `REGISTER` stores the
addend in qubits and applies controlled phases; `CONSTANT` combines the known
addend into one phase per accumulator qubit. Both use the same exact QFT and
inverse QFT. `WRAP` keeps an $n$-bit sum, while `CARRY` keeps an extra sum bit.

```{code-cell} ipython3
from mqt.core import mlir
from mqt.core.bench import qft_adder

adder = qft_adder.QFTAdder(
    qft_adder.Options(
        addend="110",
        accumulator="011",
        method=qft_adder.Method.CONSTANT,
        overflow=qft_adder.Overflow.CARRY,
    )
)
assert mlir.sample(adder.generate(), shots=128, seed=17) == {"1001": 128}
```

Operands are big-endian strings; leading zeros set their common width. The
accumulator and constant addends must be binary. Register addends may also use
`+` for independently prepared $|+\rangle$ qubits, such as `addend="1+0"`.
Register results concatenate the addend and sum so their correlation remains
observable. Constant results contain only the sum. `expected_result` is the
unique logical outcome for basis inputs and `None` for a superposed addend. The
total sum width, including an optional carry bit, is limited to 1024.

### Quantum Fourier transform

The `qft` family applies a QFT to a uniform superposition of multiples of $2^k$,
where `period_exponent` selects $k$. The opening example uses
`Method.SEMICLASSICAL`; `Method.STANDARD` prepares the full input register
before the transform and measurement.

A {term}`semiclassical QFT` replaces controlled gates before measurement with
single-qubit gates and classical feedback. This does not by itself require qubit
reuse. MQT Core's benchmark also prepares its input one bit at a time, so its
semiclassical implementation can measure, reset, and reuse a single qubit. Both
methods produce `qubits` output bits and use the same reference distribution;
`qubits` is the transform width, not necessarily the number of qubits needed by
the implementation.

### Quantum phase estimation

The `qpe` family estimates a supplied phase using a phase gate and a known
eigenstate. Standard QPE uses a query register and inverse QFT; iterative QPE
measures, resets, and reuses one query qubit with measurement feedback,
following the
[iterative phase-estimation construction](https://arxiv.org/abs/quant-ph/0610214).
The controlled unitary powers extract information about the eigenphase, while
the feedback implements a semiclassical inverse QFT. At eight-bit precision MQT
Core's two methods use nine and two qubits, respectively. `sample` returns the
bits in program order even when the device measures them in a different order.

```{code-cell} ipython3
from fractions import Fraction

from mqt.core.bench import qpe
from mqt.core.mlir import sample
from mqt.core.qdmi import open_ddsim_device

device = open_ddsim_device(9)
for method in (qpe.Method.STANDARD, qpe.Method.ITERATIVE):
    phase_estimation = qpe.QPE(qpe.Options(precision=8, phase=Fraction(3, 8), method=method))
    counts = sample(phase_estimation.generate(), target=device, shots=64, seed=17)
    assert counts == {"01100000": 64}
    assert phase_estimation.evaluate(counts).total_variation_distance < 1e-12
```

A phase such as $1/3$ lies between eight-bit estimates, giving a distribution
over nearby values. TVD compares the sampled distribution with this benchmark's
analytic reference; finite samples generally have nonzero distance.

```{code-cell} ipython3
approximate = qpe.QPE(qpe.Options(precision=8, phase=Fraction(1, 3), method=qpe.Method.ITERATIVE))
counts = sample(approximate.generate(), target=device, shots=4096, seed=17)
evaluation = approximate.evaluate(counts)
assert evaluation.total_variation_distance < 0.08
print(f"Total variation distance: {evaluation.total_variation_distance:.3f}")
```

### Repeat until success

A repeat-until-success (RUS) circuit measures an ancilla to decide whether an
operation succeeded. On failure, it restores the ancilla and retries. RUS
decompositions can reduce the expected number of costly non-Clifford gates in
fault-tolerant quantum computing.

The `repeat-until-success` family generalizes the two-$T$-gate circuit in Figure
8 of [Paetznick and Svore](https://arxiv.org/abs/1311.1074v2). It applies

```{math}
U = \frac{I+i\sqrt{2}X^{\otimes n}}{\sqrt{3}}
```

to $n$ data qubits initially in $|0^n\rangle$. Each attempt succeeds with
probability $3/4$; failure leaves the data unchanged up to global phase. The
expected number of attempts is $4/3$, giving $8/3$ $T$ gates on average before
target synthesis. Two controlled Pauli strings use $2n$ CNOT gates per attempt.

Set `data_qubits` to $n$ (default 1, range 1–1,000,000). The circuit uses one
additional ancilla, initially zero, and retries through a `while` loop with no
fixed attempt limit. Canonical instance specifications include `data_qubits`,
and case IDs distinguish widths:

```json
{"schema_version":1,"benchmark":"repeat-until-success","parameters":{"data_qubits":32}}
```

#### Compile and execute the retry loop

Four data qubits and one ancilla give five qubits in this example. DDSIM
executes the generated program through Adaptive QIR. See {doc}`getting_started`
for the basic compile-and-submit workflow and {doc}`installation` for setup.

```{code-cell} ipython3
from mqt.core.bench import repeat_until_success
from mqt.core.mlir import compile_program, submit_program
from mqt.core.qdmi import open_ddsim_device

rus = repeat_until_success.RepeatUntilSuccess(
    repeat_until_success.Options(data_qubits=4)
)
device = open_ddsim_device(5)
compiled = compile_program(rus.generate(), target=device)
job = submit_program(compiled, target=device, num_shots=4096, seed=17)
job.wait()
counts = job.get_counts()
print(f"Counts: {counts}")
```

#### Check the relative phase

Successful execution prepares

```{math}
|\psi\rangle = \frac{|0^n\rangle+i\sqrt{2}|1^n\rangle}{\sqrt{3}}.
```

Measuring only in the computational basis would miss the relative phase. The
benchmark instead measures $Y\otimes X^{\otimes(n-1)}$ by changing basis and
accumulating parity on the first data qubit. The one-bit `result` has ideal
probabilities

```{math}
P(0)=\frac12+\frac{\sqrt2}{3}, \qquad
P(1)=\frac12-\frac{\sqrt2}{3}.
```

The result is a final parity measurement, not the ancilla's success flag or the
number of retry attempts.

```{code-cell} ipython3
evaluation = rus.evaluate(counts)
assert evaluation.shots == 4096
assert evaluation.total_variation_distance < 0.02
for bit in ("0", "1"):
    observed = counts.get(bit, 0) / evaluation.shots
    print(f"P({bit}): observed {observed:.3f}, ideal {rus.probability(bit):.3f}")
print(f"Total variation distance: {evaluation.total_variation_distance:.3f}")
```

The analytic probabilities are independent of width. This readout checks the
relative phase without an exponentially large output distribution. Structured
loops keep the program compact; execution still takes linear work per attempt.
The input width limit does not guarantee that a device or compiler supports that
many qubits. See {doc}`mlir/target_compilation` for device and control-flow
limits. The benchmark models an ideal adaptive circuit without physical noise or
error correction.

### Ripple-carry addition

The `ripple-carry-adder` family adds two big-endian binary operands in place.
Give `addend` and `accumulator` the same width $n$, from 1 to 1,000,000 bits.
Leading zeros count toward the width. For long alternating operands, the
generator stores the input bits in a constant and uses a loop to apply the
initial X gates. The measured result contains the sum, with any carry-out as its
most significant bit. The analytical reference assigns probability one to that
bitstring.

| `kind`  | Carry behavior                               | CDKM qubits | VBE qubits |
| ------- | -------------------------------------------- | ----------- | ---------- |
| `full`  | Accepts `carry_in` and returns carry-out     | $2n+2$      | $3n+1$     |
| `half`  | Starts with zero carry and returns carry-out | $2n+2$      | $3n$       |
| `fixed` | Starts with zero carry and returns $n$ bits  | $2n+1$      | $3n-1$     |

The default is a full Cuccaro–Draper–Kutin–Moulton (CDKM) adder. Set `method` to
`vbe` in JSON to use the Vedral–Barenco–Ekert circuit instead.

The example adds $3 + 4$ with an incoming carry of one. The fourth output bit
holds the carry-out, so the expected sum is `1000`. The sample counts below
contain eight correct results in ten shots.

```{code-cell} ipython3
from mqt.core.bench import ripple_carry_adder

adder = ripple_carry_adder.RippleCarryAdder(
    ripple_carry_adder.Options(addend="011", accumulator="100", carry_in=True)
)
print(f"Expected sum = {adder.expected_result}")
score = adder.evaluate({"1000": 8, "0000": 2})
print(f"Success probability = {score.success_probability:.0%}")
```

### Shor order finding

The `shor` family implements the semiclassical circuit in Sections 2.3–2.4 of
[Beauregard's algorithm](https://arxiv.org/abs/quant-ph/0205095). An odd
`number` from $3$ through $2^{31}-1$ and a coprime `base` with
$1 < \mathtt{base} < \mathtt{number}$ (default 2) define an instance. Prime
moduli are valid. For an $n$-bit modulus, the circuit uses $2n+3$ qubits and
returns $2n$ phase bits. One query qubit is measured, reset, and reused across
those bits; the remaining qubits hold the modular-arithmetic registers and
ancillas. A round whose modular multiplier is one still measures and resets the
query qubit. It can skip the modular arithmetic for that round.

```{code-cell} ipython3
from mqt.core.bench import shor

order_finding = shor.Shor(shor.Options(number=21))
assert order_finding.output.width == 10
assert order_finding.evaluate({"0010101011": 64}).factors == (3, 7)
```

The manifest uses a `verification` reference with model `shor_factors`.
Evaluation reports a sorted factor pair, when found, and the fraction of shots
that independently yield verified factors. It does not report an ideal phase
distribution, TVD, or Hellinger fidelity. An unsuccessful phase is valid data;
invalid outcomes and empty counts are rejected. The input limit bounds classical
recovery, not simulation cost. See {doc}`getting_started` for phase
interpretation, execution, and the callback-based factoring workflow.

### Simon's algorithm

Set `hidden_bitstring` to a nonzero binary string $s$ of length $n$ (1–1075).
The `simon` benchmark interleaves each input qubit with its corresponding output
qubit. Its oracle maps $x$ and $x\oplus s$ to the same value. Measuring the
input register gives each string $y$ with $y\cdot s=0\bmod 2$ probability
$2^{1-n}$. All other outcomes have probability zero. At $n=1075$, the nonzero
probability is $2^{-1074}$, the smallest positive value representable in double
precision.

Qubit zero corresponds to the rightmost bit of `hidden_bitstring`. The oracle
uses the lowest-index qubit whose period bit is one as its control. For $s=011$,
the two rightmost bits of each measured string must agree.

```{code-cell} ipython3
from mqt.core.bench import simon

period = simon.Simon(simon.Options(hidden_bitstring="011"))
for k in range(8):
    outcome = f"{k:03b}"
    if probability := period.probability(outcome):
        print(outcome, probability)
```

### Syndrome measurement and correction

The `syndrome-measurement-and-correction` family encodes half of a Bell pair in
a [bit-flip repetition code](https://arxiv.org/abs/1907.11157). Set
`data_qubits` to an odd number $n=2t+1$ of at least three. Starting at qubit
zero, the circuit flips each data qubit with probability $1/2$ until it has
flipped $t$ qubits or visited all $n$.

One round of ideal $ZZ$ measurements on
[adjacent pairs](https://arxiv.org/abs/2308.08909) gives the syndrome. Starting
with zero, the cumulative parities of the syndrome bits form either the error
pattern or its complement. The decoder counts ones as it computes each parity.
If more than $t$ parities are one, it uses the complement. It applies $X$ to
each qubit in the resulting error pattern.

The circuit undoes the encoding and Bell preparation. The one-bit `result` is
`0` if the reference and all data qubits measure zero, as they do in ideal
execution. The [Bell pair check](https://arxiv.org/abs/quant-ph/9604034) detects
logical phase flips, but the code corrects only bit flips.

The circuit uses $n$ data qubits, $n$ qubits for error injection, $n-1$ syndrome
ancillas, and one reference qubit. The total of $3n$ qubits must fit an unsigned
64-bit integer. For `jeff` export, $n$ must fit a signed 32-bit loop bound.

```{code-cell} ipython3
from mqt.core.bench import syndrome_measurement_and_correction
from mqt.core.mlir import sample

recovery = syndrome_measurement_and_correction.SyndromeMeasurementAndCorrection(
    syndrome_measurement_and_correction.Options(data_qubits=5)
)
counts = sample(recovery.generate(), shots=128, seed=17)
assert counts == {"0": 128}
print(counts)
```

### VQE ansatz

The `vqe-ansatz` family prepares trial states for the
{term}`variational quantum eigensolver <VQE>` introduced by
[Peruzzo et al.](https://arxiv.org/html/1304.3061). You choose the Hamiltonian
and optimizer.

Set `qubits` to the number of qubits $n$ and `depth` to the number of CNOT
layers $d$. Both must be positive. The default depth is one. Starting from
$|0\rangle^{\otimes n}$, the circuit applies a rotation layer, then repeats a
CNOT layer and a rotation layer $d$ times before measurement.

Choose a `rotation` sequence for every qubit. The default `ry` keeps the
amplitudes real. Use `rx` for X rotations or `ry_rz` to add a phase after each Y
rotation, as in Qiskit's
[EfficientSU2](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.efficient_su2).
The Euler sequence `rz_ry_rz` can express any single-qubit rotation, as in
PennyLane's
[Rot](https://docs.pennylane.ai/en/stable/code/api/pennylane.Rot.html).

The `entanglement` patterns follow
[Qiskit's gate order](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.n_local).
For one qubit all patterns omit CNOTs. For two qubits all apply one CNOT from
qubit zero to qubit one.

| Pattern            | CNOT order                                                              |
| ------------------ | ----------------------------------------------------------------------- |
| `linear` (default) | Apply $q \to q+1$ in ascending order of $q$.                            |
| `reverse_linear`   | Apply the same gates in descending order of $q$.                        |
| `circular`         | Apply $n-1 \to 0$ before the linear chain.                              |
| `pairwise`         | Apply the linear chain's even controls first, then its odd controls.    |
| `full`             | Apply every $q \to r$ with $q < r$, ordered by control and then target. |

The `full` and `reverse_linear` patterns implement the same unitary with
$n(n-1)/2$ and $n-1$ CNOTs per layer, respectively. Use them to compare how a
compiler handles dense and nearest-neighbor circuits.

For $k$ rotations per qubit, bind $n k (d+1)$ angles in radians to `thetas`.
Order them by layer, then by rotation in the sequence, then by qubit. For
example, the following circuit prepares $(|00\rangle + i|11\rangle)/\sqrt{2}$ up
to a global phase. This is a ground state of $H = -X\otimes Y - Z\otimes Z$ with
energy $-2$.

```{code-cell} ipython3
import numpy as np

from mqt.core.bench import vqe_ansatz
from mqt.core.mlir import expectation_values

options = vqe_ansatz.Options(qubits=2, rotation=vqe_ansatz.Rotation.RY_RZ)
ansatz = vqe_ansatz.VQEAnsatz(options)
template = ansatz.generate()
angles = np.zeros((options.depth + 1, 2, options.qubits))
angles[0, 0, 0] = np.pi / 2  # First layer, Y rotation on qubit 0
angles[1, 1, 1] = np.pi / 2  # Final layer, Z rotation on qubit 1
program = template.bind_parameters({"thetas": angles.ravel()}, copy=True)
hamiltonian = {"XY": -1.0, "ZZ": -1.0}
energy, = expectation_values(program, [hamiltonian])
print(f"Energy: {energy:.3f}")
```

Use the same template for each optimizer step. Record the Hamiltonian alongside
the bound angles to reproduce the energy. The angle count must fit a signed
64-bit circuit dimension. For `jeff` export, array lengths must fit signed
32-bit integers.

### W-state preparation

The `w-state` family prepares the equal, positive-amplitude superposition of all
single-excitation states:

```{math}
|W_n\rangle = \frac{1}{\sqrt n}\sum_{j=0}^{n-1}|2^j\rangle.
```

`qubits` must be positive. The ideal probability is $1/n$ for each
single-excitation bitstring and zero otherwise.

```{code-cell} ipython3
from mqt.core import mlir
from mqt.core.bench import w_state

w = w_state.WState(w_state.Options(qubits=3))
counts = mlir.sample(w.generate(), shots=4096, seed=17)
assert set(counts) == {"001", "010", "100"}
assert w.evaluate(counts).total_variation_distance < 0.03
assert w.probability("010") == 1 / 3

large_w = w_state.WState(w_state.Options(qubits=256))
large_counts = mlir.sample(large_w.generate(), shots=64, seed=17)
assert sum(large_counts.values()) == 64
assert all(len(outcome) == 256 and outcome.count("1") == 1 for outcome in large_counts)
```

DD sampling needs no dense statevector, but intermediate DDs determine cost.
