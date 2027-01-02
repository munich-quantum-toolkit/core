---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
---

# Quantum benchmarks

Use MQT Core's benchmarks to generate quantum programs and compare results
across backends. Most families provide a reference for evaluating results. For
routing and synthesis costs, see {doc}`compiler_benchmarks`.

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
families also expose option types. The QFT example analyzes a tone at frequency
bin three. The three bits in `"011"` specify an eight-point transform. Both
methods sample the same spectrum.

```{code-cell} ipython3
from mqt.core.bench import qft


benchmark = qft.QFT(
    qft.Options(
        frequency="011",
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

Half the probability lies in bin three. Its two neighbors have equal
probability. Bin one is two bins from the peak and has zero probability.

```{code-cell} ipython3
probabilities = {
    outcome: benchmark.probability(outcome) for outcome in ("001", "010", "011", "100")
}
assert probabilities["011"] == 0.5
assert probabilities["010"] == probabilities["100"] > 0
assert probabilities["001"] == 0
print(json.dumps(probabilities, indent=2))
```

```{code-cell} ipython3
evaluation = benchmark.evaluate({"000": 37, "010": 213, "011": 500, "100": 213, "110": 37})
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
Iterative QPE and Shor update their measurement correction with
$c \gets c/2 - \pi b/2$. Semiclassical QFT combines feedback from the previous
measurement $b$ with the next frequency bit $k_i$ in a single angle,
$\theta \gets \theta/2 + \pi b/2 - \pi k_i$. Each update takes constant work.
Measure compilation and sampling costs separately when comparing these programs.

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

Compile the generated program for DDSIM and simulate the resulting bitcode. This
example uses the QIR Adaptive Profile. Simulation prints counts JSON that the
evaluator accepts directly.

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
return `llvm::Expected<T>`. Native `probability`, `cutSize`, and `energy`
queries require binary outcomes of `output().width` bits. Python queries and
count evaluation validate their inputs. Evaluation results include the total
`shots` used.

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

Source builds also provide `MQT::CoreBenchGenerate`. Include
`mqt/bench/Generate.h` and call `mqt::bench::generate(instance)`. For families
in the catalog, this returns `llvm::FailureOr<mlir::QCProgram>`.

## Add a benchmark

Adding a family to the catalog requires five extension points:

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

## Benchmark families

### Block encoding

The `block-encoding` family uses the linear combination of unitaries (LCU)
algorithm {cite:p}`lowHamiltonianSimulationQubitization2019` to construct a
block encoding {cite:p}`gilyenQuantumSingularValue2019` of $A=(3I+P)/4$ with
$P=X^{\otimes n}$. The operator $A$ preserves the $+1$ eigenspace of $P$ and
halves amplitudes in the $-1$ eigenspace.

Set `data_qubits` to a positive $n$ (default 1). The width must fit a signed
64-bit circuit dimension and, for `jeff` export, a signed 32-bit loop bound.

The circuit prepares one ancilla in
$R_y(\pi/3)|0\rangle=(\sqrt{3}|0\rangle+|1\rangle)/2$. The ancilla selects $I$
on zero and $P$ on one. The circuit then undoes the rotation. The resulting
unitary $U$ satisfies $\langle 0|U|0\rangle=(3I+P)/4$ for any data input. The
weights are the squared amplitudes of the prepared ancilla.

The benchmark starts the data qubits in $|0\rangle^{\otimes n}$. The two-bit
`result` gives the ancilla outcome followed by the $X$-basis parity of the data.
For this input, the ancilla signals success (zero) with probability $5/8$. On
outcome one, the benchmark applies $Z$ to the first data qubit before measuring
parity. This makes the parity even for this input. It does not recover the
action of $A$ on arbitrary inputs. The ideal probabilities of `00`, `01`, `10`,
and `11` are $1/2$, $1/8$, $3/8$, and $0$, respectively.

```{code-cell} ipython3
from mqt.core.bench import block_encoding
from mqt.core.mlir import sample

encoding = block_encoding.BlockEncoding(block_encoding.Options(data_qubits=3))
counts = sample(encoding.generate(), shots=1024, seed=17)
print(counts)
```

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
{cite:t}`hoyerQuantumFanoutPowerful2005`, with a fixed phase of $\pi/2$. It
prepares uniform control qubits and a target in $|+\rangle$.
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
search from {cite:t}`andresmartinezWeaklyMeasuredWhile2022`. It prepares the
uniform state and applies one Grover iteration before each $\kappa$-measurement.
The search register controls a probe rotation $R_y(2\arcsin(\sqrt{\kappa}))$ on
the marked basis state. The probe starts in $|0\rangle$. A measurement of $0$
leaves it ready for the next iteration. A measurement of $1$ ends the loop with
the search register in the marked state.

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

The `logical-state-preparation` family prepares $|0_L\rangle$ in the unrotated
planar surface code. The distance $d$ defaults to three. The $d^2+(d-1)^2$ data
qubits start in $|0\rangle$, so the $Z$ plaquettes and logical $Z$ already have
eigenvalue $+1$. Following {cite:t}`dennisTopologicalQuantumMemory2002`, the
circuit measures the $X$ sites and applies chains of $Z$ corrections. Each chain
pairs two defects or connects one to the bottom rough boundary.

**Ideal preparation** uses $d(d-1)$ ancillas and accepts distances of at least
two. Each $X$ check visits the neighbors in the order used by
[Stim's unrotated surface code](https://github.com/quantumlib/Stim/blob/v1.16.0/src/stim/gen/gen_surface_code.cc)
up to a rotation. Measuring sites from bottom to top in each column keeps
syndrome extraction at four CNOT layers for every distance. The correction pass
runs from top to bottom and applies $Z$ to the edge below each site when the
running parity is odd. A faulty readout can cause a long chain of incorrect
corrections.

**Fault-tolerant preparation with postselection** reuses two ancillas. Set
`verification_rounds` to an integer from $t=\lfloor(d-1)/2\rfloor$ through
$2^{31}-1$ at distance three or higher. During preparation, each correction
flips the next check in its column, if present, so the circuit can apply
corrections immediately. Each verification round measures every $X$ site and $Z$
plaquette. A flag ancilla detects errors that could spread from the measurement
ancilla to several data qubits. Any nonzero syndrome or flag rejects the
preparation. Each shot makes one attempt.

The verification rounds combine the postselection method in Section 13.1.1 of
{cite:t}`gottesmanSurvivingQuantumComputer2026` with flagged checks from
{cite:t}`pehamAutomatedSynthesisFaultTolerant2025`. With $s\le t$ local Pauli
faults, either the initial preparation or at least one verification round is
fault-free. The rounds need only measure the code stabilizers. Each fault can
introduce an $X$ component on at most two edges up to a stabilizer, and $2s<d$
rules out an undetected logical $X$. Logical $Z$ leaves $|0_L\rangle$ unchanged.
The flags limit the residual error on accepted states to at most $s$ data qubits
up to stabilizers. This assumes reliable classical control and the generated
gate order.

**Check the compiled circuit before relying on fault tolerance.** Barriers keep
the optimizer from cancelling the flag gates. Routing can still introduce a SWAP
between data qubits after their last checks. A single fault on that SWAP can
leave two errors without raising a flag. For example, at distance three this can
happen on a line even with two verification rounds. Prefer a layout where the
ancillas can interact directly with each other and every data qubit. Noiseless
equivalence alone cannot establish fault tolerance.

Both modes decode the data for a separate, destructive check of all stabilizers
and logical $Z$. The rightmost bit of `result` is one if that check fails.
Verified preparation adds a leftmost rejection bit. For example, `10` means
verification rejected the state even though the decoded data passed. Ideal
simulation gives `0` or `00`, respectively.

```{code-cell} ipython3
from mqt.core.bench import logical_state_preparation
from mqt.core.mlir import sample

lsp = logical_state_preparation.LogicalStatePreparation(
    logical_state_preparation.Options(distance=3, verification_rounds=2)
)
counts = sample(lsp.generate(), shots=128, seed=17)
print(counts)
```

The data register size must fit a signed 64-bit circuit dimension and, for
`jeff` export, a signed 32-bit loop bound.

### Magic-state distillation

The `magic-state-distillation` family implements concatenated 15-to-1
distillation with the five-qubit circuit in Figure 3 of
{cite:t}`litinskiMagicStateDistillation2019`. Each block starts in
$|+\rangle^{\otimes 5}$ and applies the figure's 15 Pauli rotations
$P_{\pi/8}=e^{-i\pi P/8}$ in order. It measures the last four qubits in the X
basis and accepts only when all four outcomes are $+1$. The first qubit retains
$T^\dagger|+\rangle$ in the ideal case, which is Clifford-equivalent to
$T|+\rangle$.

Set `levels` to a positive integer (default 1). The first level uses ideal
rotations; higher levels consume lower-level output states through Clifford
gates and measurement feedback. The root starts with five fresh qubits. Each
lower level resets and reuses five more. The circuit uses `5 * levels` qubits.
Each shot executes `15**levels` leaf rotations. The qubit count must fit signed
64-bit circuit dimensions. Generation, compilation and execution remain subject
to available resources and backend limits. Inlining function calls can expand
the circuit exponentially.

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
{cite:ts}`raussendorfMeasurementBasedQuantumComputation2003`. Each additional
cluster qubit adds one adaptive measurement that implements $H R_Z(\pi/4)$,
following the quantum wire construction
{cite:p}`alexanderRandomizedBenchmarkingMeasurementBased2016`. The target
rotation is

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
for Shor's algorithm shown in Figures 5 and 6 of
{cite:t}`beauregardCircuitShorAlgorithm2003`. It computes
`control || multiplicand || product`, where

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

Canonical QAE {cite:p}`brassardQuantumAmplitudeAmplification2002` uses one extra
qubit per phase bit. Its evaluation combines counts for opposite phases and
returns the probability estimate alongside the distribution scores.

```{code-cell} ipython3
from mqt.core.bench import qae
from mqt.core.mlir import sample

problem = qae.Problem(good_states=["01", "10"], amplitude=0.6)
benchmark = qae.QAE(qae.Options(problem=problem, method=qae.Canonical(precision=4)))
counts = sample(benchmark.generate(), shots=512, seed=17)
print(benchmark.evaluate(counts).estimate)
```

Maximum-likelihood QAE {cite:p}`suzukiAmplitudeEstimationWithout2020` uses
independent rounds. Round zero measures the prepared state directly. Round one
applies a single Grover iteration, and each subsequent round doubles that power.
You can submit these circuits in parallel. To fit the probability, pair each
round with its counts and include every round from zero through the chosen
depth. The pairs can appear in any order. The deepest circuit and the classical
search both grow exponentially with the number of rounds.

```{code-cell} ipython3
rounds = [qae.QAE(qae.Options(problem=problem, method=qae.MaximumLikelihood(i))) for i in range(3)]
batches = [(r, sample(r.generate(), shots=512, seed=17 + i)) for i, r in enumerate(rounds)]
print(qae.QAE.estimate_maximum_likelihood(batches))
```

Iterative QAE {cite:p}`grinkoIterativeQuantumAmplitude2021` starts with zero
Grover iterations and chooses each subsequent power from the measurements. Give
it a fresh, independent batch of the same size at every round. On success, the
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
unweighted cycle, as in Section IV of
{cite:ts}`farhiQuantumApproximateOptimization2014`. Starting from
$|+\rangle^{\otimes n}$, each layer applies the cost unitary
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

The `qft` family samples the spectrum of a complex tone. Supply the frequency
bin $k$ as a big-endian bitstring `frequency` of length $n$ between 2 and
1,000,000. Leading zeros count. The transform has $N=2^n$ points. The input
contains $N/2$ samples of the tone followed by $N/2$ zeros,

$$
\sqrt{2/N}\sum_{x=0}^{N/2-1} e^{-2\pi i k x/N}|x\rangle.
$$

The most significant input qubit stays in $|0\rangle$ during preparation. With
`Method.STANDARD`, a Hadamard followed by a phase gate prepares each other qubit
$j$ in $(|0\rangle+e^{-2\pi i k 2^j/N}|1\rangle)/\sqrt{2}$, where $j=0$ is the
least significant bit. The circuit transforms all $n$ qubits before measurement.
With `Method.SEMICLASSICAL`, it prepares one input bit at a time and reuses a
single qubit. The {term}`semiclassical QFT` measures the result from the least
significant bit up and adjusts each subsequent rotation using earlier results.
The first measurement is equally likely to produce either bit.

Zero padding spreads the spectrum beyond the peak. For $d=y-k$, the probability
of measuring bin $y$ is

$$
P(y)=
\begin{cases}
1/2 & d=0,\\
0 & d\ne 0 \text{ even},\\
2/(N\sin(\pi d/N))^2 & d \text{ odd}.
\end{cases}
$$

To test the sign of the transform, choose a frequency away from zero and $N/2$.
For example, use `frequency="01010101"` at eight bits. Both methods should
return `01010101` in about half the shots.

For large standard circuits, the decision diagram for the final state can grow
exponentially. To sample the spectrum, move each measurement just after the last
Hadamard on its qubit. The remaining controlled phases commute with that
measurement. The simulator can then share work among shots with the same
outcomes so far. Unrolling exposes the gates and takes quadratic space.

```{code-cell} ipython3
tone = qft.QFT(qft.Options(frequency="01" * 16))
program = tone.generate().to_qco()
program.run_pass_pipeline("func.func(quantum-loop-unroll),canonicalize,measurement-lifting")
counts = mlir.sample(program, shots=4096, seed=17)
print(tone.evaluate(counts).total_variation_distance)
```

### Quantum phase estimation

The `qpe` family estimates a supplied phase using a phase gate and a known
eigenstate. Standard QPE uses a query register and inverse QFT; iterative QPE
measures, resets, and reuses one query qubit with measurement feedback,
following the construction of {cite:t}`dobsicekArbitraryAccuracyIterative2007`.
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
8 of {cite:t}`paetznickRepeatUntilSuccess2014`. It applies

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

Four data qubits and one ancilla give five qubits in this example. Let the
compiler select the execution format for DDSIM. See {doc}`getting_started` for
the basic compile-and-submit workflow and {doc}`installation` for setup.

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
benchmark measures $Y\otimes X^{\otimes(n-1)}$, the parity in the $Y$ basis on
the first data qubit and the $X$ basis on the rest. The one-bit `result` has
ideal probabilities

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
{cite:t}`beauregardCircuitShorAlgorithm2003`. An odd `number` from $3$ through
$2^{31}-1$ and a coprime `base` with $1 < \mathtt{base} < \mathtt{number}$
(default 2) define an instance. Prime moduli are valid. For an $n$-bit modulus,
the circuit uses $2n+3$ qubits and returns $2n$ phase bits. One query qubit is
measured, reset, and reused across those bits; the remaining qubits hold the
modular-arithmetic registers and ancillas. A round whose modular multiplier is
one still measures and resets the query qubit. It can skip the modular
arithmetic for that round.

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
a bit-flip repetition code {cite:p}`roffeQuantumErrorCorrection2019`. Set
`data_qubits` to an odd number $n=2t+1$ of at least three. Starting at qubit
zero, the circuit flips each data qubit with probability $1/2$ until it has
flipped $t$ qubits or visited all $n$.

One round of ideal $ZZ$ measurements on adjacent pairs gives the syndrome
{cite:p}`liepeltEnhancedRepetitionCodes2024`. Starting with zero, the cumulative
parities of the syndrome bits form either the error pattern or its complement.
The decoder counts ones as it computes each parity. If more than $t$ parities
are one, it uses the complement. It applies $X$ to each qubit in the resulting
error pattern.

The circuit undoes the encoding and Bell preparation. The one-bit `result` is
`0` if the reference and all data qubits measure zero, as they do in ideal
execution. The Bell pair check {cite:p}`knillTheoryQuantumErrorCorrecting1997`
detects logical phase flips, but the code corrects only bit flips.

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

### Toffoli-heavy circuits

The `toffoli-heavy` family computes the three-party generalized inner product
{cite:p}`podolskiiInnerProductSet2020`. Set `triples` to a positive number $n$
of disjoint triples of data qubits. The default is two.

The benchmark uses Hadamard gates to prepare the data in a uniform
superposition. Starting with a target in $|0\rangle$, the circuit flips it for
each triple in $|111\rangle$. The one-bit `result` is the parity of the number
of such triples.

Each triple flips the target independently with probability $1/8$, so each
multiplies $P(0)-P(1)$ by $1-2/8=3/4$. Thus $P(1)=(1-(3/4)^n)/2$.

Each loop iteration selects the next triple by index. For three controls and one
clean {term}`ancilla`, the construction in Section 2.1 of
{cite:t}`bakerDecomposingQuantumGeneralized2019` implements the controlled $X$
with three Toffoli gates. The first computes the AND of the first two data bits
into the ancilla. The second flips the target if the ancilla and the third data
bit are both one. The last undoes the first, restoring the ancilla to
$|0\rangle$ before release.

At most $3n+2$ qubits are live at once. The loop bound $3n$ must fit a signed
64-bit integer and, for `jeff` export, a signed 32-bit integer.

```{code-cell} ipython3
from mqt.core.bench import toffoli_heavy

oracle = toffoli_heavy.ToffoliHeavy(toffoli_heavy.Options(triples=3))
print(oracle.probability("1"))
```

### VQE

The `vqe` family runs a {term}`variational quantum eigensolver <VQE>` to
estimate the ground-state energy of an open transverse-field Ising chain with
Hamiltonian

```{math}
H=-\sum_{i=0}^{n-2} Z_i Z_{i+1}-\sum_{i=0}^{n-1} X_i.
```

Set `qubits` to the chain length $n$. The program uses the default
[VQE ansatz](#vqe-ansatz) with $R_y$ rotations and $d$ linear CNOT layers. Set
`depth` to $d$, `sweeps` to the number of passes $s$ over the $p=n(d+1)$ angles,
and `training_shots` to the number of samples $b$ per basis and shift. All four
parameters must be positive. The last three default to one.

{cite:t}`peruzzoVariationalEigenvalueSolver2014` used Nelder–Mead in their
experiment. This benchmark uses cyclic coordinate descent. The generated program
starts with all angles at zero and visits them in layer and qubit order. It
shifts each angle by $+\pi/2$ and $-\pi/2$ from its current value. For each
shift, it estimates all $ZZ$ terms from Z measurements and all $X$ terms from
separate preparations measured after Hadamard gates. Half the difference between
the two energies estimates the parameter-shift gradient
{cite:p}`schuldEvaluatingAnalyticGradients2019,swekeStochasticGradientDescent2020`.
In sweep $k$, where $0\le k<s$, the angle moves by $\pi/(4(k+1))$ toward the
lower estimate. Ties leave it unchanged. Each update takes effect before the
next angle.

Each shot of {py:func}`~mqt.core.mlir.sample` repeats the entire optimization. A
run uses $4psb+2$ preparations on the same $n$ qubits. Only the two fresh
samples at the final angles appear in `result`. The left half contains the Z
measurements and the right half the X measurements, each with qubit zero
rightmost. If $c$ counts adjacent changes in the Z bits and $w$ counts ones in
the X bits, the energy score is $2(c+w)-(2n-1)$. The verification reference
reports the mean score across independent runs as `mean_energy`.

```{code-cell} ipython3
from mqt.core.bench import vqe
from mqt.core.mlir import sample

solver = vqe.VQE(vqe.Options(qubits=2, training_shots=3))
counts = sample(solver.generate(), shots=1024, seed=17)
evaluation = solver.evaluate(counts)
print(f"Mean final energy over {evaluation.shots} independent runs: {evaluation.mean_energy:.3f}")
```

With Pauli eigenvalues $\pm1$, exchanging the X and Z axes and doubling the
spin-chain energy of {cite:t}`izmailianBoundaryConditionsAmplitude2009` gives
$E_0=1-\csc(\pi/(4n+2))$. Sampling noise can put the mean below $E_0$. More
sweeps need not improve the estimate.

The angle count, sweep count, and maximum training total $(2n-1)b$ must fit
signed 64-bit integers. For `jeff` export, array lengths and loop bounds must
fit signed 32-bit integers.

### VQE ansatz

The `vqe-ansatz` family prepares trial states for the
{term}`variational quantum eigensolver <VQE>` introduced by
{cite:t}`peruzzoVariationalEigenvalueSolver2014`. You choose the Hamiltonian and
optimizer. To run the optimization inside the program, use [VQE](#vqe).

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

### X-ray absorption spectroscopy

The `xas` family measures the normalized dipole correlation $C(t)$ at one time
using the two Hadamard tests in Figure 4 of
{cite:t}`fomichevSimulatingXrayAbsorption2024`. To reconstruct a spectrum,
choose the sampling times, run an instance at each time, and apply broadening
and a Fourier transform. The benchmark uses a model ring and requires no
electronic-structure calculation.

Set `sites` to the number $n \geq 3$ of sites on the ring (default 4). A local
dipole transition moves one electron from a core orbital to site zero of an
empty band. The core hole stays fixed. With $\hbar$ and the hopping magnitude
set to one, the excitation Hamiltonian relative to the initial energy is
$K=3I-A$, where $A$ is the ring's adjacency matrix.

In momentum order, the normalized excitation at site zero is the
[W state](#w-state-preparation). Each test prepares this state directly and
applies a controlled phase $-E_k t$ between its probe and each mode $k$. Exactly
one mode is occupied, so the energy offset contributes once on the probe's
$|1\rangle$ branch. The resulting correlation is

```{math}
C(t) = \frac{1}{n}\sum_{k=0}^{n-1} e^{-i E_k t},
\qquad E_k = 3 - 2\cos(2\pi k/n).
```

Set `time_index` to an unsigned 32-bit integer $j$ (default 1) for $t=j\pi/6$.
Each phase step is at most $5\pi/6$. Large indices amplify rounding errors in
the phase angles. For negative times, use $C(-t)=C(t)^*$.

The two independent tests share the angle calculations and use separate
registers. At time zero, both skip the controlled phases. The total width
$2(n+1)$ must fit a signed 64-bit integer. For `jeff` export, $n$ must fit a
signed 32-bit integer.

The left bit of `result` samples the real part after a Hadamard gate. The right
bit samples the imaginary part after $S^\dagger$ followed by a Hadamard gate. To
estimate each part, average the outcomes with zero worth $+1$ and one worth
$-1$. For the defaults, $C(\pi/6)=-3i/4$.

```{code-cell} ipython3
from mqt.core.bench import xas
from mqt.core.mlir import sample

benchmark = xas.XAS(xas.Options(sites=4, time_index=1))
counts = sample(benchmark.generate(), shots=4096, seed=17)
shots = sum(counts.values())
real = sum((1 - 2 * int(bits[0])) * count for bits, count in counts.items()) / shots
imag = sum((1 - 2 * int(bits[1])) * count for bits, count in counts.items()) / shots
print(complex(real, imag))
```
