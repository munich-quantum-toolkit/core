---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  number_source_lines: true
---

# Compiler benchmarks

Use these benchmarks to check how close a compiler comes to a known minimum.
[Routing](#benchmark-qubit-routing) counts adjacent SWAPs inserted before
synthesis. [Hopping and MaxCut](#benchmark-native-cx-count) count native CX
gates after compilation on a tree.

Give the compiler the unmeasured program and its target. Keep the reference
layout and route or circuit for verification. To evaluate sampled results, see
{doc}`benchmarks`.

## Benchmark qubit routing

Use {py:class}`~mqt.core.bench.routing.Routing` to test placement and routing on
a hardware-efficient ansatz. Each layer of single-qubit rotations alternates
with disjoint native entanglers. A random permutation hides the initial layout.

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
print("Minimum SWAP count", case.reference.minimum)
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

## Benchmark native CX count

Use these two unmeasured workloads to evaluate synthesis, placement and routing
together. Supply the undirected edges of a tree on sites $0,\ldots,n-1$. Each
instance provides a target with arbitrary single-qubit unitaries, global phase
and bidirectional CX on those edges. Implement the **full unitary** on all $n$
sites. Input and output layouts are free. Ancillas, measurements, resets and
approximations are excluded. The minimum is **$2(n-1)$ native CX gates**. It
says nothing about depth, duration or preparing a state from a fixed input.

- {py:class}`~mqt.core.bench.hopping.Hopping` evolves one Jordan–Wigner hopping
  term. The grouped input shares parity between the two Pauli rotations. The
  separate input computes it twice. Compare both for the same tree and seed.
- {py:class}`~mqt.core.bench.max_cut.MaxCut` applies Hadamards, one
  $R_{ZZ}(-\theta)$ per tree edge in shuffled order and an $R_X(\pi/4)$ mixer on
  each qubit. This tests one QAOA layer for MaxCut. The reference concerns
  compilation cost. To evaluate sampled cuts, use
  [QAOA on a cycle](benchmarks.md#qaoa).

The seed sets the angle and permutes the program qubits. Give the compiler only
`generate()` and `target`. Check the reference separately with its
`initial_layout`. The following example uses dense matrices, so keep it small.

```{code-cell} ipython3
import numpy as np
from qiskit.quantum_info import Operator

from mqt.core.bench.hopping import Hopping, Method
from mqt.core.bench.max_cut import MaxCut
from mqt.core.mlir import (
    CompilationOptions, MappingOptions, OutputFormat, compile_program,
)

mapping = MappingOptions(trials=8, iterations=2)
options = CompilationOptions(seed=7, mapping=mapping)


def checked_cx(circuit, target, sites, expected):
    for gate in circuit.data:
        operands = [sites[circuit.find_bit(q).index] for q in gate.qubits]
        params = gate.operation.params
        assert target.supports_operation(
            gate.name, len(operands), len(params), operands, parameters=params
        )
    actual = Operator.from_circuit(circuit).data
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    return circuit.count_ops().get("cx", 0)


def compile_cx(program, target, expected):
    result = compile_program(
        program, target=target, options=options, output=OutputFormat.QISKIT
    )
    return checked_cx(result, target, range(target.num_sites), expected)


def audit(case, baseline=None):
    program = case.generate()
    expected = Operator(program.to_qiskit(copy=True)).data
    witness = case.generate_reference().to_qiskit()
    optimum = checked_cx(witness, case.target, case.initial_layout, expected)
    assert optimum == case.reference.minimum
    cost = compile_cx(program, case.target, expected)
    return cost, case.evaluate(cost, baseline=baseline)


line = [(i, i + 1) for i in range(7)]
for label, case in [
    ("Grouped hopping", Hopping(line, seed=0)),
    ("Separate hopping", Hopping(line, seed=0, method=Method.SEPARATE)),
    ("MaxCut", MaxCut(line, seed=0)),
]:
    cost, score = audit(case)
    print(label, cost, "CX,", score.excess, "above minimum")
```

### Why the CX minimum is exact

Cut one physical edge. It is the only link between the two sides. Normalize the
vectorized unitary to length one. Zero crossing CX gates give Schmidt rank one.
With one crossing CX the
[two Schmidt coefficients](https://arxiv.org/abs/quant-ph/0208077) are both
$1/\sqrt{2}$. Gates confined to either side preserve them.

Remove local input and output gates. Both remaining unitaries $U$ below are
nonproduct across every nontrivial logical cut and have overlap
$|\operatorname{Tr}U|/2^n > 1/\sqrt{2}$ with the logical identity.

- If the same program qubits enter and leave each side, the identity is a
  product across the cut. The nonproduct property excludes zero crossings. The
  overlap exceeds the largest Schmidt coefficient for one crossing.
- If the sets differ, at least two wires change sides. The vectorized identity
  then has at least two Bell pairs across the cut and at least four equal
  Schmidt coefficients. A vector of rank at most two can overlap it by at most
  $\sqrt{2/4}$, the norm of the two largest coefficients.

Thus every edge needs at least two CX gates even with independent layouts. The
following constructions attain the bound.

**Hopping.** Let $A=XZ\cdots ZX$ and $B=YZ\cdots ZY$. The endpoints occupy the
lowest-numbered leaf and its neighbor in the reference layout. The evolution
$\exp(-i\theta(A+B)/2)$ has normalized trace $\cos^2(\theta/2)$ for
$1/2\leq\theta<1$. If the endpoints are separated, $I,A,B,AB$ have orthogonal
Pauli restrictions on each side. Otherwise the side without endpoints has $I$
and a nonempty Z string paired with independent operators on the other side. The
ranks are four and two, respectively. To attain the bound, accumulate
[parity](https://arxiv.org/abs/2005.14475) up each remaining branch with CX
gates. Use a CZ on its last edge to attach the Z string to both rotations.
Implement the endpoint $XX+YY$ evolution with two CX gates and local rotations,
then undo the branches. Each CZ costs one CX and two Hadamards.

**MaxCut.** Remove the Hadamards and mixers. The edge parities of a uniform bit
string on a tree are independent, so the normalized trace is
$\cos^{n-1}(\theta/2)\geq 1-(n-1)\theta^2/8\geq 7/8$ for
$1/2\leq\theta\sqrt{n-1}<1$. Every logical cut separates the ends of some edge.
Fix all other bits. For the four resulting diagonal entries,
$U_{00}U_{11}/(U_{01}U_{10})=e^{2i\theta}\ne 1$, excluding a product. A CX, an
$R_Z(-\theta)$ and a second CX implement each edge.

## Evaluate a verified cost

For all three benchmarks, `case.reference.metric` identifies the count to pass
to `case.evaluate(cost, baseline=before)`. For routing, count inserted SWAPs
before synthesis. For hopping and MaxCut, count CX gates after target
compilation. Pass nonnegative integers. The evaluator checks the numbers only
and raises `ValueError` for counts below the minimum. Audit the model, circuit
and layouts if that happens.

With minimum $m$, baseline $b$ and candidate $c$, `excess` is $c-m$ and
`fraction_closed` is $(b-c)/(b-m)$. Going from 24 to 19 CX with a minimum of 14
closes half the gap. A regression gives a negative fraction. If the baseline is
missing or already optimal, the fraction is `None`. Any excess on a previously
solved case is a regression.

## Compare compiler revisions

Compile the same programs with both revisions using identical targets, seeds,
and options. Compare the verified CX counts. If a count exceeds the minimum,
check which interactions the compiler chose before routing and where it inserted
SWAPs. Keep cases that reach the minimum as regression tests.

Adjacent hopping terms share qubits and may favor different layouts. To see how
these choices interact, compile a full hopping step on a $2\times L$ lattice in
row-major order. The example applies horizontal terms before vertical terms. The
benchmark certifies a minimum only for individual terms, so compare the CX
counts for the full step directly.

```{code-cell} ipython3
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp


def hopping_step(cols):
    n = 2 * cols
    step = QuantumCircuit(n)
    horizontal = [(i, i + 1) for i in range(n - 1) if i + 1 != cols]
    vertical = [(i, i + cols) for i in range(cols)]
    for i, j in horizontal + vertical:
        terms = SparsePauliOp([p + "Z" * (j - i - 1) + p for p in "XY"])
        step.append(PauliEvolutionGate(terms, time=np.pi / 12), range(i, j + 1))
    return transpile(step, basis_gates=["u", "cx"], optimization_level=0)


for cols in (3, 4):
    step = hopping_step(cols)
    device = Hopping([(i, i + 1) for i in range(2 * cols - 1)]).target
    print(cols, "columns,", compile_cx(step, device, Operator(step).data), "CX")
```

## Generate programs in C++

Link against `MQT::CoreBenchGenerate` in a source build. Include
`mqt/bench/Generate.h` and the family header from `mqt/bench/`. Create an
instance with `generateRoutingBenchmark`, `Hopping::create`, or `MaxCut::create`
in `mqt::bench`. Check the returned `llvm::Expected` before using the instance.

Call `mqt::bench::generate(instance)` for a fresh input program. For hopping and
MaxCut, `mqt::bench::generateReference(instance)` returns a circuit that attains
the minimum when program qubit `i` starts at site `instance.initialLayout()[i]`.
For routing, replay `instance.swaps` from `instance.initialLayout`. Score a
verified count with `instance.reference().evaluate(cost, baseline)`.

## Add a compiler benchmark

Specify which transformations are allowed, prove the lower bound, and supply a
legal implementation that attains it. Define the family in
`mlir/include/mqt/bench/` and its emitter in `mlir/bench/programs/`. Connect it
to `generate` and register the Python class in
`bindings/bench/register_compilation.cpp`. Check both the input and the
reference against an independent definition of the workload.
