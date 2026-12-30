---
file_format: mystnb
kernelspec:
  name: python3
mystnb:
  execution_in_temp: true
  number_source_lines: true
---

```{code-cell} ipython3
:tags: [remove-cell]
%config InlineBackend.figure_formats = ['svg']
```

# MQT Core DD

MQT Core represents and manipulates quantum states and operations with decision
diagrams (DDs). The C++ library and {py:mod}`mqt.core.dd` Python module support
simulation, synthesis, and verification. Start with the quickstart for Python
usage or the introduction below for the data structure and its limits.

## Quickstart

The MQT Compiler Collection uses the DD package to simulate
{py:class}`~mqt.core.mlir.QCOProgram` objects. The simulator supports
mid-circuit measurements, resets, and classically controlled operations. This
example compiles and samples a Bell-state program:

```{code-cell} ipython3
from mqt.core.mlir import sample

bell = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
h q[0];
cx q[0], q[1];
"""

counts = sample(bell + "bit[2] result; result = measure q;", shots=1024, seed=1)
assert set(counts) == {"00", "11"}
print(counts)
```

The {py:func}`~mqt.core.mlir.sample`, {py:func}`~mqt.core.mlir.simulate`, and
{py:func}`~mqt.core.mlir.build_functionality` functions accept source text,
paths, Qiskit circuits, and typed compiler programs. These inputs are converted
to QCO for simulation. `sample` and `simulate` also accept QIR and execute it
through DDSIM's QIR runtime. The corresponding
{py:class}`~mqt.core.mlir.QCOProgram` methods provide the DD-native interface
for reusable compiled programs, custom initial states, and dynamic simulation.
The top-level `simulate` function starts a program with no unbound inputs in the
all-zero state. It and `build_functionality` manage the DD package internally
and materialize their results directly into NumPy arrays.

To keep the result as a DD, convert the circuit without the final measurements
to QCO and supply a {py:class}`~mqt.core.dd.DDPackage`. This program allocates
both qubits itself, so start with `dd.zero_state(0)`. Supplying a two-qubit
input would leave those qubits in place and append two more.

You can inspect a single amplitude without expanding the state. Call
{py:meth}`~mqt.core.dd.VectorDD.get_vector` or
{py:meth}`~mqt.core.dd.MatrixDD.get_matrix` only when you need all entries. For
$n$ qubits, a dense state has $2^n$ entries and a dense matrix has $4^n$.

```{code-cell} ipython3
import numpy as np
from mqt.core.dd import DDPackage
from mqt.core.mlir import QCProgram

program = QCProgram.from_openqasm_str(bell).to_qco()
dd = DDPackage(2)
out_state_dd = program.simulate(dd.zero_state(0), dd)
print(out_state_dd[3])

vec = out_state_dd.get_vector()
unitary = program.build_functionality(dd).get_matrix(2)
np.testing.assert_allclose(vec, np.array([1, 0, 0, 1]) / np.sqrt(2))
np.testing.assert_allclose(unitary[:, 0], vec)
with np.printoptions(precision=3, suppress=True):
    print(vec)
    print(unitary)
```

Use {py:meth}`~mqt.core.dd.VectorDD.to_svg` to render a decision diagram as SVG.
It uses
[PyGraphviz](https://pygraphviz.github.io/documentation/stable/install.html) 2
or later when installed, or the `dot` command otherwise. IPython can display the
resulting file in a notebook. DOT exports use unique node IDs assigned in
traversal order, so ordinary exports do not depend on memory addresses. The
`memory=True` option includes addresses as debugging information.

```{code-cell} ipython3
---
mystnb:
  image:
    width: 20%
    align: center
    alt: Bell-state decision diagram with paths for 00 and 11.
---
from IPython.display import SVG

out_state_dd.to_svg("bell_state.svg")
SVG(filename="bell_state.svg")
```

See {py:class}`~mqt.core.dd.DDPackage` for the full API.

## Verify a compiled program

To make a successful check a condition of compilation, enable
[compilation verification](mlir/mqt_compiler_collection.md#verify-compilation).

Use {py:func}`~mqt.core.mlir.verify` to compare source text, paths, Qiskit
circuits, or typed compiler inputs in any combination. A `QCProgram`,
`QCOProgram`, `JeffProgram`, or `OpenQASMProgram` can also call `verify`
directly. Verification preserves both operands. Pass `copy=True` to
`compile_program` to keep the original available for comparison.

```{code-cell} ipython3
from mqt.core.mlir import OutputFormat, VerificationVerdict, compile_program

before = QCProgram.from_openqasm_str(bell)
after = compile_program(before, output=OutputFormat.QCO_OPTIMIZED, copy=True)
result = before.verify(after)
assert result.verdict == VerificationVerdict.EQUIVALENT
```

The default compares coherent operations on all quantum inputs. A standalone
program can also accept `EQUIVALENT_UP_TO_GLOBAL_PHASE`. Require `EQUIVALENT` if
the program may later run under quantum control.

With unbound angles, `AUTO` selects the
[ZX checker](mlir/ZX.md#check-equivalence). It compares all real assignments of
the same parameter IDs. For example, the following identity holds for every
angle.

```{code-cell} ipython3
from mqt.core.mlir import verify

decl = 'OPENQASM 3; include "stdgates.inc"; input float[64] theta; qubit q;'
result = verify(decl + "h q; rz(theta) q; h q;", decl + "rx(theta) q;")
assert result.verdict == VerificationVerdict.EQUIVALENT
assert result.distance is None
```

For concrete programs, `AUTO` uses numerical decision diagrams. Use
`bind_parameters` to check particular values or `zero_inputs` to fix selected
program qubits to zero. The numerical verdict applies only to those inputs.
Request `VerificationMethod.ZX` to use ZX on concrete programs. ZX applies the
same tolerance to every assignment. Set `tolerance=0` to compare stored angles
exactly.

For terminal measurements, you can ask whether the programs give the same joint
probabilities for the returned bits on every allowed input. This is a form of
_partial equivalence_ {cite:p}`chenPartialEquivalenceChecking2022`. A phase
change just before measurement in the computational basis leaves these
probabilities unchanged.

```{code-cell} ipython3
from mqt.core.mlir import VerificationRelation

readout = "bit[2] result; result = measure q;"
symbolic_bell = (
    'OPENQASM 3; include "stdgates.inc"; input float[64] theta; '
    "qubit[2] q; h q[0]; cx q[0], q[1];"
)
result = verify(
    symbolic_bell + readout,
    symbolic_bell + "rz(theta) q[0];" + readout,
    relation=VerificationRelation.TERMINAL_PROBABILITIES,
)
assert result.verdict == VerificationVerdict.EQUIVALENT
```

Use `observed_outputs=[(0, 1)]` to check only bit 1 of the first result.
Unselected register bits may be undefined at return. An empty selection checks
all bits. Readout equivalence says nothing about the remaining quantum state.
[ZX readout](mlir/ZX.md#joint-terminal-readout) accepts `zero_inputs` and
requires clean ancillas. Resets and measurement-dependent control give
`UNSUPPORTED`.

Inspect `result.verdict` explicitly. The tolerance applies to normalized
Frobenius distance, which can hide a large error on one input. A sampled
refutation supplies `result.counterexample` in place of a full distance.
Matching samples alone cannot prove equivalence. Numerical uncertainty and
execution limits can give `INCONCLUSIVE`. For `UNSUPPORTED` or `INCONCLUSIVE`,
`result.diagnostic` gives the checker's explanation when available. Use the
verdict to make decisions, as diagnostic wording can change.

For repeated checks, convert to QCO once. Verification borrows QCO programs and
lowers other inputs without optimization. Use separate program objects for
concurrent calls. Set `workers=1` to disable parallel checking within a call.
Numerical verification shares the DD worker budget with sampling. ZX runs on the
calling thread and does not reserve a DD worker. The step and qubit limits do
not bound the time or memory of a single DD operation.

### How the DD checker compares programs

For coherent comparisons, `VerificationMethod.CONSTRUCTION` builds a separate DD
for each program. `VerificationMethod.ALTERNATING` combines gates from one
program with the adjoints of gates from the other in a single DD
{cite:p}`burgholzerAdvancedEquivalenceChecking2021`. Matching gates can then
cancel before either full matrix is built. MQT Core works backward from the
outputs and restricts the resulting comparison to the inputs allowed by
`zero_inputs`. This method requires every wire to be a program qubit.

On larger coherent comparisons, automatic verification can search for a
counterexample while the alternating checker runs. A superposition can reveal a
relative phase that goes unnoticed when testing basis states individually
{cite:p}`burgholzerRandomStimuliGeneration2021`. For example, the identity and Z
gates agree up to phase on each of $\ket{0}$ and $\ket{1}$, but send $\ket{+}$
to orthogonal states.

When some inputs are fixed to zero, the second worker first tries all zeros, all
ones, and all plus on the active free qubits. If none refutes equivalence, it
constructs the two maps on the allowed inputs. Set `max_simulation_samples=0` to
skip the probes.

For terminal readout, the checker compares the measurement effects for the
selected bits. Each effect determines the probability of one joint outcome for
every input. When all inputs are free and the measured wires align up to a
permutation, the checker can instead test whether the product of one program and
the other's adjoint mixes states with different outcomes. These criteria
correspond to Theorems 1 and 2 of {cite:t}`chenPartialEquivalenceChecking2022`.

## Memory and Cache Growth

Decision diagrams share identical nodes through unique tables and reuse computed
results through caches {cite:p}`zulehnerHowEfficientlyHandle2019`. Each unique
table allocates buckets only when a node first uses a qubit level. By default,
that level starts with 64 buckets and grows independently. The matrix-vector
cache starts with 16,384 entries. After garbage collection, it can grow to
accommodate surviving vector nodes when past cache hits indicate reuse.
Automatic growth stops at 1,048,576 entries. Other compute caches keep their
initial capacities.

This policy trades memory for less recomputation. It can slow workloads whose
useful cache entries already fit. The cache ceiling does not bound total package
memory. C++ callers can set the initial unique-table and node-storage sizes with
`dd::DDPackageConfig`. Collection and reset retain grown table capacities. Each
node pool allocates its first slab on demand and zeros fresh entries on
acquisition. Reset keeps the first slab of each used pool.

For short checks, C++ callers can use `dd::Package::compactMatrixCache` to clear
one matrix cache and reduce it from 16,384 to 4,096 buckets. Pass
`dd::Package::MatrixCache::Addition` for sums or
`dd::Package::MatrixCache::Multiplication` for products. A smaller cache saves
memory but can slow down workloads that reuse many distinct results.

## How do Quantum Decision Diagrams Work?

A decision diagram represents a large vector or matrix by splitting it into
smaller parts and sharing repeated parts. Complex edge weights let two parts
share a subgraph even when one is a scalar multiple of the other
{cite:p}`millerQMDDDecisionDiagram2006,niemannQMDDsEfficientQuantum2016`. The
following examples show how this works for quantum states and operations.

:::{dropdown} Background and further reading
Binary decision diagrams share subgraphs to represent Boolean functions
{cite:p}`bryantGraphbasedAlgorithmsBoolean1986,bryantSymbolicBooleanManipulation1992,wegenerBranchingProgramsBinary2000`.
Variants relax the variable order or change the decomposition
{cite:p}`gergovEfficientBooleanManipulation1994,drechslerEfficientRepresentationManipulation1994`,
allow non-Boolean values {cite:p}`baharAlgebraicDecisionDiagrams1993`, or
represent families of sets {cite:p}`minatoZerosuppressedBDDsSet1993`.

For an overview of DDs in quantum computing, see
{cite:p}`willeDecisionDiagramsQuantum2023,willeToolsQuantumComputing2022`. Other
representations use tensor networks {cite:p}`hongTensorNetworkBased2020` or
share states related by local invertible maps
{cite:p}`vinkhuijzenLIMDDDecisionDiagram2021`.

- **Simulation.** Gate-level simulators can represent the state as a DD
  {cite:p}`viamontesImprovingGatelevelSimulation2003`. The cost can depend on
  how the simulator partitions the circuit and orders the operations
  {cite:p}`burgholzerHybridSchrodingerFeynmanSimulation2021,burgholzerSimulationPathsQuantum2022`.
  Other applications include approximation and noise models
  {cite:p}`hillmichApproximatingDecisionDiagrams2022,grurlNoiseawareQuantumCircuit2023`,
  mixed-dimensional circuits {cite:p}`matoMixeddimensionalQuantumCircuit2023`,
  and Hamiltonian simulation {cite:p}`sanderHamiltonianSimulationDecision2023`.
- **Synthesis.** DDs can guide the synthesis of quantum circuits
  {cite:p}`abdollahiAnalysisSynthesisQuantum2006,niemannEfficientSynthesisQuantum2014`,
  reversible circuits
  {cite:p}`soekenSynthesisReversibleCircuits2012,zulehnerOnepassDesignReversible2018,adarshSyReCSynthesizerMQT2022`,
  and qudit state preparation {cite:p}`matoMixeddimensionalQuditState2024`.
- **Verification.** Applications include checking quantum circuits
  {cite:p}`wangXQDDbasedVerificationMethod2008`, verifying synthesis results
  {cite:p}`smithQuantumLogicSynthesis2019`, and comparing dynamic circuits
  {cite:p}`hongEquivalenceCheckingDynamic2021`.
:::

### Representation of Quantum States

First, we review how quantum states are represented using decision diagrams. To
this end, we consider the simple case of a single-qubit system. The state
$\ket{\Psi}$ of such a system is described by two complex-valued, normalized
amplitudes $\alpha_0$ and $\alpha_1$, that is,

```{math}
:label: ssstate
\ket{\Psi} = \alpha_0 \ket{0} + \alpha_1 \ket{1},
```

which is commonly represented as a statevector

```{math}
\ket{\Psi}\equiv \begin{bmatrix} \alpha_0 & \alpha_1	\end{bmatrix}^\top.
```

The vector in {eq}`ssstate` splits into the contributions of the $\ket{0}$ state
($\alpha_0$) and the $\ket{1}$ state ($\alpha_1$):

```{math}
:label: splitting
\bigl(
\overbrace{
\overset{\ket{0}}{\begin{bmatrix} \alpha_0
\end{bmatrix}}
\ \ \
\overset{\ket{1}}{\begin{bmatrix} \alpha_1
\end{bmatrix}}
}^{\ket{\Psi}}
\bigr)^\top.
```

This decomposition is the core of the decision-diagram formalism. The decision
diagram representing $\ket{\Psi}$ has the structure

```{image} _static/dd-figure-01.svg
:alt: One qubit with outgoing edges weighted by its zero and one amplitudes.
:width: 15%
:align: center
```

It consists of a single _node_ with one _incoming edge_ that represents the
entry point in the decision diagram, as well as two _successors_ that represent
the split shown in {eq}`splitting` and end in a _terminal_ node (the black box).
The state's amplitudes are annotated at the respective edges. Edges without
annotations correspond to an edge weight of 1.

````{admonition} Example _(Single-Qubit States)_
:class: tip

Consider the computational basis states $\ket{0}$ and $\ket{1}$. Then, the
corresponding decision diagrams have the structures

```{image} _static/dd-figure-02.svg
:alt: Zero state: only the zero successor has nonzero weight.
:align: center
:width: 8%
```
```{math}
\ket{0}\equiv\begin{bmatrix}1 & 0\end{bmatrix}^\top
```

and

```{image} _static/dd-figure-03.svg
:alt: One state: only the one successor has nonzero weight.
:align: center
:width: 8%
```
```{math}
\ket{1}\equiv\begin{bmatrix}0 & 1\end{bmatrix}^\top
```

In each of the cases, one of the successors ends in the terminal node, while the
other ends in a _zero stub_ (indicated by a black dot)---uncannily resembling
the corresponding vector descriptions.
````

Building off the intuition of a single-qubit state, we can move to larger
systems.

````{admonition} Example _(Multi-Qubit States)_
:class: tip

Consider the following statevector of a three-qubit system:
```{math}
\ket{\Psi} = \begin{bmatrix} \frac{1}{2\sqrt{2}} & \frac{1}{2\sqrt{2}} &  \frac{1}{2} & 0 & \frac{1}{2\sqrt{2}} & \frac{1}{2\sqrt{2}} & \frac{1}{2} & 0\end{bmatrix}^T
```
Then, $\ket{\Psi}$ can be recursively split into equally-sized parts similar to
{eq}`splitting`, i.e.,
```{math}
\overbrace{
\overbrace{\begin{matrix}
\overbrace{\begin{matrix}
\bigl[ \overset{\ket{000}}{
\begin{matrix} \frac{1}{2\sqrt{2}}
\end{matrix} }
& \overset{\ket{001}}{
\begin{matrix} \frac{1}{2\sqrt{2}}
\end{matrix} }
\end{matrix}}^{\ket{00q_0}}
& \overbrace{
\begin{matrix}\overset{\ket{010}}{
\begin{matrix} \frac{1}{2}
\end{matrix}}
& \overset{\ket{011}}{
\begin{matrix} 0
\end{matrix} }
\end{matrix}}^{\ket{01q_0}}
\end{matrix}}^{\ket{0q_1q_0}}
\ \
\overbrace{\begin{matrix}
\overbrace{\begin{matrix}
\overset{\ket{100}}{
\begin{matrix} \frac{1}{2\sqrt{2}}
\end{matrix} }
& \overset{\ket{101}}{
\begin{matrix} \frac{1}{2\sqrt{2}}
\end{matrix} }
\end{matrix}}^{\ket{10q_0}}
& \overbrace{
\begin{matrix} \overset{\ket{110}}{
\begin{matrix} \frac{1}{2}
\end{matrix} }
& \overset{\ket{111}}{
\begin{matrix} 0
\end{matrix} } \bigr]^\top
\end{matrix}}^{\ket{11q_0}}
\end{matrix}}^{\ket{1q_1q_0}}
}^{\ket{q_2q_1q_0}}
```
where $q_2, q_1, q_0 \in \{0, 1\}$. This directly translates to the
decision-diagram formalism:

```{image} _static/dd-figure-04.svg
:alt: Unreduced three-qubit state with repeated branches.
:name: dd-three-qubits
:align: center
:width: 65%
```

Each level of the decision diagram consists of decision nodes with corresponding
left and right successor edges. These successors represent the path that leads
to an amplitude where the local quantum system (corresponding to the _level_ of
the node, annotated here with the labels) is in the $\ket{0}$ (left successor)
or the $\ket{1}$ state (right successor).
````

The diagrams above represent each part of the statevector separately. Merging
redundant subgraphs makes the representation compact.

````{admonition} Example _(Redundancy in Decision Diagrams)_
:class: tip

Observe how, as in the previous example, the left and right successors of the
top-level node (labeled $q_2$) lead to exactly the same structure (highlighted
by dashed rectangles in {ref}`the unreduced diagram <dd-three-qubits>`). As a
result, the whole sub-diagram does not need to be represented twice, i.e.,

```{image} _static/dd-figure-05.svg
:alt: Equal branches of the three-qubit state merged into one subdiagram.
:align: center
:width: 40%
```

The two branches now share one copy of the subdiagram. The root and the terminal
still occupy the same space.
````

Identifying redundancies in these kinds of representations heavily depends on
the use of what is referred to as a _normalization scheme_ for the decision
diagram nodes {cite:p}`niemannQMDDsEfficientQuantum2016`. Such a normalization
scheme makes sure two decision diagram nodes that represent the same
functionality do indeed have the same numerical structure. In computer science,
this property is called _canonicity_.

The most widely used and practically relevant normalization scheme is to
normalize the outgoing edges of a node by dividing both weights by the norm of
the vector containing both edge weights and extracting a common phase into the
incoming edge {cite:p}`hillmichJustRealThing2020`. This normalizes the sum of
the squared magnitudes of the outgoing edge weights to $1$ and is consistent
with quantum semantics, where basis states $\ket{0}$ and $\ket{1}$ are observed
after measurement with probabilities that are squared magnitudes of the
respective weights. MQT Core selects a maximum-magnitude edge (preferring the
left edge when squared magnitudes agree within relative tolerance) and makes its
normalized weight real and nonnegative. The incoming edge retains its complex
phase. Normalization proceeds bottom-up. Complex-number comparisons use the
global tolerance. Recursive addition divides both operands by their largest
component before visiting child nodes and restores that scale on return. This
keeps small basis-state amplitudes from being discarded before the normalized
parent is reconstructed, while making the dominant component exactly one for
subgraph sharing.

Cached vector normalization projects nearly equal or opposite coefficients onto
the corresponding balanced pair before dividing by their norm. For unit-norm
child states, this changes the local vector by at most the absolute tolerance in
Euclidean norm, apart from roundoff. The incoming weight also compensates for
reuse of a stored dominant weight. These steps limit amplification of small
coefficient differences; they do not bound accumulated circuit error.

Floating-point arithmetic makes this canonicity approximate. For vector weights,
MQT Core rounds the magnitude of each real and imaginary part to $0$, $1$, or
$1/\sqrt{2}$ whenever it lies within the absolute tolerance of that value. All
packages share the weights whose parts are both such constants. For other
weights, a package reuses the nearest stored pair of magnitudes if both parts
match within tolerance. Rounded constants must match exactly. Ties favor the
smaller real magnitude, then the smaller imaginary magnitude. An edge encodes
both signs, so negation and conjugation need no lookup.

The default tolerance is $2^{-42}$ (1024 times double-precision machine
epsilon). The numeric index hashes square cells of the plane without rounding
stored values. C++ callers can set a positive, normal global tolerance with
{cpp-api:func}`dd::ComplexNumbers::setTolerance`. A smaller tolerance can reduce
error amplification in small subproblems, but may also prevent sharing of nearly
equal subgraphs. Neither tolerance choice guarantees polynomial DD size for a
circuit. Set the tolerance before creating packages. Existing decision diagrams
keep their stored weights.

Within a package, C++ `dd::Edge::operator==` compares the node and the stored
weight by identity. Use `a.approximatelyEquals(b)` to compare weights within the
DD tolerance on the same node. Neither comparison checks whether diagrams from
different packages represent the same map.

````{admonition} Example _(Normalization of Decision Diagrams)_
:class: tip

Considering the decision diagram from the previous example, this results in the
following _normalized_ and _reduced_ decision diagram:

```{image} _static/dd-figure-06.svg
:alt: Normalized state with shared subdiagrams and conditional amplitudes.
:align: center
:width: 35%
```

The first two levels ($q_2$ and $q_1$) of the above diagram naturally encode
that the respective qubits have a $50/50$ chance to be in $\ket{0}$ and
$\ket{1}$ (since $\vert1/\sqrt{2}\vert^2 = 0.5$). Meanwhile, the bottom level
($q_0$) encodes that the probability of $q_0$ depends on the state of $q_1$. If
$q_1$ is in the $\ket{0}$ state (following the left successor), then $q_0$ has
probability $0.5$ for both $\ket{0}$ and $\ket{1}$. If $q_1$ is in the $\ket{1}$
state (following the right successor), it is guaranteed that the remaining qubit
is in the $\ket{0}$ state.
````

A statevector DD recursively halves the vector and shares redundant subgraphs.
This representation has the following properties:

- Decision diagrams can be initialized in their compact form (as, for example,
  shown in the last example above). There is no need to create the maximally
  large decision diagram (as shown, for example, in
  {ref}`the unreduced diagram <dd-three-qubits>`) at any point in a calculation.
- Determining a particular amplitude of the represented state corresponds to
  multiplying the edge weights along a single-path traversal from the top edge
  of the decision diagram (called its _root_) to a terminal node.
- The _size_ of a DD counts distinct nodes. MQT Core's `size()` includes the
  terminal. Subtract one when comparing with a count of nonterminal nodes.
- Any product state naturally has a decision diagram consisting of a single node
  per site. However, a compact DD does not correlate with the state being
  trivial. Even entangled states such as the _GHZ state_ or the _W state_ have
  decision diagrams whose size (that is, the number of nodes) is linear in the
  number of qubits.
- The worst-case size, for states without redundancy, is exponential in the
  number of qubits. More specifically, a maximally large decision diagram has
  $1+2^1+2^2+\dots+2^{n-1} = 2^n-1$ nonterminal nodes.
- To reduce visual clutter in illustrations of decision diagrams, edge weights
  are commonly not explicitly annotated, but their magnitude and phase are
  reflected in the thickness and the color of the respective edge. In addition,
  to make the correspondence of the individual levels in a decision diagram to a
  system's qubits more explicit, the nodes are frequently annotated with the
  qubit's index as an identifier. See
  {cite:p}`willeVisualizingDecisionDiagrams2021` for further details on common
  techniques for visualization of decision diagrams.

### Representation of Quantum Operations

Quantum operations are fundamentally described by complex-valued matrices.
Matrix decision diagrams are a natural extension to vector decision diagrams by
an additional dimension. To this end, consider the base case of a $2\times 2$
matrix $U$, that is,

```{math}
U &= \begin{bmatrix}
U_{00} & U_{01} \\ U_{10} & U_{11}
\end{bmatrix} = U_{00} \ket{0}\!\bra{0} + U_{01} \ket{0}\!\bra{1} + U_{10} \ket{1}\!\bra{0} + U_{11} \ket{1}\!\bra{1} .
```

Then, the decision diagram representing this matrix has the structure

```{image} _static/dd-figure-07.svg
:alt: Matrix DD with four successors in row-major order.
:align: center
:width: 35%
```

which again resembles the general structure of the matrix. Note that $U_{ij}$
can be interpreted as the transformation of $\ket{j}$ to $\ket{i}$.

````{admonition} Example _(Single-Qubit Operations)_
:class: tip

The following shows decision diagram representations for selected single-qubit
operations:

```{image} _static/dd-figure-08.svg
:alt: DDs for single-qubit gates with common factors on the root edge.
:align: center
:width: 65%
```

The last equivalence demonstrates how a common factor between the edge weights
can be pulled out and attached to the incoming (root) edge.
````

The generalization to larger matrices works analogously to the vector case. To
construct the decision diagram representing a matrix, the matrix is recursively
divided into quarters, and the four elements correspond to the four successors
of the node to represent that split. As for vector decision diagrams, a
normalization scheme makes the representation canonical so equivalent subgraphs
can be shared. MQT Core picks the largest outgoing weight by magnitude. It keeps
the leftmost candidate when squared magnitudes agree within relative tolerance.
It divides the outgoing weights by the selected weight and moves that factor to
the incoming edge.

The root edge stores the matrix's overall scale. For example, the root of
$H^{\otimes 128}$ has weight $2^{-64}$. MQT Core retains such small root values
in a separate index. By default, root components within tolerance of $1$ or
$1/\sqrt{2}$ in magnitude round to those constants. Internal coefficients use
the same tolerance as vector weights, so small local entries may become zero.
C++ callers can enable `DDPackageConfig::exactMatrixWeights` to preserve
distinct matrix weights at the root and on internal edges. Arithmetic still
rounds to double precision.

Normalization removes a common power-of-two scale before computing squared
magnitudes and divisions, then retains the original root weight. This avoids
losing the global scale during normalization, but intermediate and final values
must still fit the floating-point representation.

````{admonition} Example _(Matrix Decision Diagrams)_
:class: tip

Consider the maximally-entangling two-qubit $R_{xx}$ rotation represented by the
matrix

```{math}
R_{xx} \Bigl(\theta = \frac{\pi}{2} \Bigl) = \frac{1}{\sqrt{2}}\begin{bmatrix}
1 & 0 & 0 & -i \\
0 & 1 & -i & 0 \\
0 & -i & 1 & 0 \\
-i & 0 & 0 & 1
\end{bmatrix}.
```

This matrix is equivalent to blocks of $2 \times 2$ matrices corresponding to
the identity $I$ and the Pauli-$X$ matrix, i.e.,

```{math}
:label: rxxmat
R_{xx} \Bigl(\theta = \frac{\pi}{2} \Bigl) = \frac{1}{\sqrt{2}}\begin{bmatrix}
I & -iX \\
-iX & I
\end{bmatrix}.
```

The corresponding (already reduced) decision diagram has the following
structure:

```{image} _static/dd-figure-09.svg
:alt: Rxx rotation sharing identity and Pauli-X submatrices.
:align: center
:width: 40%
```

The two diagonal quadrants in {eq}`rxxmat` share the identity subdiagram. The
two off-diagonal quadrants share the $X$ subdiagram. MQT Core also omits
identity levels {cite:p}`sanderStrippingQuantumDecision2024`, so a DD stored in
the package can have fewer nodes than this illustration. A matrix with only a
terminal represents a scalar multiple of the identity.
{py:meth}`~mqt.core.dd.MatrixDD.is_identity` ignores global phase by default, so
it accepts $iI$ and rejects $2I$.
````

Again, some interesting properties to point out:

- Just as in the vector case, it is always possible to work with the reduced
  form of matrix decision diagrams right away, that is, without ever
  constructing the exponentially-sized, maximally-large diagram.
- A maximally-large matrix decision diagram for $n$ qubits has
  $\sum_{i=1}^n 4^{i-1} = \frac{(4^n -1)}{3}$ nonterminal nodes.
- Decision diagrams are not limited to local interactions. Even long-range
  interactions between arbitrary qubits typically produce compact
  representations as decision diagrams. For example, any two-qubit interaction
  between arbitrary qubits can be represented as a decision diagram with at most
  $1+4(n-1)$ nodes---an exponential reduction.
- Decision diagrams are not limited to two-qubit interactions either. For
  example, controlled quantum gates with arbitrarily many controls (such as the
  multi-controlled Toffoli gate) give rise to decision diagrams with a linear
  number of nodes.

### Fundamental Operations on Decision Diagrams

DD operations recursively split computations along the graph structure and cache
shared subproblems. Sections 3.1 and 3.2 of
{cite:t}`willeDecisionDiagramsQuantum2023` describe this approach for Kronecker
products, addition, and multiplication. The examples use vectors, but the same
recursive approach extends to matrices.

Use vectors with the same number of qubits for addition, inner products, and
fidelity. If two nonzero vectors have different widths, Python raises
`ValueError` and C++ reports a fatal error. An all-zero vector reduces to a
single terminal that these operations accept at any width. The state $\ket{0}$
has amplitude one at index zero and retains its qubit.

#### Kronecker Product

The Kronecker product is necessary to create product states and to chain
together local operations. For vectors, it can be expressed as

<!-- prettier-ignore -->
```{math}
:label: kronecker
\ket{\Psi} \otimes \ket{\Phi} = \begin{bmatrix}
\Psi_{0} \ket{\Phi} \\
\Psi_{1} \ket{\Phi}
\end{bmatrix}
= \begin{bmatrix}
\Psi_{0} \begin{bmatrix} \Phi_0 \\ \Phi_1 \end{bmatrix} \\
\Psi_{1} \begin{bmatrix} \Phi_0 \\ \Phi_1 \end{bmatrix}
\end{bmatrix}.
```

The DD Kronecker product replaces the nonzero terminal edges of the first
diagram with the root edge of the second, multiplying their weights. For the
example above:

```{image} _static/dd-figure-10.svg
:alt: Kronecker product replacing terminal edges with the second DD.
:align: center
:width: 60%
```

As such, its complexity is linear in the number of nodes of the first decision
diagram.

#### Addition

Standard vector addition can be recursively broken down according to

<!-- prettier-ignore -->
```{math}
:label: addition
\ket{\Psi} + \ket{\Phi} = \begin{bmatrix} \Psi_0 \\ \Psi_1 \end{bmatrix} + \begin{bmatrix} \Phi_0 \\ \Phi_1 \end{bmatrix} = w \begin{bmatrix} \alpha_0  \\ \alpha_1 \end{bmatrix} + w' \begin{bmatrix} \alpha'_0 \\ \alpha'_1 \end{bmatrix} = \begin{bmatrix} w \alpha_0 + w' \alpha'_0 \\ w \alpha_1 + w' \alpha'_1 \end{bmatrix},
```

where $w$ and $w'$ are common factors of the terms in $\ket{\Psi}$ and
$\ket{\Phi}$, respectively.

In the decision-diagram formalism, this corresponds to a simultaneous traversal
of both decision diagrams from their roots to the terminal (multiplying edge
weights along the way until the individual amplitudes are reached) and back
again (accumulating the results of the recursive computations). More precisely,

```{image} _static/dd-figure-11.svg
:alt: Addition recursively combining corresponding weighted successors.
:align: center
:width: 70%
```

where the dashed nodes represent the respective successor decision diagrams. The
cost depends on the distinct weighted subproblems and the resulting DD. Even two
compact inputs can produce an exponentially large sum because addition can
remove common factors {cite:p}`vinkhuijzenLIMDDDecisionDiagram2021`. The
[product-state example](#compact-inputs-can-have-a-large-sum) illustrates the
effect on the node count.

#### Matrix-Vector Multiplication

A nonzero vector must cover every qubit the matrix acts on. Omitted matrix
levels act as the identity. If the vector is too short, Python's
{py:meth}`~mqt.core.dd.DDPackage.matrix_vector_multiply` raises `ValueError`. In
C++, violating this precondition is a fatal error. For inputs of unknown width,
check `matrix.checkWidth(vector.minWidth())` before calling
`dd::Package::multiply` or `dd::Package::applyOperation` with a nonzero vector.

For one qubit, matrix-vector multiplication takes the form

```{math}
:label: multiplication
U\ket{\Psi} = \begin{bmatrix} U_{00} & U_{01} \\
U_{10} & U_{11} \end{bmatrix} \begin{bmatrix} \Psi_0 \\ \Psi_1 \end{bmatrix}
 = w \begin{bmatrix} u_{00} & u_{01} \\
u_{10} & u_{11} \end{bmatrix} w' \begin{bmatrix} \alpha_0 \\ \alpha_1 \end{bmatrix} = ww' \begin{bmatrix} u_{00} \cdot \alpha_0 + u_{01} \cdot \alpha_1 \\
u_{10} \cdot \alpha_0 + u_{11} \cdot \alpha_1 \end{bmatrix}.
```

Each step requires four smaller multiplications and two additions, as shown in
Figure 4 of {cite:t}`zulehnerAdvancedSimulationQuantum2019`.

```{image} _static/dd-figure-12.svg
:alt: Matrix-vector product combining each matrix row with the vector.
:align: center
:width: 90%
```

The dashed nodes represent the corresponding successor diagrams. Runtime depends
on the distinct weighted subproblems, intermediate additions, and output size.
Cache reuse can reduce repeated work; compact input DDs alone do not guarantee a
compact result.

#### Inner Product

Computing the inner product of two vectors can be recursively broken down
according to

<!-- prettier-ignore -->
```{math}
:label: innerproduct
\langle\Psi \vert \Phi\rangle = \begin{bmatrix} \Psi^*_0 & \Psi^*_1 \end{bmatrix} \begin{bmatrix} \Phi_0 \\ \Phi_1 \end{bmatrix}
= w^* \begin{bmatrix} \alpha^*_0 & \alpha^*_1 \end{bmatrix} w' \begin{bmatrix} \alpha'_0 \\ \alpha'_1 \end{bmatrix} = w^*w' (\alpha^*_0 \alpha'_0 + \alpha^*_1 \alpha'_1)
```

This implies that the inner product boils down to two smaller inner product
computations and adding the results. As with the matrix-vector multiplication,
this is done recursively for each level of the decision diagram. In the
decision-diagram formalism, this has the following form

```{image} _static/dd-figure-13.svg
:alt: Inner product conjugating the first vector and summing paired branches.
:align: center
:width: 70%
```

The recursion visits pairs of subdiagrams and reuses cached results. Its cost
depends on the pairs visited and cache reuse, rather than only the size of the
larger input.

### Check the algebra with complex amplitudes

The same operations can be compared directly with NumPy. A nonsymmetric matrix
makes row/column mistakes visible, while complex amplitudes exercise conjugation
and phase handling.

```{code-cell} ipython3
matrix = np.array([[0.6, -0.8], [0.8, 0.6]], dtype=complex)
state = np.array([1, 1j], dtype=complex) / np.sqrt(2)
other = np.array([0, 1], dtype=complex)
package = DDPackage(1)
state_dd = package.from_vector(state)
other_dd = package.from_vector(other)
matrix_dd = package.from_matrix(matrix)
product = package.matrix_vector_multiply(matrix_dd, state_dd)
np.testing.assert_allclose(product.get_vector(), matrix @ state)
np.testing.assert_allclose(package.inner_product(state_dd, other_dd), np.vdot(state, other))
np.testing.assert_allclose(package.vector_add(state_dd, other_dd).get_vector(), state + other)
with np.printoptions(precision=3, suppress=True):
    print("Matrix-vector product:", np.asarray(product.get_vector()))
    print("Inner product:", package.inner_product(state_dd, other_dd))
```

### Compact inputs can have a large sum

Both inputs below are product states with one nonterminal node per qubit. Their
sum needs many more nodes. The public `size()` includes the terminal; subtract
one when reporting nonterminal nodes.

```{code-cell} ipython3
print("Qubits | Left nodes | Right nodes | Sum nodes")
for n in (4, 6, 8):
    package = DDPackage(n)
    left = np.ones(1, dtype=complex)
    right = left.copy()
    for j in range(n):
        left = np.kron(left, [1, 1]) / np.sqrt(2)
        angle = 0.2 + 0.031 * j
        right = np.kron(right, [np.cos(angle), np.sin(angle)])
    left_dd = package.from_vector(left)
    right_dd = package.from_vector(right)
    result_dd = package.vector_add(left_dd, right_dd)
    np.testing.assert_allclose(result_dd.get_vector(), left + right, atol=1e-10)
    print(n, left_dd.size() - 1, right_dd.size() - 1, result_dd.size() - 1, sep=" | ")
```
