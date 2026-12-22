---
tocdepth: 3
---

```{include} Dialects/ZXDialect.md

```

## Simplify a diagram

Use `mlir::zx::simplifyZX` on a verified diagram, for example after
[lowering a QCO function](Conversions.md#qco-to-zx). Link `MLIRZXTransforms` and
include `mqt/Dialect/ZX/Transforms/Simplify.h`.

The simplifier preserves the full linear map, including global phase and
normalization, for every value of the declared parameters. For example, each of
the following two Hadamard edges contributes a factor of $1/\sqrt{2}$. Their
signs cancel. Removing both edges therefore decreases `sqrt2_pow` by two, and
the two isolated zero-phase spiders then contribute a factor of two each. The
result is the scalar one.

```text
zx.diagram sqrt2_pow -2 {
  %a = zx.z
  %b = zx.z
  zx.edge %a - H - %b
  zx.edge %b - H - %a
}
```

The rules fuse adjacent spiders, remove identities and loops, commute Pauli
phases, and combine equal parities. Local complementation and pivoting eliminate
internal Clifford spiders. To limit graph growth, local complementation requires
at most eight neighbors. Pivoting allows eight per endpoint in addition to the
pivot edge. The simplifier skips rewrites whose scalar or phase would overflow.

`simplifyZX(diagram, maxRewrites)` changes the diagram in place. Success means
that no rule applies. A negative budget or exhaustion before convergence returns
failure. Each completed rewrite preserves the map, so you can resume with
another call. Different diagrams can represent the same map even after
simplification.

## Check exact equivalence

Use [program verification](../dd_package.md#verify-a-compiled-program) to
compare compiler inputs. Automatic selection chooses ZX when either input
declares a named `f64` angle and neither input has explicit bindings. Parameter
IDs must match even for unused angles. The checker uses `mqt.input_id` when
present and otherwise the input name.

Program verification follows
[direct calls and counted loops](Conversions.md#qco-to-zx). It also accepts
circuit entries with scalar allocations, fixed-size registers or static sites.
Register indices can be constants or loop induction variables. For example, the
following OpenQASM program applies $R_X(\theta)$ to qubits 1 and 3 for every
real $\theta$.

```openqasm3
OPENQASM 3;
include "stdgates.inc";
input float[64] theta;
gate g(a) p { h p; rz(a) p; h p; }
qubit[4] q;
for int i in [1:2:3] { g(theta) q[i]; }
```

ZX uses the same input and output layouts as DD verification to preserve source
slots and routing permutations. The programs can use different numbers of
ancillas. For example, a compiler can copy a data bit into a clean ancilla with
a CNOT, apply $R_Z(\theta)$ to the ancilla and undo the CNOT. This implements
$R_Z(\theta)$ on the data qubit and returns the ancilla to zero, even on a
superposition.

The layout distinguishes ancillas from program qubits. Without a layout, an
extra circuit wire counts as a program input. When recompiling a
[mapped Qiskit circuit](qiskit.md#transpiler-layouts), supply a target so the
compiler can preserve the input and output mapping.

Use `zero_inputs` to initialize selected program qubits to zero. The proof
covers every state of the remaining inputs and every real assignment of the
parameters. Coherent verification still compares every program output. For
example, fixing a CNOT control to zero makes the gate act as the identity, but
applying X to that control changes the output.

Bind parameters for branches or other control flow. Computing angles from an
induction variable is outside the supported angle arithmetic.

ZX runs on the calling thread and reports no numerical distance. Leave the
tolerance at its default or set it to zero. A custom positive tolerance gives
`Unsupported`. For an unsupported or inconclusive result, check the optional
`diagnostic` field. Compilation errors also include this explanation when
available.

For example, [angle conversion](Conversions.md#qco-to-zx) reports an unresolved
denominator for `rz(theta / 2)`. For a check over all real parameters, you can
rewrite both programs using the same input $t$ with $\theta = 2t$. Then
`rz(theta / 2)` becomes `rz(t)` and `rz(theta)` becomes `rz(2 * t)`. Apply the
substitution to every use of $\theta$, including global phases.

Each side has its own step and call-depth limits. Each executed block entry and
non-terminator operation costs one step, including calls and loop iterations.
The miter, trace, parameter assignments and ancilla checks share a limit of
100,000 units. Each rewrite, residual assignment and parameter coefficient added
while summing a residual costs one unit. Set `max_zx_rewrites` in Python or
`VerificationOptions::maxZXRewrites` in C++ to adjust it.

To compare QCO functions in C++, link `MLIRQCOVerification` and include
`mqt/Dialect/QCO/Utils/Verification.h`. Call
`mlir::qco::verify(left, right, {.method = mlir::qco::VerificationMethod::ZX})`
for an exact comparison. The functions must belong to valid modules and have the
same number of program qubits. Check that the call succeeded before reading the
verdict.

For example, $H R_Z(\theta) H$ and $R_X(\theta)$ agree exactly. Replacing
$R_Z(\theta)$ with $P(\theta)$ adds the global phase $e^{i\theta/2}$. The
checker distinguishes these cases even when the parameter values are unknown. It
uses exact phases, so even a small synthesis error can change the verdict.

| `mlir::qco::VerificationVerdict` | Meaning                                                                                               |
| -------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `Equivalent`                     | The functions agree exactly. Require this result if the function may later be controlled.             |
| `EquivalentUpToGlobalPhase`      | The functions agree up to a global phase that may depend on the parameters.                           |
| `NotEquivalent`                  | For some assignment, the functions differ even up to global phase.                                    |
| `Unsupported`                    | Conversion failed, the interfaces differ or an ancilla does not return to zero.                       |
| `Inconclusive`                   | The proof is incomplete, the rewrite budget ran out or the miter exceeded the scalar or phase bounds. |

When neither circuit uses ancillas, the checker first compares the lowered
graphs in order. Matching graphs with aligned outputs need no rewrites. A
difference in the scalar phase alone gives `EquivalentUpToGlobalPhase` for a
coherent comparison. Projecting out ancillas requires a cleanup proof.

Otherwise, the checker joins corresponding outputs to form the **miter**
$L^\dagger R$ and simplifies it. Straight wires with matching indices give the
identity up to the remaining scalar. A direct wire between different indices or
a Hadamard edge between boundaries refutes equivalence. If spiders remain and
each touches both boundaries, a relative phase or a controlled sign in a local
basis also rules out a scalar identity.

For harder graphs, the checker joins matching inputs and outputs of the miter
and simplifies again. This computes the trace. For isometries on $n$ free
inputs, $|\operatorname{tr}(L^\dagger R)| = 2^n$ exactly when the functions
agree up to global phase. If the graph reduces to a scalar of this magnitude,
its phase distinguishes the two positive verdicts.

Even when spiders remain, a strict upper bound on the trace magnitude for some
parameter assignment refutes equivalence. When the bound is insufficient, the
checker can sum a [small residual graph](#summing-a-residual-graph) exactly.
Otherwise, it tries setting all parameters to $\pi$, $\pi/2$ and $\pi/4$. If
every remaining parameter coefficient is divisible by eight, the first two
assignments give the same phases. The checker halves the assignments and repeats
this step while the coefficients share another factor of two. For example,
$R_X(8\theta)$ agrees with the identity up to phase at every multiple of
$\pi/4$, yet it flips a qubit at $\theta = \pi/8$. Agreement at all three
assignments leaves the result `Inconclusive`.

To inspect the product directly, link `MLIRZXVerification`, include
`mqt/Dialect/ZX/Verification/Verification.h` and call
`mlir::zx::buildMiter(left, right)` on two ZX diagrams. The input counts, output
counts and parameter sets must match. The returned diagram belongs to the right
MLIR context. Both source diagrams remain unchanged. Failure produces a
diagnostic and a null handle. This operation also accepts nonunitary diagrams,
for which an identity product alone cannot establish equality.

### Clean ancillas

For each program, the checker prepares each ancilla in $|0\rangle$ and projects
its routed output onto $|0\rangle$. The resulting maps $A$ and $B$ on the
program qubits cannot increase norms. For $d = 2^n$ allowed input basis states,

$$
|\operatorname{tr}(A^\dagger B)| \le \|A\|_F \|B\|_F \le d.
$$

Reaching $d$ proves equality up to phase and rules out leakage from either
program. A smaller overlap can also mean that an ancilla did not return to zero.
Before reporting a mismatch, ZX checks that each map with ancillas satisfies
$\operatorname{tr}(A^\dagger A)=d$ for every parameter assignment. Proven
leakage gives `Unsupported`, even for identical programs. An unfinished proof
gives `Inconclusive`.

### Joint terminal readout

Use `VerificationRelation.TERMINAL_PROBABILITIES` to compare the joint
distribution of the selected bits for every input and parameter assignment. A
final phase rotation leaves the distribution unchanged. Moving it before a
Hadamard can change the probabilities.

The checker matches returned bits by result position, register name and bit
index. It follows measurements on physical wires through register stores and
loads. Every returned bit must be defined, even when selecting a subset. A
measured wire cannot feed a later gate. As for coherent ZX verification,
ancillas must return to zero. Use numerical verification if a program discards
ancillas without restoring them.

With fixed inputs, two programs can agree on each bit separately and disagree on
the joint distribution. For example, a Bell pair yields only 00 or 11, whereas
measuring two independent $|+\rangle$ states gives all four outcomes.

For each program map $A$ and outcome $y$, let $\Pi_y$ select the output rows
that report $y$. ZX keeps one open wire in $A^\dagger \Pi_y A$ for each selected
bit that adds a constraint. For example, if both programs copy one measurement
to several destinations, one wire suffices for all those copies. This represents
the entire collection of effects as one vector $E$, without enumerating
outcomes. The other indices are the row and column on the free inputs. Two
vectors $E$ and $F$ agree exactly when

$$
\langle E,E\rangle = \langle E,F\rangle = \langle F,F\rangle.
$$

These inner products are real and nonnegative. Their common value may depend on
the parameters. A direct match of the simplified graphs up to a scalar also
suffices because each collection of effects sums to the identity. Both proofs
require a separate [cleanup check](#clean-ancillas) for any ancillas.

With all inputs free, ZX uses a single comparison. For maps $L$ and $R$, form
$M = (R L^\dagger)^T$ by joining the input wires. Each entry connects a right
output basis state to a left one. A plain edge between Z spiders keeps only
entries whose corresponding measured bits agree. Applying all these constraints
gives $N$. The checker compares

$$
\operatorname{tr}(M^\dagger N) = \|N\|_F^2 \leq \|M\|_F^2 \leq d
$$

with the input dimension $d$. Equality means that $R L^\dagger$ maps each joint
outcome subspace to the corresponding one. This proves equality of the joint
probabilities without enumerating outcomes. The same bound holds for projected
maps, so equality also proves that all ancillas return to zero. A smaller
overlap requires the [cleanup checks](#clean-ancillas) above.

If this comparison is inconclusive and each selected bit measures the same
logical wire on both sides, the checker can reuse $M$. Proving that $M$ is the
identity up to global phase also proves equality of the joint probabilities. A
difference between the coherent maps alone cannot refute readout equivalence.

### Bounding the trace

Each spider sums over two bit values. Each Hadamard edge contributes a sign and
a factor of $1/\sqrt{2}$. The triangle inequality gives an upper bound from
these counts and the diagram scalar. Attaining it for every binding would
require all terms to agree in phase. A remaining Hadamard interaction or a
nonzero relative phase rules this out after simplification.

To tighten the bound, the checker selects non-Clifford spiders and reserves a
distinct outside neighbor for each. Each new neighbor must be absent from all
earlier selections and their neighborhoods. This gives a triangular binary
matrix with unit diagonal, so the outside bits induce uniformly distributed
parities on the $k$ selected spiders.

Summing the selected bits first gives the Walsh transform of the phases and
internal edge signs, indexed by those parities. By Parseval's identity its mean
squared magnitude is $2^k$. Its mean magnitude is therefore at most $2^{k/2}$,
saving a factor of $\sqrt{2}$ per selected spider without enumerating bit
strings. Equality requires a constant transform magnitude and hence zero
autocorrelation at every nonzero shift. Flipping all selected bits gives an
autocorrelation proportional to a product of cosines of the spider phases at
even internal degree and sines at odd internal degree. Non-Clifford phases admit
a common assignment where every factor is nonzero, making the bound strict.

### Summing a residual graph

Some controlled gates leave many spiders but very few independent bits. Summing
a zero-phase spider connected by Hadamard edges gives a factor of two when its
neighbors have even parity and zero otherwise. A phase of $\pi$ requires odd
parity instead. The checker applies these constraints to a set of mutually
nonadjacent spiders and enumerates only the remaining independent choices. For
example, comparing two doubly controlled phase gates can leave 31 spiders but
only nine independent bits.

Opposite contributions cancel. If the remaining terms have a common constant
phase up to sign, factoring it out leaves a Laurent polynomial in the parameter
phases. Only a single nonzero term can have constant nonzero magnitude. With two
or more terms, the difference between the largest and smallest exponent vectors
in lexicographic order contributes a unique nonzero term to the squared
magnitude. For a single term, the checker compares its magnitude with the trace
target and includes its sign and the diagram scalar when determining global
phase.

The checker can sometimes see both extreme terms without enumerating paths.
Treat each exact binary radian offset as an integer multiple of a common dyadic
unit $d$. This adds one exponent to the parameter vector. By the
Lindemann–Weierstrass theorem, $e^{i d}$ is transcendental for nonzero dyadic
$d$. A nonzero polynomial with algebraic coefficients cannot vanish at this
value.

If every constant spider is non-Pauli and no two constant spiders are adjacent,
each extreme fixes every bit with a nonzero exponent vector. Each remaining bit
independently contributes $1 \pm e^{i\alpha}$, which cannot vanish. If any
exponent vector is nonzero, the two extremes are distinct. Their difference
occurs exactly once in the squared magnitude of the trace. Its coefficient
survives, ruling out equivalence even up to global phase.

Both checks handle at most 64 spiders. Enumeration also needs at most 12
independent bits after parity elimination. Larger graphs and incompatible
constant phases can still use the existing refutation checks.

If these checks leave a closed trace undecided, the verifier can retry with
additional parity reductions. To limit edge growth during pivoting, it skips
this retry when the trace has more than 128 edges per qubit on average. It can
XOR a shorter even-parity constraint into a longer one when the shorter has at
least three bits and at most one is absent from the longer constraint. This
removes more edges than it adds. When no rule applies, the verifier raises the
degree limit for local complementation, pivoting and parity reductions from 8 to
16 and then to 32. All attempts share the original rewrite budget.
