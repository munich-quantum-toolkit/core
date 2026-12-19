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

Use `mlir::zx::verify(left, right)` to compare two coherent QCO functions for
every quantum input and every real assignment of their parameters. Link
`MLIRZXVerification` and include `mqt/Dialect/ZX/Verification/Verification.h`.
Both functions must satisfy the [QCO to ZX conversion](Conversions.md#qco-to-zx)
and have the same number of qubits. Qubits correspond by position. The sets of
parameter IDs must match, including unused parameters. Their declaration order
can differ.

For example, $H R_Z(\theta) H$ and $R_X(\theta)$ agree exactly. Replacing
$R_Z(\theta)$ with $P(\theta)$ adds the global phase $e^{i\theta/2}$. The
checker distinguishes these cases even when the parameter values are unknown. It
uses exact phases, so even a small synthesis error can change the verdict.

| `mlir::qco::VerificationVerdict` | Meaning                                                                                               |
| -------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `Equivalent`                     | The functions agree exactly. Require this result if the function may later be controlled.             |
| `EquivalentUpToGlobalPhase`      | The functions agree up to a global phase that may depend on the parameters.                           |
| `NotEquivalent`                  | For some assignment, the functions differ even up to global phase.                                    |
| `Unsupported`                    | Conversion failed or the interfaces differ.                                                           |
| `Inconclusive`                   | The proof is incomplete, the rewrite budget ran out or the miter exceeded the scalar or phase bounds. |

The checker joins corresponding outputs to form the **miter** $L^\dagger R$ and
simplifies it. Straight wires with matching indices give the identity up to the
remaining scalar. A direct wire between different indices or a Hadamard edge
between boundaries refutes equivalence. If spiders remain and each touches both
boundaries, a relative phase or a controlled sign in a local basis also rules
out a scalar identity. More general residual graphs can remain inconclusive. The
optional third argument limits successful rewrites and defaults to 100,000.

To inspect the product directly, call `mlir::zx::buildMiter(left, right)` on two
ZX diagrams. The input counts, output counts and parameter sets must match. The
returned diagram belongs to the right MLIR context. Both source diagrams remain
unchanged. Failure produces a diagnostic and a null handle. This operation also
accepts nonunitary diagrams, for which an identity product alone cannot
establish equality.
