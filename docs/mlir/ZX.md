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
