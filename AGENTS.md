# MQT Core Agent Guide

Read the relevant sections of the [development policy](docs/development.md) and
[AI usage policy](docs/ai_usage.md). Follow repository policy first, then the
configuration that enforces it, then explicitly adopted upstream guidance.
Existing code may reflect an older decision.

## Scope and design

- Inspect the working tree and preserve user changes. Keep review and audit
  requests read-only unless the user asks for changes. Complete authorized work
  through validation. Ask only about consequential ambiguity or work outside
  scope. If blocked, cite the constraint and finish independent work.
- Start from the public workflow. Trace inputs through transformations and
  export to actual consumers, including failures and resource lifetimes.
  Preserve released APIs, explicit commitments, and deliberate support limits
  unless authorized to change them. Check which constraints come only from an
  unreleased design, mock, or example.
- Fix the cause where the necessary information is available. Before adding a
  check, adapter, or cleanup pass, try preventing the problem at its source. For
  shared code, check each consumer in isolation for unnecessary private headers,
  libraries, or optional imports.
- After a substantial change, reassess the whole design. What became redundant?
  What still accounts for most of the complexity? Test the strongest simpler
  alternative against a real caller. Continue while a feasible check could
  materially change the decision within scope. Keep the current design when
  alternatives offer no clear benefit.

## C++ and MLIR

Public headers live in `include/mqt-core/`, implementations in `src/`, and
compiler code in `mlir/`. Follow the [C++ policy](docs/development.md#c-choices)
and [MLIR policy](docs/development.md#mlir), including in bindings.

- Use C++20, `#pragma once`, direct includes, and C typedefs such as `size_t`
  without `std::`. Do not use C-style casts, including casts to `void`.
  Generally give non-public data members a trailing underscore.
- Use LLVM streams and buffers for I/O, `StringRef` for borrowed text, and
  synchronized diagnostics for concurrent logging. No STL stream headers, even
  in tests. Preserve deterministic output regardless of pointer values or
  container iteration order.
- Check upstream MLIR before adding operations, interfaces, traits, conversions,
  or utilities. Reuse folding, canonicalization, and analyses. Prefer LLVM data
  structures and methods when they simplify code or avoid work. In the `mlir`
  namespace, use names imported by `mlir/Support/LLVM.h` unqualified and include
  the defining headers.
- Use `moduleOp` for module handles. Copy MLIR `Value` handles and range views.
  Never add `const` to these, `Operation`, `Block`, `Region`, `ModuleOp`, or
  typed operation wrappers, even through `const auto`. Omit top-level `const` on
  by-value parameters. Keep ordinary C++ objects const-correct.
- Trace IR contracts beyond TableGen through builders, verifiers, interfaces,
  passes, and consumers. Verifiers own operation invariants. Conversions and
  exporters diagnose unsupported input without emitting partial success. Failed
  rewrite matches leave IR unchanged. Passes must handle valid IR without
  crashing and produce verifiable IR on success.
- At public QCO boundaries, run ordinary MLIR verification before
  [`qco::verifyLinearity`](docs/development.md#linear-quantum-values). Rewrites
  on valid QCO IR can rely on exactly one use per qubit or qubit tensor without
  extra guards. The verifier checks positional wire correspondence separately.
- On major LLVM/MLIR upgrades, revisit the MLIR policy and `mlir/.clang-tidy`.

## Python and bindings

- Preserve lazy imports for optional SDKs. Fix Ruff and ty findings at the
  source unless a documented exception is necessary.
- Change nanobind declarations and docstrings in `bindings/`. After every
  binding change, run `uvx nox -s stubs` and inspect the affected signatures and
  documentation, including constructors, in `python/mqt/core/`. Never hand-edit
  generated `.pyi` files.

## Tests

Follow the [testing priorities](docs/development.md#testing-priorities). When
coverage is missing, extend a small existing workflow first. Check observable
results with an independent oracle and assert required resource bounds. Exact
IR, chosen layouts, and operation counts need a contract reason.

- Test native semantics once in C++. Use Python for SDK integration, binding
  conversions, lifetimes, and exceptions. Avoid repeating native sweeps across
  Python environments. Choose finite-shot tolerances well above sampling noise.
- Before pruning tests, check their history and identify the surviving
  assertions for phase, wire order, numerical limits, failures, ownership, and
  complexity where relevant. Equal coverage alone cannot establish this.
- Put tests in `test/` or the owning GoogleTest executable in `mlir/unittests/`.
  Use CTest. Do not add `lit` or FileCheck. Reserve subprocesses for behavior
  only the CLI exposes or for necessary isolation such as fatal failures. Do not
  enable optional tools solely for a subprocess test.

## Documentation

Write “MQT Core” in full throughout prose, including comments, commits, and PRs.
Follow the
[prose and terminology policy](docs/development.md#prose-and-terminology) and
[glossary](docs/glossary.md). Use “program qubits” before hardware mapping.
Verify disputed terms before renaming APIs.

Explain the task for a newcomer. Integrate changes into existing explanations.
Keep examples, defaults, supported inputs, ownership, limitations, and failures
accurate. Leave conversation and iteration history out of public text and code.

Use `//` for implementation comments,
[`///` for Doxygen](docs/development.md#c-documentation-comments), and
[Google-style docstrings](docs/development.md#python-docstrings) for Python and
nanobind. Separate the one-line summary from details and parameters with a blank
line (a blank `///` in Doxygen).

## Build and validation

Use [supported presets](CMakePresets.json) and keep build output in `build/`.
Native builds require CMake 3.29 or newer and the
[LLVM/MLIR 23.1.x series](docs/installation.md#setting-up-mlir).
Choose configurations that exercise the affected libraries and bindings.

- Native release builds use `cmake --preset release`,
  `cmake --build --preset release`, and `ctest --preset release`. Use `debug`
  for debug builds.
- Install development dependencies with `uv sync --locked --only-group dev`. For
  fast editable rebuilds, use
  `uv sync --inexact --no-dev --no-build-isolation-package mqt-core`.
- Use `uv run --no-sync pytest <path>` for focused checks. For repository script
  tests, pass the [marker](docs/development.md#python-test-selection) (e.g.,
  `-m linkcheck`) even with a file path. Run `uvx nox -s tests` or
  `uvx nox -s minimums` for the supported environments.
- Follow
  [documentation validation](docs/development.md#documentation-validation) for
  executable examples, generated references, and link checks.
- Before pushing C++ changes, run
  [`uvx nox -s cpp-lint`](docs/development.md#reproduce-c-lint-locally). Check
  the diff base (default `origin/main`) and the list of files checked. Lint
  entire changed files, including unchanged lines.
- Before handoff, run `uvx nox -s lint`. Check untracked additions separately
  with `prek run --files <paths>`. Inspect the final diff and status. Rerun
  checks after relevant edits, failures, or new evidence of risk. Report what
  actually ran on the final code and any verification gaps.

Diagnose failures before changing build settings. Reproduce the configuration
that required a setting before removing it. Keep workarounds only with a
technical reason and a removal condition.

Measure performance when requested or needed for a concrete decision. For
benchmark-driven changes, identify what predicts the gain and check an
independent workload and a case that could regress. Compare end-to-end cost and
output quality against the baseline. Report revisions, workloads, conditions,
variation, and limits. Treat noisy differences as inconclusive. Keep ad hoc
experiments outside the repository unless requested.

## Git and public contributions

- Focus reviews on correctness, contracts, maintainability, tests,
  documentation, licensing, and validation. Separate defects from preferences.
- Start issue, PR, and commit titles with a gitmoji. Keep imperative
  [commit subjects](docs/development.md#commit-messages) within 72 characters.
  Preserve human co-authorship. Use `Assisted-by` for AI, never
  `Co-authored-by`.
- Use the [PR template](.github/pull_request_template.md) and follow the
  [description](docs/development.md#pull-request-descriptions) and
  [release documentation](docs/development.md#release-documentation) policies.
  Explain user impact, limitations, and migrations from released APIs. Propose
  changelog entries in the PR only for noteworthy changes. Edit `CHANGELOG.md`
  and `UPGRADING.md` only during release preparation or on request.
- Never print or commit secrets or personal data. Keep machine setup local.
  Require explicit authorization to push, post public text, change issues or
  PRs, merge, or otherwise change remote state. One authorization covers the
  agreed scope. Obtain fresh authorization outside it. Monitor CI only on
  request.
- Begin every agent-authored or agent-edited public body with
  `🤖 *AI text below* 🤖`. Titles are exempt. Disclose AI assistance in the PR.
  Humans must review the contribution before acceptance or merge.
- Do not work on `good first issue` tasks or submit unsolicited, repetitive, or
  unreviewed contributions.
