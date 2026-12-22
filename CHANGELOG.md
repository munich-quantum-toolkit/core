<!-- v4 entries follow user workflows; PR references are in ascending number order. Earlier releases retain their existing order. -->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on a mixture of [Keep a Changelog] and [Common Changelog].
This project adheres to [Semantic Versioning], with the exception that minor
releases may include breaking changes.

## [4.3.0] - 2026-12-22

MQT Core 4.3 brings faster compilation and new ways to verify and run quantum
programs. In a few lines of Python, you can compile a circuit, verify the
result, and sample it on a device. You can also prove a circuit identity for
every value of a parameter.

This release adds QIR input, OpenQASM 3 subroutines, new benchmarks, and
integrations with PennyLane 2 and CUDA-Q.

See the [upgrade guide](UPGRADING.md) for examples and migration steps.
**Before upgrading**, convert any decision diagrams saved as text to binary with
MQT Core 4.2.

### Added

#### Program verification

- ✨ Compare programs across input formats with `mqt.core.mlir.verify`. Inspect
  the verdict, diagnostic, and any counterexample. In C++, compare QCO programs
  directly. ([#3609], [#3730], [#3774]) ([**@burgholzer**])
- ✨ Check optimization and routing with `CompilationOptions(verify=True)` or
  `mqt-core compile --verify`. Compilation fails if the check cannot establish
  equivalence. ([#3620]) ([**@burgholzer**])
- ✨ Check whether two circuits agree for every real value of their shared
  parameters with the exact ZX checker, including controlled gates, adjoints,
  and integer powers. ([#3640], [#3642], [#3645], [#3659], [#3665], [#3701],
  [#3740], [#3900]) ([**@burgholzer**])
- ✨ Verify symbolic circuits with direct calls and statically bounded loops,
  including register indexing, using ZX calculus. ([#3647], [#3741])
  ([**@burgholzer**])
- ✨ Compare joint terminal measurement probabilities, set selected inputs to
  zero, and account for clean ancillas in symbolic verification. ([#3648],
  [#3649], [#3662], [#3663], [#3664], [#3708], [#3777]) ([**@burgholzer**])
- ✨ Resolve more symbolic comparisons involving controlled gates and
  overlapping parity rotations, and explain unsupported angles or exhausted
  proof limits. ([#3660], [#3687], [#3729], [#3763], [#3773], [#3810])
  ([**@burgholzer**])
- ✨ Compare coherent circuits and joint measurement probabilities with decision
  diagrams. Account for routing and initialized inputs and return
  counterexamples when simulation finds a difference. ([#3567], [#3577],
  [#3578], [#3604], [#3605], [#3607], [#3661], [#3703], [#3706], [#3728],
  [#3738], [#3755], [#3756], [#3762], [#3769]) ([**@burgholzer**])
- ✨ Choose complementary numerical checks within the worker budget. Skip gates
  outside the requested readout and cancel common prefixes that preserve fixed
  inputs. ([#3608], [#3727], [#3739], [#3765], [#3768], [#3770], [#3776],
  [#3827], [#3828], [#3833], [#3874]) ([**@burgholzer**])
- ✨ Represent and simplify ZX diagrams in MLIR and convert coherent QCO
  functions while preserving normalization, global phase, and symbolic angles.
  ([#3622], [#3628], [#3630], [#3702], [#3707], [#3723], [#3772])
  ([**@burgholzer**])

#### Compilation and synthesis

- ✨ Preserve relative phases before measurement and reset in standalone target
  synthesis and opt in during compilation with
  `CompilationOptions(preserve_unitary=True)`. ([#3761]) ([**@burgholzer**])
- ✨ Place a circuit on device sites with `mlir::mqt::QubitLayout::place` and
  apply a further routing permutation with `composeRouting`. ([#3878], [#3879])
  ([**@burgholzer**])
- ✨ Check whether a gate accepts arbitrary parameters at every legal placement
  with `CompilerTarget::supportsUnrestricted`. ([#3894]) ([**@burgholzer**])
- ✨ Specialize helpers for known input states, pass individual register slots,
  hoist scratch qubits, and cancel inverse gates across calls with the opt-in
  `quantum-ipo` pipeline. ([#2197], [#2198], [#2199], [#2200], [#2201])
  ([**@DRovara**], [**@burgholzer**])
- ✨ Allocate scratch qubits and registers inside MLIR helpers and structured
  control flow, with checks for invalid lifetimes and result order. ([#2696],
  [#3260]) ([**@DRovara**], [**@burgholzer**])
- ✨ Split and join QTensor registers at runtime while preserving qubit order
  and ownership. ([#3549]) ([**@burgholzer**])
- ✨ Compile switches on measured registers for devices that support register
  equality with a single level of branching. ([#3519]) ([**@burgholzer**])
- ✨ Route runtime register accesses on fixed wires and simulate QCO and `jeff`
  programs with runtime indices through Adaptive QIR in the DDSIM CLI. ([#3552])
  ([**@burgholzer**])
- ✨ Replace terminal SWAPs across quantum registers with a change in readout
  order. ([#3232]) ([**@burgholzer**])
- ✨ Reuse qubits across static QCO registers by resetting individual slots
  after their last use, including after measurements. ([#3439], [#3547])
  ([**@simon1hofmann**], [**@burgholzer**])
- ✨ Compile for Hadamard or inverse SX gates paired with tunable Z rotations
  and use a native controlled phase at π for two-qubit synthesis. ([#3277],
  [#3417], [#3418]) ([**@simon1hofmann**], [**@burgholzer**])
- ✨ Lower fractional powers of Hadamards and constant rotations and runtime
  powers of fixed single-qubit gates to QIR. ([#3141], [#3160])
  ([**@burgholzer**])

#### OpenQASM, QIR, and `jeff`

- ✨ Define and call OpenQASM 3 subroutines with scalar values and borrowed
  arrays or with qubits and fixed-size qubit registers. ([#2816], [#3863])
  ([**@simon1hofmann**], [**@burgholzer**])
- ✨ Select and reorder qubits with OpenQASM 3 `let` aliases and `++`, and keep
  global aliases of distinct register members when exporting to Qiskit.
  ([#3553], [#3587]) ([**@burgholzer**], [**@simon1hofmann**])
- ✨ Compile single-qubit delays from Qiskit and OpenQASM 3, including named
  durations, and preserve their units in OpenQASM 3 and QPY. ([#3117], [#3169],
  [#3437]) ([**@burgholzer**], [**@simon1hofmann**])
- ✨ Apply bitwise operators to single bits and Boolean values and recognize
  `ccz` in the default OpenQASM import mode. ([#3154], [#3538])
  ([**@denialhaag**], [**@burgholzer**])
- ✨ Compile QIR from LLVM assembly or bitcode, including measurement feedback,
  loops, classical calculations, and controlled native gates on static qubits
  and results. Retain the Adaptive Profile on re-export. ([#3832], [#3836],
  [#3862], [#3868], [#3870], [#3877], [#3887], [#3888], [#3889], [#3903],
  [#3938], [#4000]) ([**@burgholzer**], [**@simon1hofmann**])
- ✨ Compile Adaptive programs with fixed qubit and result IDs to QIR 2.0. Write
  Boolean values to result slots on QIR 2.1 targets that advertise both
  `qir.writable-results` and `qir.arrays`. DDSIM supports both forms. ([#2897],
  [#3502]) ([**@denialhaag**], [**@burgholzer**])
- ✨ Keep shared subroutines that borrow qubit registers and return measurement
  bits in Adaptive QIR, and allocate local qubits inside branches, loops, or
  calls. ([#3606], [#3611], [#3612]) ([**@burgholzer**])
- ✨ Declare array outputs in OpenQASM 3, retrieve typed arrays from QCO
  simulation, and record arrays, doubles, and integers up to 64 bits in Adaptive
  QIR. ([#3271], [#3412], [#3413], [#3610], [#3625]) ([**@simon1hofmann**],
  [**@burgholzer**])
- ✨ Bind Boolean and integer inputs to QC and QCO programs and address unnamed
  inputs by position. ([#3610]) ([**@burgholzer**])
- ✨ Preserve physical qubit identifiers and placement and routing layouts when
  exchanging `jeff` programs. ([#3118], [#3221]) ([**@denialhaag**],
  [**@burgholzer**])
- ✨ Build `jeff` registers from qubits, query their lengths, and split, join,
  or slice them at runtime while preserving qubit order. ([#3550], [#3551],
  [#3613], [#3626]) ([**@burgholzer**])
- ✨ Import `jeff` helpers that return fresh qubits, registers, or register
  views, and exchange or replace qubits in register slots. ([#3614], [#3615],
  [#3629]) ([**@burgholzer**])
- ✨ Import `jeff` rotations about XZ Pauli products, including controlled
  rotations. ([#3624]) ([**@burgholzer**])

#### Devices and SDKs

- ✨ Compile and sample a program on a QDMI device with
  `sample(..., target=device)`. Pass a compiled program to skip recompilation.
  Run trusted QIR files on DDSIM by passing `.ll` or `.bc` paths to `sample` or
  `simulate`. ([#3862]) ([**@burgholzer**])
- ✨ Set the size of an independent simulator session with
  `ddsim.open_device(num_qubits=...)` or `qdmi::openDDSIMDevice` and allocate
  sites on demand. ([#3031], [#3193]) ([**@burgholzer**])
- ✨ Decode device results with `CompiledProgram.decode_counts` to combine
  counts by logical outcome or `CompiledProgram.decode_shots` to preserve shot
  order. ([#3978]) ([**@simon1hofmann**], [**@burgholzer**])
- ✨ Reconstruct a `ResultLayout` from its saved raw width and output bit
  indices to decode counts from a retrieved QDMI job. ([#3942])
  ([**@burgholzer**])
- ✨ Discover QDMI providers with `MQT_CORE_QDMI_MANIFEST_DIRS` and
  `mqt.core.qdmi_discovery.installed_manifests()`. Select a registry with
  `mqt-core run --qdmi-config` and use the builtin driver extension from the
  Runtime SDK. ([#3227], [#3826], [#3862]) ([**@burgholzer**])
- ✨ Query native parameter domains, full connectivity, operation applicability,
  and support for arbitrary positive controls through standard QDMI 1.4.1
  properties. ([#3249], [#3255], [#3268], [#3616]) ([**@burgholzer**],
  [**@marcelwa**])
- ✨ Set a request timeout, project, and backend when opening a QDMI device and
  submit jobs under an existing provider reservation. ([#3261], [#3264],
  [#3267], [#3442], [#3641]) ([**@burgholzer**], [**@marcelwa**])
- ✨ Export placed QC programs directly to IQM JSON with mid-circuit
  measurements, reset, delays in SI units, and PRX gates conditioned on a single
  measurement being one. ([#3950]) ([**@burgholzer**])
- ✨ Read the device sample period in seconds from `CompilerTarget.dt`. When
  Qiskit or QDMI provides the period, IQM JSON export converts delays from
  device ticks to seconds. ([#3957]) ([**@burgholzer**])
- ✨ Round-trip overlapping and reordered Qiskit registers and read shared
  classical bits correctly with `backend.sampler()` and `backend.estimator()`.
  ([#3313], [#3555], [#3581], [#3582]) ([**@burgholzer**], [**@simon1hofmann**])
- ✨ Export a hardware snapshot with `CompilerTarget.to_qiskit()` even for
  compilation-only devices. Request
  `backend.compile(circuit, output=OutputFormat.QISKIT)` to prepare a native
  circuit for a primitive. ([#3542], [#3545], [#3862]) ([**@simon1hofmann**],
  [**@burgholzer**])
- ✨ Run PennyLane 2 QNodes on QDMI devices, import tapes with
  `QCProgram.from_pennylane`, and reuse temporary wires after reset in PennyLane
  and Catalyst. ([#3242], [#3556]) ([**@burgholzer**])
- ✨ Control gates in PennyLane QNodes with arithmetic, comparisons, and logical
  expressions on mid-circuit measurements. PennyLane defers measurements on
  devices without forward branching. On devices that can only compare a register
  with a constant, it defers conditions that combine measurements. Deferral may
  require extra wires. ([#3970], [#4030]) ([**@burgholzer**])
- ✨ Sample specialized CUDA-Q kernels on QDMI devices and import Quake MLIR
  with `QCProgram.from_quake`, including negated controls, register slices, and
  shared gate parameters. ([#3233], [#3236], [#3307], [#3308], [#3309], [#3310],
  [#3311], [#3312], [#3487], [#3554], [#3643]) ([**@burgholzer**],
  [**@flowerthrower**])
- ✨ Preserve small global phases in QCO matrix diagrams and keep distinct
  matrix weights with `dd::DDPackageConfig::exactMatrixWeights`. ([#3566],
  [#3601], [#3737]) ([**@burgholzer**])

#### Benchmarks

- ✨ Generate VQE ansatz circuits, Deutsch–Jozsa and Simon instances, and GHZ
  states with nearest-neighbor gates and measurement feedback. ([#2818],
  [#3280], [#3282]) ([**@denialhaag**], [**@burgholzer**], [**@simon1hofmann**])
- ✨ Estimate amplitudes from sampled counts with canonical, maximum-likelihood,
  and iterative quantum amplitude estimation benchmarks. ([#3154])
  ([**@denialhaag**], [**@burgholzer**])
- ✨ Benchmark CDKM and VBE ripple-carry adders with configurable operands,
  carry handling, and a reference sum. ([#3281]) ([**@simon1hofmann**])
- ✨ Generate routing benchmarks with a known minimum number of adjacent SWAPs
  when the router preserves gates and their order on each wire. ([#3457])
  ([**@simon1hofmann**], [**@burgholzer**])

### Changed

#### Python and command-line interfaces

- 💥 Read gate and control-flow counts through `program.inspect()`. Use
  `mqt.core.mlir.sample`, `simulate`, and `expectation_values` for sampling,
  statevectors, and expectations. Keep `QCOProgram.simulate` for decision
  diagrams. ([#3910], [#3913]) ([**@burgholzer**])
- 💥 Pass the site count or sequence as `sites` and the optional name as a
  keyword to `CompilerTarget`. Inspect `target.operations` or query
  `target.supports_operation` in place of `supported_gates`. ([#3913], [#3929])
  ([**@burgholzer**])
- 💥 Omit `qco_pipeline` for the default optimizer and layout tracking. Use
  `--pass-pipeline` for custom CLI pipelines, including multi-controlled gate
  decomposition. ([#3944]) ([**@burgholzer**])
- 💥 Run individual QCO passes with `run_pass_pipeline` in Python or
  `runPassPipeline` in C++ in place of the six dedicated methods. ([#3911])
  ([**@burgholzer**])
- 💥 Load benchmark specifications and manifests with the module-level Python
  readers in `mqt.core.bench`. In C++, parse the specification to obtain the
  benchmark ID. ([#3695], [#3928]) ([**@burgholzer**])
- 💥 Build gates with `DDPackage.gate(matrix, targets, controls=...)` and let
  Python manage diagram lifetimes. Supply targets most significant first and
  keep all target and control qubits distinct. ([#3488], [#3811], [#3855],
  [#3935]) ([**@burgholzer**])
- 💥 Use `None` for fresh simulator randomness and any unsigned 32-bit seed,
  including zero, for reproducible sampling across DDSIM, Qiskit, PennyLane, and
  Catalyst. ([#3039], [#3206]) ([**@burgholzer**])

#### Device access and submission

- 💥 Discover devices through `qdmi.Session.device_ids`, open one with
  `session.get_device(identifier)`, and build a target with
  `CompilerTarget.from_device(device)`. Use the session or builtin driver APIs
  in C++. ([#3683], [#3838], [#3862], [#3902]) ([**@burgholzer**])
- 💥 Reuse an open QDMI device across Qiskit, PennyLane, and the CUDA-Q Python
  endpoint. Replace `QDMIBackend(device, device_id=...)` with
  `QDMIBackend(device)` or open a session with
  `QDMIBackend.from_device_id(identifier)`. In PennyLane, pass `device=` instead
  of `device_id=`. Use `session_parameters` when opening by ID and
  `job_parameters` for job settings. ([#3821], [#3829], [#3834], [#3835],
  [#3866], [#3885], [#3962], [#3968]) ([**@burgholzer**])
- 💥 Replace Python’s `custom1` through `custom5` arguments with
  `custom_parameters` mappings keyed by `CustomSessionParameter` or
  `CustomJobParameter`. ([#3278]) ([**@marcelwa**], [**@burgholzer**])
- 💥 Validate placed Qiskit circuits against the payload format and physical
  sites with `serialize_program` in place of `QDMIBackend.validate_circuit`.
  ([#3087], [#3218]) ([**@burgholzer**])
- 💥 Subclass `mqt.core.plugins.qdmi_batch.Batch` to implement submission,
  decoding, and error handling and read `JobFailure.stage` as a `FailureStage`.
  ([#3165], [#3735]) ([**@burgholzer**])
- 💥 Reject job creation on compilation-only superconducting device models.
  Check the advertised program formats before requesting an executable job.
  ([#3125], [#3872]) ([**@burgholzer**])
- 💥 Group C++ job settings in `qdmi::JobParameters` and prepare QDMI jobs for
  later submission with `tryPrepareJob`. ([#3170], [#3224]) ([**@burgholzer**])
- 💥 Pass site and parameter spans to C++ QDMI operation queries and replace the
  removed property helper concepts and optional traits with standard C++ types.
  ([#3668], [#3696]) ([**@burgholzer**])
- ⚡ Reduce copying when submitting compiled programs and decoding QDMI counts
  and reuse compatibility checks across batch entries. ([#3049], [#3084],
  [#3157], [#3256], [#3303], [#3351], [#3856], [#3958]) ([**@burgholzer**])
- ⚡ Speed up repeated QCO and QIR sampling by reusing readout plans and
  buffers, sharing workers across simulations, and submitting compiled QIR to
  DDSIM as bitcode. ([#3032], [#3037], [#3041], [#3089], [#3097], [#3158],
  [#3196], [#3370], [#3392], [#3395], [#3408], [#3784]) ([**@burgholzer**])

#### Program formats and SDK integration

- ♻️ Read unwritten OpenQASM 3 bits as zero in the default compatibility mode
  and require definite initialization in strict mode. ([#3272], [#3598])
  ([**@simon1hofmann**], [**@burgholzer**], [**@denialhaag**])
- 💥 Check the types of both operands of OpenQASM logical expressions and reject
  incompatible widths in constant bitwise expressions. ([#3486], [#3492])
  ([**@burgholzer**])
- 💥 Require one public function marked `mqt.entry_point` and private helpers in
  handwritten QC and QCO programs. ([#3217]) ([**@burgholzer**])
- 💥 Use the target attached to the program for export and preserve its wire
  placement, control-flow limits, and global-phase policy. ([#3085], [#3172])
  ([**@burgholzer**])
- 💥 Validate device payload formats when constructing `PayloadSpecification`
  and expose the compiler output format as an optional value in C++. ([#3200],
  [#3918]) ([**@burgholzer**])
- ⚡ Speed up OpenQASM import and export for wide barriers, gate broadcasts,
  large input lists, and programs with many branches or symbolic phases.
  ([#3067], [#3083], [#3086], [#3104], [#3105], [#3106], [#3162], [#3171],
  [#3175], [#3367], [#3369], [#3371], [#3372], [#3486], [#3635], [#3921])
  ([**@burgholzer**])
- ⚡ Reduce the size of Adaptive QIR for runtime-indexed measurements on targets
  with dynamic result arrays. ([#3600]) ([**@denialhaag**])
- ⚡ Speed up QIR export for programs with many branches and Qiskit export for
  circuits with many gates. ([#3167], [#3174], [#3212], [#3341], [#3366],
  [#3368], [#3394]) ([**@burgholzer**])
- ⚡ Speed up conversion between QCO and `jeff` and reduce file sizes for
  programs with many measurements or local registers. ([#3443], [#3452])
  ([**@burgholzer**])
- ⚡ Reduce the size of the compiler and Python extension by lowering array
  copies directly in the QIR and `jeff` exporters. ([#3780], [#3782])
  ([**@burgholzer**])
- ⚡ Speed up Qiskit import, export, and backend startup for large targets, wide
  registers, and circuits with repeated custom gates or nested symbolic phases.
  ([#3029], [#3060], [#3090], [#3161], [#3179], [#3314], [#3316], [#3320],
  [#3321], [#3322], [#4004]) ([**@burgholzer**], [**@simon1hofmann**])
- ♻️ Read a Qiskit backend’s target once during import so that operations and
  payload capabilities come from the same snapshot. ([#3057])
  ([**@burgholzer**])
- ⚡ Speed up PennyLane tape preparation and counts and reduce memory use for
  deferred measurements on large devices. ([#3033], [#3235], [#3294], [#3489])
  ([**@burgholzer**])

#### Compiler performance

- ⚡ Run the default compilation stages in one pass manager, load the LLVM
  dialect on demand, and skip redundant cleanup and liveness analysis. ([#3149],
  [#3173], [#3189], [#3198], [#3468], [#3493]) ([**@burgholzer**],
  [**@simon1hofmann**])
- ⚡ Speed up verification of MLIR programs with many named registers or long
  chains of unitary calls. Verify the enclosing function after renaming a
  register and the module after changing the call graph. ([#3103], [#3131])
  ([**@burgholzer**])
- ⚡ Skip the dependency graph for routing when all measurements follow the last
  quantum operation. ([#3331]) ([**@burgholzer**])
- ⚡ Speed up conversion between QC and QCO by tracking qubits directly through
  gates, calls, and control flow. ([#3077], [#3078], [#3381], [#3426], [#3434],
  [#3440]) ([**@burgholzer**], [**@simon1hofmann**])
- ⚡ Speed up QC and QCO conversion and register compaction for wide calls,
  sparse accesses, and shared index expressions. ([#3079], [#3168], [#3185],
  [#3188], [#3382], [#3384], [#3386], [#3786]) ([**@burgholzer**])
- ⚡ Reuse target descriptions across compilations in the same MLIR context and
  skip unnecessary inlining and loop unrolling. ([#3190], [#3444], [#3650])
  ([**@burgholzer**], [**@simon1hofmann**])
- ⚡ Reuse qubits across retained calls and individual slots of local registers
  with constant indices. ([#3425]) ([**@burgholzer**])
- ⚡ Merge commuting rotations across controlled gates and speed up repeated
  parameter binding. ([#3046], [#3073], [#3285], [#3429], [#3509], [#3594])
  ([**@burgholzer**], [**@simon1hofmann**])
- ⚡ Cancel controlled gates across commuting operations, changes of basis, and
  reordered controls. ([#3432], [#3448], [#3495], [#3522], [#3588], [#3955])
  ([**@simon1hofmann**], [**@burgholzer**])
- ⚡ Reduce CNOT counts by resynthesizing CNOT–phase blocks and merging
  commuting rotations before routing. ([#2597], [#3445], [#3472], [#3593])
  ([**@simon1hofmann**], [**@burgholzer**])
- ⚡ Resynthesize Clifford blocks in the default QCO pipeline and use the
  coupling graph to reduce entangling gates on compatible CX and CZ targets.
  ([#3428], [#3500], [#3541]) ([**@burgholzer**], [**@simon1hofmann**])
- ⚡ Share parities across Pauli rotations, runtime angle calculations, and
  inverse quarter turns. Synthesize dense diagonal layers directly on lines and
  rings. ([#3473], [#3483], [#3497], [#3501], [#3512], [#3518], [#3535],
  [#3543], [#3569], [#3586]) ([**@simon1hofmann**], [**@burgholzer**])
- ⚡ Simplify Toffoli networks by tracking restored controls and pairing
  computations with their inverses while preserving relative phases. ([#3449],
  [#3450], [#3470], [#3481], [#3546], [#3568], [#3636], [#3725])
  ([**@simon1hofmann**], [**@burgholzer**])
- ⚡ Reuse clean ancillas on spare sites to reduce the cost of multi-controlled
  gates on devices with explicit connectivity. ([#3785], [#3927], [#3963],
  [#3988]) ([**@burgholzer**], [**@simon1hofmann**])

#### Placement, routing, and native gates

- ⚡ Choose between circuit rewrites and routes after native synthesis to reduce
  two-qubit gate counts on sparsely connected devices. ([#3423], [#3459],
  [#3460], [#3461], [#3462], [#3463], [#3464], [#3465], [#3466], [#3467],
  [#3468], [#3471], [#3506]) ([**@simon1hofmann**], [**@burgholzer**])
- ⚡ Rank candidate layouts and rewrites by native two-qubit gate count, then
  two-qubit depth, even when total depth increases. ([#3523], [#3527], [#3558],
  [#3589]) ([**@burgholzer**])
- ⚡ Place frequently interacting qubits on connected sites and refine layouts
  with bounded exchanges that account for available two-qubit operations.
  ([#3022], [#3068], [#3266], [#3433], [#3498], [#3521], [#3831])
  ([**@simon1hofmann**], [**@burgholzer**])
- ⚡ Avoid routing redundant SWAPs by tracking permutations in the layout,
  including permutations encoded in Clifford circuits. ([#2688], [#3436],
  [#3531]) ([**@simon1hofmann**], [**@MatthiasReumann**], [**@burgholzer**])
- ⚡ Use interactions inside branches and loops to choose placements. Share
  SWAPs between branches and reuse layouts across loop iterations. ([#3332],
  [#3485], [#3530], [#3532], [#3537], [#3548], [#3592]) ([**@burgholzer**],
  [**@simon1hofmann**])
- ⚡ Speed up routing by reusing wire interactions across trials and skipping
  layouts that cannot improve the result. ([#3066], [#3446], [#3474], [#3475],
  [#3511], [#3539], [#3881], [#3949], [#3952]) ([**@burgholzer**],
  [**@simon1hofmann**])
- ⚡ Reduce peak memory in routing searches on wide devices and halve the size
  of distance tables on 64-bit hosts. ([#3064], [#3334], [#3338], [#3447],
  [#3503], [#3544], [#3939], [#3951], [#3967]) ([**@burgholzer**],
  [**@simon1hofmann**])
- ⚡ Reuse native gate costs and matrices across routing trials, including for
  circuits with runtime parameters. ([#3336], [#3435], [#3451], [#3476],
  [#3496], [#3529], [#3533], [#3953]) ([**@burgholzer**], [**@simon1hofmann**])
- ⚡ Estimate entangler counts from Weyl coordinates without constructing
  single-qubit corrections. ([#3360], [#3403], [#3526], [#3644], [#3946])
  ([**@burgholzer**])
- ⚡ Reduce MOVE counts on single-resonator targets by scheduling commuting
  virtual CZ gates together. ([#3241]) ([**@flowerthrower**], [**@burgholzer**])
- ⚡ Reduce GPi and GPi2 pulse counts by carrying Z rotations through diagonal
  gates and combining aligned pulses. ([#3230], [#3231], [#3276], [#3359],
  [#3510], [#3517], [#3591], [#3633]) ([**@burgholzer**], [**@simon1hofmann**])
- ⚡ Reduce single-qubit rotations around native RXX, RYY, and RZX gates by
  propagating Z rotations through compatible interactions. ([#4020])
  ([**@simon1hofmann**])
- ⚡ Lower SWAP directly to three CX gates on bidirectional CX-only targets and
  fold nearby rotations into CX and SWAP decompositions. ([#3283], [#3431],
  [#3513]) ([**@simon1hofmann**], [**@burgholzer**])
- ⚡ Use one native entangler for a runtime Pauli rotation on compatible devices
  and fold nearby basis changes, controls, and SWAPs into the decomposition.
  ([#3421], [#3514], [#3515], [#3520], [#3525], [#3534], [#3540], [#3634],
  [#3974]) ([**@simon1hofmann**], [**@burgholzer**])
- ⚡ Reduce entangling gates for rotations with three controls and speed up
  placement of wide circuits on sparsely connected devices. ([#3274], [#3564],
  [#3575]) ([**@simon1hofmann**], [**@burgholzer**])

#### Decision diagrams and benchmark evaluation

- ⚡ Reduce decision diagram memory use with smaller edges and tables sized for
  the requested qubits. Reuse matrix products independently of their incoming
  weights. Rebuild native clients against the new headers. ([#3192], [#3302],
  [#3491], [#3560], [#3590], [#3653], [#3726], [#3797], [#3798])
  ([**@burgholzer**], [**@simon1hofmann**])
- ⚡ Reuse shared subdiagrams during partial traces, including traces over low
  qubits. ([#3404]) ([**@burgholzer**])
- ⚡ Reduce the parity CNOT count of a 15-to-1 distillation block from 48 to 30.
  Skip identity multipliers in Shor circuits and use one fewer qubit in weakly
  measured Grover search. ([#3199], [#3379]) ([**@burgholzer**])
- ⚡ Score deterministic benchmarks from hit and miss counts, normalize
  distribution distances once per histogram, and evaluate wide phase estimation
  outcomes with LLVM integers. ([#3853], [#3959]) ([**@burgholzer**])

#### C++ compiler and library interfaces

- 💥 Share inspection and parameter queries through the `QuantumProgram` base
  class. Request `QuantumProgramInfo` in place of `QuantumProgramAnalysis` in
  MLIR module passes. ([#3679], [#3954]) ([**@burgholzer**])
- 💥 Bind parameters in C++ with `mlir::ParameterValue` in place of `double` as
  the map’s value type. ([#3678]) ([**@burgholzer**])
- 💥 Read C++ OpenQASM and IQM JSON from the owning `source` field and borrow
  MLIR modules through `module()`. ([#3961]) ([**@burgholzer**])
- 💥 Replace `translateQCToOpenQASM2` and `translateQCToOpenQASM3` with the
  `mqt-prepare-openqasm-export` pass followed by
  `mlir::qc::emitOpenQASM(module, format)`. The emitter borrows the module and
  returns `FailureOr<std::string>`. ([#3217], [#3486]) ([**@burgholzer**])
- ♻️ Pack and split classical registers least significant bit first with
  `mlir::mqt::buildPackedBits` and `buildSplitBits`, the helpers used by the
  OpenQASM and Qiskit importers. ([#3925]) ([**@burgholzer**])
- 💥 Start using `QCProgramBuilder` immediately after construction. Replace the
  removed `QCOProgramBuilder` with QC construction followed by conversion or
  build QCO operations directly. ([#3710], [#3711], [#3712], [#3721], [#3922])
  ([**@burgholzer**])
- 💥 Replace `qtensor::TensorIterator` and `MLIRQTensorUtils` with
  `qco::WireIterator` and `MLIRQCOUtils`. Use `value()` for scalars and tensors.
  Access controls and validated operands through operation instances. ([#3672],
  [#3674], [#3744]) ([**@burgholzer**])
- 💥 Replace `elide-terminal-swaps` with
  `elide-permutations{terminal-only=true}` in textual pipelines. ([#3169],
  [#3812]) ([**@burgholzer**])
- 💥 Attach the target environment to the module and use the target compilation,
  lowering, and synthesis pass factories in custom pipelines. ([#3163], [#3685],
  [#3858]) ([**@burgholzer**])
- 💥 Replace the separate Base and Adaptive conversion passes with `qc-to-qir`
  and select the profile with `profile=base` or `profile=adaptive`. ([#3144])
  ([**@burgholzer**])
- 💥 Replace `QIRProgramBuilder` with `QCProgram::intoQIR`. Select text or
  binary output with `QIRProgram::intoLLVMIR` and keep `writeBitcode` for file
  output. ([#3502], [#3817]) ([**@burgholzer**])
- 💥 Use gate-specific QIR symbol getters and set the profile on `LoweringState`
  before preparing classical results in C++. ([#3816], [#3859])
  ([**@burgholzer**])
- 💥 Replace `MLIRQIRTranslation` with `MLIRQCToQIR` for capability checks.
  Include `mqt/Conversion/QCToQIR/Capabilities.h` for
  `mlir::qir::validateCapabilities`. ([#3502]) ([**@burgholzer**])
- 💥 Construct `Layout` from a full permutation including idle sites and use
  `size()` for the width. ([#3854], [#3864]) ([**@burgholzer**],
  [**@simon1hofmann**])
- 💥 Register QCO fixed-gate and rotation simplifications with the shared
  pattern functions in place of per-gate hooks. ([#3743], [#3748])
  ([**@burgholzer**])
- 💥 Use `U`, `iSWAP`, and the fixed-angle aliases of `R` for GPi and GPi2 in
  the C++ standard gate enumeration. ([#3213]) ([**@burgholzer**])
- 💥 Use exact super-controlled bases with `TwoQubitBasisDecomposer`, read
  decompositions in circuit order, and query ordered placements with
  `CompilerTarget::supports`. ([#3675], [#3819], [#3896]) ([**@burgholzer**])
- 💥 Query optional gate matrices directly, use complex scalars for global
  phases, and use `DynamicMatrix` for RCCX. ([#3324], [#3337], [#3750], [#3751],
  [#3781], [#3822], [#3841], [#3947]) ([**@burgholzer**])
- 💥 Pass real entries to `symmetricEigenDecomposition4x4` and use direct access
  to `Matrix4x4` elements. ([#3823]) ([**@burgholzer**])
- 💥 Compute principal powers with `qco::powerUnitary` and handle ambiguous
  fractional powers explicitly. Speed up positive integer powers and reject
  off-diagonal NaNs in identity checks. ([#3824], [#3948]) ([**@burgholzer**])
- 💥 Emit phase corrections during single-qubit Euler synthesis and pass the
  entry-phase policy to `normalizeGlobalPhases`. ([#3945]) ([**@burgholzer**])
- 💥 Use `dd::Package::makeGateDD(matrix, targets, controls)` with flat
  row-major entries in place of fixed-arity C++ gate builders and the QCO DD
  adapter. `dd::Controls` changed from `std::set` to `std::vector`. Pass
  controls in any order and keep all control and target indices distinct.
  ([#3477], [#3697], [#3935]) ([**@burgholzer**])
- 💥 Replace `dd::CMat` and `dd::getMatrix` with a flat row-major `dd::CVec` and
  `dd::getMatrixEntries`. Pass a flat span or a dimension and entry callback to
  `makeDDFromMatrix`. Python matrices stay two-dimensional. ([#3820])
  ([**@burgholzer**])
- 💥 Replace `dd::getSparseVector` and `dd::getSparseMatrix` with callbacks
  passed to `dd::traverseVector` and `dd::traverseMatrix` to visit nonzero
  entries without building a dense array. ([#3477]) ([**@burgholzer**])
- 💥 Replace `dd::RealNumberUniqueTable` with `dd::ComplexTable`. The
  `dd::RealNumber` type has been removed. Read weight components with
  `dd::Complex::real()` and `dd::Complex::imag()`. ([#3491]) ([**@burgholzer**])
- 💥 Compare C++ DD edges by node and weight identity with `a == b`. Use
  `a.approximatelyEquals(b)` to retain the 4.2 tolerance check for weights on
  the same node. ([#3742]) ([**@burgholzer**])
- 💥 Apply global phase in place with `package.applyGlobalPhase(state, angle)`,
  traverse matrices with `dd::traverseMatrix(edge, width, callback, threshold)`,
  and read per-level statistics with `dd::UniqueTable::getStats(level)`.
  ([#3759], [#3844], [#3860]) ([**@burgholzer**])

#### Builds and packaging

- ⬆️ Require CMake 3.29 or newer. Use LLVM and MLIR 23.1.8 by default and
  enforce release SDK requirements for wheels and other builds with `DEPLOY=ON`.
  ([#3024], [#3140], [#3164], [#3270], [#3986]) ([**@burgholzer**],
  [**@denialhaag**])
- 📦 Require scikit-build-core 1.2 or newer for Python builds and reuse CMake
  dependencies across wheel builds. Build Windows wheels with clang-cl and
  ThinLTO. Select the same tools with `cmake --preset windows-clang` in a Visual
  Studio developer shell. ([#3148], [#3203], [#3295], [#3438])
  ([**@burgholzer**], [**@simon1hofmann**])
- ⚡ Reuse ThinLTO link results and fold identical code when building with
  CMake’s mold linker type. ([#3204]) ([**@burgholzer**])
- ⚡ Skip a redundant DLL directory lookup when importing MQT Core on Windows.
  ([#3180]) ([**@burgholzer**])

### Fixed

#### Compiler inputs and transformations

- 🐛 Infer the same dialect and default output for QCO text and files, choose
  the output separately for each batch input, and diagnose missing source
  buffers. ([#3043], [#3147], [#3365], [#3651], [#3944]) ([**@burgholzer**],
  [**@simon1hofmann**])
- 🐛 Replace `--passes` with `--pass-pipeline` and keep compiler options on
  `mqt-core compile`. ([#3915], [#3944]) ([**@burgholzer**])
- 🐛 Build custom pass pipelines once and diagnose construction errors before
  opening trace files. ([#3779]) ([**@burgholzer**])
- 🐛 Preserve high bits when lowering an integer `switch` to branches. A value
  of `4294967296` no longer matches `case 0` on targets with 32-bit indices.
  ([#3994]) ([**@simon1hofmann**])
- 🐛 Preserve single-bit conditions across unrelated gates on targets that
  require register comparisons. ([#3984]) ([**@burgholzer**])
- 🐛 Preserve unsigned bounds during conversion and induction values during QCO
  loop unrolling. Diagnose overflowing loop steps and exits during unrolling,
  simulation, and verification. ([#3042], [#3766], [#3934]) ([**@burgholzer**])
- 🐛 Evaluate constant expressions without changing the source program.
  ([#3074], [#3151]) ([**@burgholzer**])
- 🐛 Reject invalid qubit uses and assignments during conversion and QCO
  cleanup. Check register return order even in unused helpers. ([#3095],
  [#3427], [#3771], [#3965]) ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Preserve qubit and scratch-register lifetimes across calls, loops, and
  returns, and reject reinsertion into the wrong register slot. ([#3096],
  [#3387], [#3388], [#3596], [#3597]) ([**@burgholzer**], [**@denialhaag**])
- 🐛 Preserve control annotations and branch and loop metadata during parity
  rewrites and mapping. ([#3680], [#3898]) ([**@burgholzer**])
- 🐛 Bound dense matrix construction for wide QCO barriers. ([#3947])
  ([**@burgholzer**])
- 🐛 Respect barriers during terminal readout lowering and preserve qubit reuse
  when a controlled phase leaves a measured target idle. ([#3048], [#3767])
  ([**@burgholzer**])
- 🐛 Preserve global phase placement and precision when folding powers of
  composite gates. ([#3065], [#3110], [#3343], [#3478]) ([**@burgholzer**])
- 🐛 Evaluate powered gates correctly with reversed targets, idle wires, and
  computed angles, including powers of custom OpenQASM gates that share names
  with built-ins. ([#3069], [#3107], [#3326], [#3778]) ([**@burgholzer**])
- 🐛 Keep symbolic angles and custom gate arguments bindable through
  single-qubit fusion and Qiskit export. ([#3494]) ([**@simon1hofmann**],
  [**@burgholzer**])
- 🐛 Preserve wire order when simplifying inverse DCX and export reversed
  targets under controls and powers to `jeff`. ([#3937]) ([**@burgholzer**])
- 🐛 Reduce large rotation angles accurately, preserve small interactions at
  unit fidelity, and use the principal root of negative real eigenvalues for
  fractional gate powers. ([#3159], [#3273], [#3993]) ([**@burgholzer**],
  [**@simon1hofmann**])

#### Mapping and target synthesis

- 🐛 Find a connected set of calibrated qubits for a circuit even when other
  sites lack gates or idle register slots would exceed the available sites.
  ([#3098], [#3339], [#3469]) ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Enforce target connectivity, require unique physical sites in the program
  entry, and recognize compilations against a saved target snapshot. ([#3070],
  [#3205], [#3262]) ([**@burgholzer**], [**@DRovara**])
- 🐛 Compare routes through measurement feedback and include layout restoration
  in reported SWAP counts. ([#3632]) ([**@burgholzer**])
- 🐛 Retain indexed loops when a target offers an unrestricted two-qubit gate
  alongside a restricted one. Preserve pending Z rotations across branches.
  ([#3045], [#3357]) ([**@burgholzer**])
- 🐛 Keep native controlled gates at supported placements and avoid merging
  two-qubit rotations into angles the target cannot implement. ([#3108],
  [#3111], [#3130], [#3415], [#3416]) ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Synthesize multi-controlled S, T, and SX gates and their adjoints without
  native support and handle two-target modifiers with no controls. ([#3275],
  [#3508]) ([**@simon1hofmann**], [**@burgholzer**])
- 🐛 Compile composite gates with nested controls and symbolic inverses. Share
  controlled flips across targets to avoid unnecessary entangling gates.
  ([#4003]) ([**@simon1hofmann**], [**@burgholzer**])
- 🐛 Improve numerical accuracy near the boundaries of square-root iSWAP
  synthesis and after projecting two-qubit gates into the Weyl chamber.
  ([#3528], [#3562]) ([**@burgholzer**])
- 🐛 Use the device’s declared CZ operand order in QIR and IQM JSON and preserve
  scheduling barriers in IQM JSON. ([#3574], [#3941]) ([**@simon1hofmann**],
  [**@burgholzer**])
- 🐛 Export multiple PRX rotations controlled by one measurement to IQM JSON.
  Keep the same feedback key on each rotation. ([#3983]) ([**@burgholzer**])

#### OpenQASM and QIR

- 🐛 Avoid extra OpenQASM 3 outputs by keeping short gate expressions inline and
  reusing a readout bit after its last use for feedback. Exclude temporary
  measurement bits from decoded sampler results. ([#3978])
  ([**@simon1hofmann**], [**@burgholzer**])
- 🐛 Preserve measurement results used by conditional gates and syndrome
  comparisons when exporting OpenQASM 3. Reject OpenQASM 2 exports when a
  condition would read an overwritten result. ([#3992]) ([**@simon1hofmann**],
  [**@burgholzer**])
- 🐛 Preserve qubit indices and early exits when round-tripping OpenQASM 3 loops
  with `break` or `continue`. Simulate and export loops even when an early exit
  leaves an unused scalar undefined. ([#3658], [#4001]) ([**@simon1hofmann**],
  [**@burgholzer**])
- 🐛 Keep integer arithmetic for OpenQASM `pow` when the base is an integer and
  the exponent is a narrow unsigned integer. ([#3995]) ([**@simon1hofmann**])
- 🐛 Recognize bits initialized on every reachable path through OpenQASM 3
  loops, including nested loops and loops with negative or non-unit steps.
  ([#3602], [#3619], [#3865], [#3930], [#3931], [#3936]) ([**@denialhaag**],
  [**@burgholzer**])
- 🐛 Avoid crashes when an OpenQASM loop first uses a hardware qubit, a gate
  parameter appears in a loop bound, or an array copy depends on the loop index.
  Keep memory use linear for wide bit-slice assignments. ([#3486])
  ([**@burgholzer**])
- 🐛 Resolve `sizeof` in each OpenQASM include using the local bindings and keep
  gate calls bound to the declaration in scope. ([#3059], [#3132])
  ([**@burgholzer**])
- 🐛 Check the types of OpenQASM conditions, native gate names, and OpenQASM 2
  identifiers. Emit `opaque` declarations only for gates in use. ([#3055],
  [#3101], [#3409]) ([**@burgholzer**])
- 🐛 Preserve relative phases in controlled operations, including OpenQASM 3
  `cu`, and import `cu3` as a controlled U gate. Export native square-root iSWAP
  to OpenQASM 3. ([#3071], [#3218], [#3652]) ([**@burgholzer**],
  [**@simon1hofmann**])
- 🐛 Count only explicit switch cases against a device’s case limit when
  exporting lookup tables to OpenQASM. ([#3102]) ([**@burgholzer**])
- 🐛 Emit and execute native QIR calls to `gpi`, `gpi2`, and `sqrt_iswap` with
  the device signatures and reject malformed calls in QIR and OpenQASM. Replace
  `mlir::nativeRAlias(name)` with `mlir::nativeGateAlias(name)` from
  `mqt/Compiler/NativeGates.h`. ([#3153], [#3209], [#3375]) ([**@burgholzer**])
- 🐛 Distinguish QIR Runner’s Pauli rotations from native two-angle `r` gates by
  their argument types. Recompile QIR Runner programs that use these rotations
  before running them with the MQT Core JIT. ([#4021]) ([**@simon1hofmann**])
- 🐛 Emit `mz` for standard QIR measurements and keep explicitly configured
  native names. ([#3976]) ([**@simon1hofmann**])
- 🐛 Preserve repeated measurements, readout order, and unwritten zero bits in
  Adaptive QIR when registers share storage or only some bits are measured.
  ([#3358], [#3603], [#3843], [#3977]) ([**@burgholzer**], [**@denialhaag**],
  [**@simon1hofmann**])
- 🐛 Prevent Adaptive QIR simulation from aborting when a program rotates a
  register wider than 64 bits by a distance computed at runtime. ([#3991])
  ([**@simon1hofmann**], [**@burgholzer**])
- 🐛 Keep QIR output labels distinct from existing global symbols. ([#3758])
  ([**@burgholzer**])
- 🐛 Check native gate signatures and computed loop bounds against QIR target
  limits and diagnose unsupported register forwarding during export. ([#3054],
  [#3094], [#3146], [#3246], [#3444]) ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Propagate QIR allocation failures and nonzero exit codes. Reject imports
  that would lose a runtime exit status. ([#3051], [#3062], [#3862])
  ([**@burgholzer**])
- 🐛 Run QIR initialization and cleanup for each parallel DDSIM stream.
  ([#3393]) ([**@burgholzer**])

#### `jeff` and SDK interoperability

- 🐛 Export classical and quantum switches to `jeff` without a compilation
  target. ([#4025]) ([**@burgholzer**])
- 🐛 Preserve `jeff` branch and loop inputs, narrow integer arithmetic, signed
  comparisons, and calls with mixed results. Skip unreachable helpers before
  export. ([#3524], [#3610], [#3989], [#3999]) ([**@burgholzer**],
  [**@simon1hofmann**])
- 🐛 Preserve qubit order when exporting a register to `jeff`, even if the
  circuit uses a higher index first. Export gates with nested controls,
  inverses, and integer powers. ([#3996], [#4007]) ([**@simon1hofmann**])
- 🐛 Preserve writes to shared classical registers across branches and nested
  loops in `jeff` round trips. Keep bit arrays distinct when they share an
  initializer. Allow a later loop to update an independent array passed
  alongside a shared one. ([#3997], [#3998], [#4027]) ([**@simon1hofmann**],
  [**@burgholzer**])
- 🐛 Decompose supported gates with more than 255 controls for binary `jeff`
  export. Reject incompatible schema versions and loop results that disagree
  with the loop signature. ([#3154], [#3248], [#3623]) ([**@denialhaag**],
  [**@burgholzer**])
- 🐛 Read `jeff` from standard input with `--input-format=jeff`. Send binary
  `jeff` to standard output by default and leave a file named `-` untouched.
  ([#3147], [#3933]) ([**@burgholzer**])
- 🐛 Preserve native gate names, fixed angles, coherence times, instruction
  calibrations, and duration units in Qiskit targets and advertise only
  supported control flow. ([#3091], [#3265], [#3317], [#3570], [#3573], [#3583])
  ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Preserve loop trip counts, captured variables, and qubit references when
  translating Qiskit circuits. Keep loop parameters in descending ranges and
  loops with early exits. Handle opaque gates inside loops without crashing.
  ([#3058], [#3061], [#3133], [#3134], [#3699], [#3815], [#3923], [#3990],
  [#4011]) ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Import Qiskit gates such as `DiagonalGate` that wrap unitary operations in
  a nested `Instruction`. ([#4008]) ([**@simon1hofmann**])
- 🐛 Fold powers and inverses of standard gates during Qiskit export and
  preserve relative phases in modified controlled gates and nested powers.
  ([#3490], [#3924], [#3979]) ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Apply a power to the entire gate sequence when exporting composite gates to
  Qiskit and QPY. ([#4010]) ([**@simon1hofmann**], [**@burgholzer**])
- 🐛 Preserve input layouts and symbolic parameters of controlled and inverted
  gates through QPY and identify the target required by opaque operations.
  ([#3030], [#3639], [#3981], [#3982]) ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Preserve classical output names in placed Qiskit circuits, balance
  conditions on wide register views, and return empty memory for circuits
  without classical bits. ([#3113], [#3313], [#4009]) ([**@burgholzer**],
  [**@simon1hofmann**])
- 🐛 Propagate malformed provider results as errors during Catalyst execution.
  ([#3047]) ([**@burgholzer**])
- 🐛 Prevent crashes when loading CUDA-Q and MQT Core in either order on Apple
  silicon. ([#4026]) ([**@simon1hofmann**])

#### Jobs and simulation

- 🐛 Retry only confirmed failures in Qiskit and PennyLane batches, resume
  declined entries with `submit()`, and report the job status, available ID, and
  program indices for uncertain outcomes. ([#3114], [#3348], [#3349], [#3943])
  ([**@burgholzer**])
- 🐛 Keep valid installed QDMI devices available when another package advertises
  an invalid manifest and identify the affected registry field in diagnostics.
  ([#3655], [#3795], [#3834]) ([**@simon1hofmann**], [**@burgholzer**])
- 🐛 Preserve empty keys in sparse QDMI results, distinguish them from empty
  results, and reject unterminated keys. ([#3027], [#3112], [#3656])
  ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Assign distinct DDSIM job IDs across sessions within a running device
  instance and treat IDs as opaque strings. ([#3698]) ([**@burgholzer**])
- 🐛 Recognize Quil in supported formats, reject null handles in device lists,
  and report unsupported reserved job properties on builtin devices. ([#3441],
  [#3753], [#3906]) ([**@burgholzer**])
- 🐛 Check QIR formats and profiles at DDSIM submission and execute advertised
  native OpenQASM 2 gates, including `gpi`, `gpi2`, and `sqrt_iswap`. ([#3056],
  [#3225]) ([**@burgholzer**])
- 🐛 Return empty counts for zero shots and empty sampling results for DDSIM
  jobs without a shot count. ([#3088], [#3170]) ([**@burgholzer**])
- 🐛 Use named pipes for DDSIM worker communication on Windows. ([#3143])
  ([**@burgholzer**])
- 🐛 Require a classical bit output for CLI source counts, forward `--seed` for
  QPY and IQM JSON, and report failed jobs before reading results. ([#3138],
  [#3346]) ([**@burgholzer**])
- 🐛 Preserve feedback on measured OpenQASM 3 registers and keep temporary bits
  out of decoded QDMI results. ([#3516]) ([**@burgholzer**])
- 🐛 Exclude temporary QPY measurement bits when decoding device counts and
  shots. In C++, return `llvm::Expected<mlir::QPYExport>` from
  `mlir::QPYExporter` callbacks. Set `payload` to the serialized circuit and
  `rawWidth` to its classical bit count, including temporary bits. ([#4006])
  ([**@simon1hofmann**], [**@burgholzer**])
- 🐛 Simulate custom gate calls inside controls, inverses, and powers, including
  calls with runtime parameters. ([#3980]) ([**@simon1hofmann**],
  [**@burgholzer**])
- 🐛 Reject incompatible nonzero vector widths, distinguish global phases from
  scaled identities, and correct scalar expectations, sparse matrices, cached
  sums, and parallel DD sampling. ([#3298], [#3299], [#3301], [#3561], [#3653],
  [#3764]) ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Preserve the normalization of shared subdiagrams when reading binary
  decision diagrams. ([#3405], [#3406]) ([**@burgholzer**])
- 🐛 Reject invalid widths and trace masks in the Python decision diagram
  operations `matrix_kronecker`, `vector_kronecker`, `trace`, and
  `partial_trace` with `ValueError`. In C++, check the returned
  `llvm::Expected`.
  ([e93a47a](https://github.com/munich-quantum-toolkit/core/commit/e93a47aa320b3d086f6a9e1e3f1dd8bdf9bd5f07))
  ([**@burgholzer**])
- 🐛 Report a generation error when the compiler cannot represent a distillation
  workspace. ([#3377]) ([**@burgholzer**])

#### Installation and builds

- 🐛 Honor the LLVM and MLIR SDK selected by the embedding project, verify
  public headers separately from TableGen fragments, and reject incompatible
  LLVM libraries or ABI headers. ([#3290], [#3291], [#3292]) ([**@burgholzer**])
- 🐛 Require NumPy 2 or newer for the `qiskit` and `pennylane` extras. Declare
  Python binding dependencies and preserve compatibility with older supported
  interpreters in stable ABI wheels built with CPython 3.15. ([#3229], [#3253],
  [#3657]) ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Fix Python extension imports in GCC unity builds and QIR JIT compilation
  with MSVC 19.52. ([#3284], [#3505]) ([**@burgholzer**], [**@simon1hofmann**])

### Removed

- 🔥 Remove text serialization for decision diagrams. Convert text to binary
  with MQT Core 4.2, then drop the `binary` argument from Python’s `to_bytes`
  and `from_bytes`. ([#3477]) ([**@burgholzer**])
- 🔥 Remove `dd::Package::reduceAncillae` and `dd::Package::reduceGarbage`.
  ([#3477]) ([**@burgholzer**])
- 🔥 Remove `dd/MatrixComparison.hpp`, including `dd::compareToIdentity` and
  `dd::isCloseToDiagonal`. These Frobenius distance checks have no direct
  replacement. ([#3477]) ([**@burgholzer**])
- 🔥 Remove `mqt.core.__version__` and `mqt.core.version_info`. Query the
  installed distribution with `importlib.metadata.version("mqt.core")`.
  ([#3245]) ([**@denialhaag**])
- 🔥 Remove `QDMIDevice.execution_time`. Measure elapsed time around the
  execution call. ([#3691]) ([**@burgholzer**])
- 🔥 Remove `mlir::qco::sampleShots` and the individual shot output of
  `mlir::qco::sample`. Use `sample` for counts with an optional worker callback.
  ([#3677], [#3919]) ([**@burgholzer**])
- 🔥 Remove the standalone LLVM-to-IQM converter and its `MLIRIQMTarget`
  library. Use `QCProgram::intoIQMJSON` for placed circuits. ([#3950])
  ([**@burgholzer**])
- 🔥 Remove raw `OpenQASMProgram` input from the C++ `CompilerInput` variant.
  Parse the source with `QCProgram::fromOpenQASMString` and check for failure
  before compilation. ([#3681]) ([**@burgholzer**])
- 🔥 Stop installing the OpenQASM frontend headers `Frontend.h` and
  `GateCatalog.h` and remove `OpenQASMImportOptions::maxOperations`. Use
  `translateOpenQASMToQC` for direct import. ([#3486]) ([**@burgholzer**])
- 🔥 Remove indexed modifier-body queries in QC and QCO and the redundant
  `getTied…` methods on QCO branches. ([#3670], [#3676]) ([**@burgholzer**])
- 🔥 Remove the QCO program graph walker, its callback types,
  `WireTraversalTraits`, and the public helpers for dead gates, remainders, and
  Pauli angles. ([#3667], [#3916]) ([**@burgholzer**])
- 🔥 Remove `mlir::moveRegion`, the MLIR box printer, and unused compiler
  helpers. Use MLIR’s region rewriting and printing APIs directly. ([#3220],
  [#3716], [#3754]) ([**@burgholzer**], [**@denialhaag**])
- 🔥 Remove `dd::intToBinaryString`. For positive widths,
  `std::format("{:0{}b}", value, width)` sets a minimum width. Mask the value
  first to keep only the low bits. Return an empty string for width zero.
  ([#3717]) ([**@burgholzer**])

## [4.2.1] - 2026-11-14

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#421)._

### Added

- ✨ Profile native compilation with CLI pass timing and action traces, or
  `CompilationOptions(trace_file=...)` in Python. Traces cover native import,
  compilation, and export; use a separate trace file for each program. ([#2791])
  ([**@flowerthrower**], [**@burgholzer**])
- ✨ Use the built-in DDSIM simulator through the public Qiskit `DDSIMBackend`,
  with optional `num_qubits`, `seed_simulator`, and `max_workers` settings.
  Seeded circuits retain their streams across split submissions and retries.
  ([#2995], [#3008]) ([**@burgholzer**])
- ✨ Reproduce PennyLane DDSIM samples across submission boundaries with
  `DDSIMDevice(seed=...)`. Streams advance per program across calls on the
  device and retain their original seeds on retries. This option does not apply
  to Catalyst-compiled QNodes. ([#3003]) ([**@burgholzer**])
- ✨ Configure ordinary and Catalyst-compiled PennyLane QNodes with
  `compile_options`. Observe ordinary QNode compilation by overriding
  `QDMIDevice.prepare_program`. ([#3005]) ([**@burgholzer**])
- ✨ Check QDMI job support without submission through C++ `Device::supportsJob`
  and Python `Context.supports`. ([#3015]) ([**@burgholzer**])

### Fixed

- 🐛 Keep symmetric entangler decompositions in program-qubit order before
  adapting native operands to supported device loci, avoiding gate-count
  differences between equivalent ordered loci. ([#2996]) ([**@burgholzer**])
- 🐛 Import Qiskit's `GlobalPhaseGate` directly and preserve controlled and
  inverse phase gates on round trips. ([#2999]) ([**@burgholzer**])
- 🐛 Release completed Qiskit and PennyLane QDMI jobs and their native result
  buffers when their last reference is dropped, without waiting for cyclic
  garbage collection. Jobs retaining raised exceptions can still require cyclic
  collection. ([#3004]) ([**@burgholzer**])
- 🐛 Apply requested shots before QDMI program-list validation and split
  declined batches into fewer accepted jobs while preserving program order and
  results. Devices with an upper program-count limit can accept 128 programs as
  two jobs of 64 instead of 128 individual jobs. ([#3015]) ([**@burgholzer**])
- 🐛 Locate QDMI libraries relative to the launched executable on macOS when
  hard-linked executables share the same file. ([#3014]) ([**@burgholzer**])
- 🐛 Simulate target-native IonQ programs on DDSIM by accepting `gpi`, `gpi2`,
  and `zz` in the default OpenQASM import mode and QIR runtime. OpenQASM gate
  parameters use radians; strict import mode is unchanged. ([#3019])
  ([**@burgholzer**])

### Changed

- 🐍 Require Python 3.11.5 or newer. ([#3018]) ([**@burgholzer**])
- ⚡ Reduce Python extension loading overhead on macOS by using two-level symbol
  lookup. ([#3009]) ([**@burgholzer**])

## [4.2.0] - 2026-11-10

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#420)._

MQT Core 4.2 adds classical arrays, gate-set synthesis, resonator-mediated
compilation, and shared native execution for Qiskit, PennyLane, and Catalyst.
New command-line workflows combine compilation, benchmarks, and simulation.
Performance work reduces compiler search, synthesis, DD sampling, and result
processing overhead.

### Added

#### Compiler APIs and representations

- ✨ Preserve named inputs through `jeff` exchange and bind fixed-length
  floating-point array parameters from Python sequences or NumPy arrays. Use
  `bind_parameters(copy=True)` to retain an unbound program. ([#2683], [#2798],
  [#2802], [#2884]) ([**@denialhaag**], [**@burgholzer**])
- ✨ Expose cached quantum resource and gate metrics to C++ compiler passes
  through `QuantumProgramAnalysis`. ([#2789]) ([**@simon1hofmann**])
- ✨ Select compiler output independently of the target, including Qiskit
  circuits, and compile program sequences with one target snapshot. ([#2801],
  [#2830]) ([**@burgholzer**])

#### Compilation for devices

- ✨ Borrow available clean or dirty ancillas to reduce multi-controlled gate
  costs, restoring their states and correlations without allocating more qubits.
  ([#2797], [#2977], [#2985]) ([**@simon1hofmann**], [**@burgholzer**])
- ✨ Compile static circuits for resonator-mediated devices with native MOVE/CZ
  sequences and logical output mappings. ([#2927], [#2953], [#2978])
  ([**@burgholzer**], [**@denialhaag**])
- ✨ Run target preparation, placement, synthesis, and finalization as custom
  pass sequences while retaining target and layout metadata. ([#2931], [#2933])
  ([**@simon1hofmann**], [**@burgholzer**])
- ✨ Synthesize a gate set without device placement through
  `CompilerTarget.for_gate_set`, with strict Qiskit target import and preserved
  program qubit order. ([#2935], [#2936]) ([**@simon1hofmann**],
  [**@burgholzer**])
- ✨ Recompile mapped Qiskit circuits with `ignore_input_layout=True` and omit
  exported layout metadata with `include_output_layout=False`. ([#2944])
  ([**@simon1hofmann**])

#### Program import and exchange

- ✨ Support fixed-size, multidimensional OpenQASM arrays with copies, slices,
  runtime ranges, concatenation, size queries, and iteration. Preserve their
  storage through OpenQASM, `jeff`, device mapping, DD execution, and Adaptive
  QIR. ([#2573], [#2574], [#2577], [#2580], [#2581], [#2582], [#2583], [#2584],
  [#2585], [#2590], [#2591], [#2595], [#2819], [#2823], [#2890])
  ([**@simon1hofmann**], [**@burgholzer**], [**@denialhaag**])
- ✨ Export QPY 17, IQM JSON, and OpenQASM 2 through the shared compiler and
  QDMI adapters. Retain native gate names, physical placement, and logical
  readout in reusable compiled programs. ([#2759], [#2769], [#2872], [#2874],
  [#2875], [#2886], [#2928], [#2930], [#2957]) ([**@simon1hofmann**],
  [**@burgholzer**])
- ✨ Export Boolean results and runtime-indexed classical-bit reads to Qiskit.
  ([#2813]) ([**@burgholzer**])
- ✨ Import OpenQASM 2 opaque gates and select OpenQASM 3.0 or 3.1 according to
  the emitted syntax and receiver constraints. ([#2869], [#2875])
  ([**@burgholzer**])
- ✨ Emit the minimum required QIR version and use static result IDs for
  eligible Adaptive QIR scalar and fixed-array outputs. ([#2877], [#2893],
  [#2901]) ([**@burgholzer**], [**@simon1hofmann**])
- ✨ Recover supported counted while loops for payloads that require counted
  iteration or full unrolling. ([#2913]) ([**@simon1hofmann**])

#### Decision diagrams and execution

- ✨ Compile PennyLane QNodes and Catalyst programs through a shared native QDMI
  device model. Preserve logical wire order and evaluate supported aggregate
  measurements from provider counts. Catalyst remains optional. ([#2767],
  [#2987]) ([**@burgholzer**])
- ✨ Evaluate sparse real Pauli sums directly on DD states and provide the
  Qiskit `DDEstimator` primitive for exact local expectations without dense
  state or matrix extraction. ([#2849], [#2965]) ([**@burgholzer**])
- ✨ Sample and simulate QIR programs through the program and top-level Python
  APIs, using the isolated DDSIM worker. ([#2883]) ([**@burgholzer**])
- ✨ Set a DDSIM session width through `custom1` to avoid constructing
  maximum-width device targets for small programs. ([#2894]) ([**@burgholzer**])
- ✨ Compile, generate benchmarks, simulate locally, and run on QDMI devices
  through `mqt-core` subcommands, also available through `uvx mqt-core` and
  `python -m mqt.core`. ([#2925], [#2961]) ([**@burgholzer**])
- ✨ Trace individual DDSIM program completion times with
  `MQT_CORE_DDSIM_PROGRAM_TRACE`. ([#2938]) ([**@burgholzer**])
- ✨ Compare matrix DDs with identity, with or without global phase, and test
  measured-output diagonal blocks using normalized Frobenius distances.
  ([#2943]) ([**@burgholzer**])

#### Structured benchmarks

- ✨ Add quantum fan-out and parameterized MaxCut QAOA benchmarks with C++,
  Python, JSON, and structured program generation. ([#2780], [#2788])
  ([**@denialhaag**], [**@burgholzer**])

### Changed

#### Compiler APIs and representations

- ⚡ Reduce conversion, Qiskit translation, binding, and register-processing
  overhead, and avoid repeated compiler cleanup and QIR export preparation.
  ([#2716], [#2787], [#2800], [#2807], [#2810], [#2815], [#2830], [#2834],
  [#2878], [#2898], [#2917], [#2966], [#2967], [#2976]) ([**@simon1hofmann**],
  [**@burgholzer**], [**@MatthiasReumann**])
- ♻️ Make `QCProgramBuilder` and `QCOProgramBuilder` return only the requested
  output data. Programs without output no longer return an integer status code.
  These builders infer output types from `finalize(values)`; `QIRProgramBuilder`
  keeps its integer status return by default. ([#2777]) ([**@burgholzer**])
- ♻️ Consume typed MLIR inputs during compilation and OpenQASM export, including
  on failure. Pass `copy=True` to retain the source. ([#2815])
  ([**@burgholzer**])
- ♻️ Separate direct serialization and classical cleanup from quantum
  optimization. Use compilation or explicit optimizing passes to prepare loops,
  cancel gates, or fuse operations. ([#2867], [#2870], [#2880])
  ([**@burgholzer**])

#### Compilation for devices

- ⚡ Retain the best refinement placement and use at least eight layout trials
  and two refinement rounds by default. Reduce mapping search storage, duplicate
  states, and reconciliation work. ([#2701], [#2921], [#2964], [#2971], [#2975],
  [#2988], [#2989]) ([**@MatthiasReumann**], [**@burgholzer**])
- ⚡ Reduce native synthesis and decomposition work, merge diagonal rotations
  across independent gates, and retain numerical Z frames until emission.
  Eligible runtime Pauli rotations can omit an entangler within the
  per-decomposition fidelity floor. ([#2775], [#2776], [#2891], [#2910],
  [#2912], [#2959], [#2962], [#2972], [#2973]) ([**@burgholzer**],
  [**@simon1hofmann**])

#### Builds and C++ interfaces

- ♻️ Consolidate Python bindings into one native extension and make the QDMI C++
  client and benchmark libraries static. Public Python import paths remain
  available. ([#2545], [#2824], [#2857]) ([**@burgholzer**])
- 🔧 Install LLVM/MLIR automatically during CMake setup when no compatible SDK
  is available. Wheels use LLVM/MLIR 23.1.4. ([#2766], [#2881])
  ([**@burgholzer**], [**@denialhaag**])
- ♻️ Move OpenQASM translation and QCO linearity declarations to their owning
  headers. ([#2770], [#2903]) ([**@burgholzer**], [**@denialhaag**])
- ♻️ Replace native JSON interfaces with LLVM JSON and DD stream interfaces with
  LLVM streams and borrowed byte input. Rename `export2Dot` to `exportToDot`.
  ([#2824], [#2839], [#2840], [#2843], [#2846]) ([**@burgholzer**],
  [**@denialhaag**])
- ♻️ Rename the C++ weak-measurement Grover benchmark to
  `GroverWeakMeasurement`, matching its Python and JSON names. ([#2825])
  ([**@denialhaag**])
- ♻️ Return owned LLVM errors from fallible DD, compiler, QIR runtime, and QDMI
  C++ APIs. Python bindings continue to raise exceptions. ([#2852], [#2853],
  [#2854], [#2855], [#2856], [#2857], [#2858], [#2859]) ([**@burgholzer**])

#### Runtime and client behavior

- 📦 Require Qiskit 2.5 or later, with bundled adapters for 2.5 and 2.6 and
  optimistic support for later minor versions. ([#2764], [#2868], [#2873])
  ([**@burgholzer**])
- ⚡ Reduce DDSIM result retention, worker shutdown, and QIR JIT overhead.
  ([#2782], [#2860], [#2865], [#2924], [#2970]) ([**@burgholzer**])
- ⚡ Share DD sampling work across shots, loops, branches, and helper calls,
  retaining compact histograms until expanded samples are requested. ([#2821],
  [#2822], [#2836], [#2837], [#2986]) ([**@burgholzer**])
- ⚡ Reduce DD node allocation and complex-multiplication overhead. ([#2831],
  [#2833]) ([**@burgholzer**])
- ⚡ Return writable, independently owned NumPy arrays from dense QDMI
  statevector and probability getters. ([#2882]) ([**@burgholzer**])
- ⚡ Share native QDMI submission and logical result decoding across Qiskit,
  PennyLane/Catalyst, and command-line execution. Reduce target setup and
  ordered-sample expansion. ([#2954], [#2955], [#2960], [#2990])
  ([**@burgholzer**])

#### Documentation and development

- 📝 Improve guides, terminology, generated C++ references, and documentation
  builds. ([#2772], [#2851], [#2941], [#2968], [#2993]) ([**@burgholzer**],
  [**@denialhaag**])

### Fixed

#### Program import and exchange

- 🐛 Fix OpenQASM integer conversions, constant gate expressions, large
  registers, and explicit standard-library gate definitions. ([#2778], [#2806],
  [#2817], [#2879], [#2946]) ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Preserve bound Qiskit circuit names, advertised QDMI feedback, controlled
  standard gates, and barrier labels. ([#2844], [#2845], [#2932], [#2940])
  ([**@burgholzer**], [**@simon1hofmann**])

#### Compiler transformations

- 🐛 Preserve builder ownership, quantum wire correspondence, and register-slot
  restoration. Reject repeated extraction, implicit quantum captures, and
  statically aliased qubit operands before conversion. ([#2716], [#2889],
  [#2892], [#2904], [#2918], [#2920]) ([**@simon1hofmann**], [**@burgholzer**],
  [**@denialhaag**])
- 🐛 Preserve QIR output order and resource lifetimes, and validate Adaptive QIR
  switch bounds. ([#2774], [#2914]) ([**@burgholzer**])
- 🐛 Preserve aliased classical feedback ordering during placement and routing.
  ([#2812]) ([**@burgholzer**])
- 🐛 Preserve indexed target compilation and check bounded-loop constraints
  before QIR lowering. ([#2895], [#2896], [#2906]) ([**@burgholzer**],
  [**@simon1hofmann**], [**@denialhaag**])
- 🐛 Compile and serialize native GPi/GPi2 pulse targets with the correct
  parameter signatures and phase. ([#2929]) ([**@burgholzer**])
- 🐛 Prevent canonicalization cycles involving controlled gates and tensor
  operations. ([#2966]) ([**@burgholzer**])
- 🐛 Decompose controlled two-qubit Pauli rotations while preserving runtime
  angles and conditional phase. ([#2980]) ([**@simon1hofmann**])

#### Decision diagrams and execution

- 🐛 Preserve small benchmark probabilities and avoid premature underflow in
  squared Hellinger fidelity. ([#2803]) ([**@denialhaag**], [**@burgholzer**])
- 🐛 Validate DD widths, indices, and allocation sizes, preserve ownership on
  allocation failure, and make SVG export portable. ([#2814], [#2841], [#2842])
  ([**@burgholzer**], [**@denialhaag**])
- 🐛 Give DDSIM batch programs distinct seeded streams and make seeded adaptive
  sampling independent of granted worker slots. ([#2937], [#2958])
  ([**@burgholzer**])

### Removed

- 🔥 Remove Python Qiskit serializer registration and provider serializer entry
  points. Use the shared native compiler and serialization APIs. ([#2886])
  ([**@burgholzer**])
- 🔥 Move the Slurm Playground and deployment examples to [MQSC Orchestrator].
  ([#2991]) ([**@burgholzer**])

## [4.1.1] - 2026-10-13

### Fixed

- 🐛 Fix release wheel tests by including the Slurm example files and preserving
  programs reused after Qiskit export. ([#2758]) ([**@burgholzer**])

## [4.1.0] - 2026-10-13

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#410)._

MQT Core 4.1 adds program inspection and parameter binding, broader device
compilation, native multi-program execution, and new structured benchmarks.
Performance work reduces compiler overhead, DD allocations, and result copies.
The release parallelizes eligible adaptive sampling and optimizes release builds
and wheels.

### Added

#### Compiler APIs and representations

- ✨ Add `QCProgram.inspect()` and `QCOProgram.inspect()` for qubit resources,
  control flow, and gate and operation histograms. Gate counts describe the
  static program, not the number of gates executed by loops or branches.
  ([#2260]) ([**@denialhaag**], [**@simon1hofmann**], [**@burgholzer**])
- ✨ Inspect and partially bind named floating-point inputs with `parameters`
  and `bind_parameters()`. Support OpenQASM `input float` and Qiskit parameter
  exchange; bind inputs before QIR lowering. ([#2660]) ([**@simon1hofmann**],
  [**@burgholzer**])

#### Compilation for devices

- ✨ Control compiler randomness, mapping trials, refinement, lookahead, and
  search memory through shared C++, Python, and `mqt-cc` options. ([#2551],
  [#2615]) ([**@simon1hofmann**], [**@burgholzer**])
- ✨ Retain placement and routing metadata through QC/QCO and Qiskit exchange,
  including routing through unused device qubits. ([#2553])
  ([**@simon1hofmann**], [**@burgholzer**])
- ✨ Import Qiskit device targets and support fixed or bounded native
  parameters. Add structural IBM Heron and Nighthawk device models. ([#2575],
  [#2578], [#2655]) ([**@simon1hofmann**], [**@burgholzer**])
- ✨ Compile with `mqt-cc --target` from a saved target description without
  opening a QDMI device. Serialize Python targets with `str(target)` and select
  the output with `--payload-spec`. ([#2754]) ([**@burgholzer**])

#### Optimization and synthesis

- ✨ Synthesize constant two-qubit blocks and gates with runtime parameters for
  native gate sets, including fixed-angle pulses and bounded entanglers.
  ([#2537], [#2575], [#2578]) ([**@simon1hofmann**], [**@burgholzer**])
- ✨ Add the GPI single-qubit synthesis basis for targets with GPI/GPI2 pulses
  at arbitrary azimuths. Use at most three pulses for constant and runtime
  single-qubit unitaries while preserving global phase. ([#2753])
  ([**@burgholzer**])
- ✨ Combine successive controlled gates and simplify adjacent controlled
  inverse pairs and constant rotations while respecting native-gate constraints.
  ([#2741], [#2752]) ([**@burgholzer**])
- ✨ Decompose runtime multi-controlled phase gates without additional qubits.
  ([#2743]) ([**@burgholzer**])

#### Program import and exchange

- ✨ Support OpenQASM register slices and bounded unitary gate loops. Preserve
  borrowed registers and structured loops through supported compilation and
  execution paths. ([#2546], [#2566], [#2567], [#2679], [#2743])
  ([**@simon1hofmann**], [**@burgholzer**])
- ✨ Exchange `jeff` through C++ Cap'n Proto messages and Python segment views
  without flattening messages into bytes. ([#2707]) ([**@denialhaag**],
  [**@burgholzer**])

#### Decision diagrams and execution

- ✨ Submit program lists as native QDMI jobs with per-program status and
  results. Execute DDSIM programs in isolated workers so a failed program does
  not discard successful siblings. ([#2373]) ([**@burgholzer**], [**@ystade**])
- ✨ Recover partial Qiskit and PennyLane batches while retaining accepted work
  and successful results. Retries are explicit or opt-in; uncertain outcomes do
  not trigger automatic resubmission. ([#2373], [#2625]) ([**@burgholzer**],
  [**@ystade**])
- ✨ Forward device-specific Qiskit execution options and accept exact byte
  payloads for custom QDMI job parameters. ([#2618], [#2629]) ([**@marcelwa**],
  [**@burgholzer**])
- ✨ Use optional PyGraphviz 2 or newer for DD SVG export, retaining the system
  Graphviz fallback. ([#2563]) ([**@denialhaag**])

#### Structured benchmarks

- ✨ Add W-state preparation, weak-measurement Grover search, semiclassical Shor
  factoring, and concatenated 15-to-1 magic-state distillation with five qubits
  per level. ([#2542], [#2543], [#2602], [#2605], [#2676]) ([**@burgholzer**],
  [**@denialhaag**])

#### Documentation and development

- 📝 Provide a shared Slurm playground for classical and quantum workloads, QDMI
  device monitoring, and persistent accounting. ([#2599]) ([**@flowerthrower**],
  [**@burgholzer**])

### Changed

#### Compiler APIs and representations

- ♻️ Adopt `CompilationOptions` for program compilation and pass pipelines.
  ([#2551]) ([**@simon1hofmann**], [**@burgholzer**])
- ♻️ Use LLVM results for fallible C++ Program APIs and benchmark generation.
  ([#2733]) ([**@burgholzer**])
- ♻️ Make compiler output easier to read with register names, compact OpenQASM
  controlled-gate names, and shorter custom QCO assembly. Saved QCO text needs
  the syntax update described in the upgrade guide. ([#2738], [#2755])
  ([**@burgholzer**])
- ♻️ Consume QC and QCO programs during `to_qiskit()` export, including on
  failure. Pass `copy=True` to preserve the source. ([#2757])
  ([**@burgholzer**])
- ♻️ Include measurements and resets in QC gate counts. ([#2260])
  ([**@denialhaag**], [**@simon1hofmann**], [**@burgholzer**])
- ♻️ Require quantum results in input order in functions and structured regions.
  ([#2546], [#2743]) ([**@burgholzer**], [**@simon1hofmann**])
- ♻️ Stop inserting OpenQASM runtime assertions and require caller validation.
  ([#2546]) ([**@burgholzer**], [**@simon1hofmann**])
- ⚡ Reduce conversion, QCO traversal, and pipeline verification overhead, skip
  redundant target liveness analysis for eligible flat programs, and share
  compiler workers between retained programs. ([#2647], [#2654], [#2687],
  [#2690], [#2691], [#2695], [#2698], [#2740], [#2751], [#2756])
  ([**@simon1hofmann**], [**@denialhaag**], [**@burgholzer**],
  [**@MatthiasReumann**])

#### Compilation for devices

- ♻️ Require a common single-qubit synthesis basis for explicit native-operation
  targets. ([#2575]) ([**@simon1hofmann**], [**@burgholzer**])
- ⚡ Rank routes by estimated native two-qubit gate count and depth, skip
  placement search for already executable layouts, and bound and reuse search
  storage. ([#2544], [#2547], [#2549], [#2607], [#2612], [#2686])
  ([**@burgholzer**], [**@MatthiasReumann**], [**@simon1hofmann**])
- ⚡ Remove terminal SWAPs before placement when final wire permutations can be
  absorbed. ([#2720]) ([**@burgholzer**])

#### Builds and supported configurations

- 🔧 Require LLVM/MLIR 23.1 or newer for all source builds and provide the C++
  SDK through source installations. Wheels retain the QDMI C runtime and include
  `mqt-cc`. ([#2715], [#2732]) ([**@burgholzer**])
- ⚡ Optimize release wheels with assertion-free LLVM/MLIR 23.1.2 SDKs and LTO,
  share native code, and cache incremental links. ([#2678], [#2715], [#2730])
  ([**@burgholzer**])
- 📦 Use QDMI 1.4.0 and nanobind 3.1, and limit the optional Qiskit dependency
  to 2.x. Compiler import/export continues to require Qiskit 2.5.x. ([#2229],
  [#2233], [#2623], [#2633], [#2739]) ([**@denialhaag**], [**@burgholzer**],
  [**@ystade**])
- 📦 Emit [PEP 794] import metadata and test Python 3.15. ([#2608], [#2646])
  ([**@denialhaag**], [**@burgholzer**])

#### Structured benchmarks

- ⚡ Generate compact phase computations for QPE, QFT addition, modular
  multiplication, and Shor. Reduce repeated measurement-feedback calculations in
  iterative QPE, semiclassical QFT, and Shor. ([#2697]) ([**@burgholzer**])

#### Runtime and client behavior

- ♻️ Defer selected Python imports until first use on Python 3.15. Older Python
  versions retain eager imports. ([#2744]) ([**@denialhaag**])
- ♻️ Support replaceable QDMI drivers and session-based discovery. Move manifest
  configuration to `builtin_driver`. ([#2229]) ([**@burgholzer**],
  [**@ystade**])
- ♻️ Reject empty `MQT_CORE_QDMI_CONFIG_FILE` and `MQT_CORE_QDMI_CONFIG_JSON`
  values. Unset these variables to use automatic discovery without an override.
  ([#2732]) ([**@burgholzer**])
- ♻️ Replace C++ DD edge methods with free functions for vector and matrix DDs.
  ([#2718]) ([**@burgholzer**])
- ⚡ Parallelize eligible adaptive DDSIM and QCO sampling. Reproducing ordered
  shots requires both a fixed seed and the same effective worker count.
  ([#2644]) ([**@burgholzer**])
- ⚡ Reduce DD allocation and result-copy overhead, including sparse and dense
  probability extraction and counts-only sampling. ([#2561], [#2604], [#2637],
  [#2730], [#2737]) ([**@burgholzer**], [**@simon1hofmann**])
- ⚡ Optimize nonterminal QIR JIT code and reduce Qiskit and PennyLane result
  decoding work. ([#2740]) ([**@burgholzer**])

### Fixed

#### Program import and exchange

- 🐛 Import array-valued Qiskit gate parameters and preserve free-parameter
  identities and controlled composite gates. ([#2550], [#2552], [#2565])
  ([**@simon1hofmann**], [**@burgholzer**])
- 🐛 Preserve structured OpenQASM export and source gate names, and avoid
  generated-helper collisions. ([#2680], [#2742]) ([**@simon1hofmann**],
  [**@burgholzer**])
- 🐛 Preserve classical bit declarations inside loops and branches during
  OpenQASM and Qiskit export. Restore zero-initialized local bits on each block
  entry in Qiskit. ([#2755]) ([**@burgholzer**])
- 🐛 Preserve classical-register initialization and helper captures through
  structured `jeff` round trips. ([#2567], [#2624]) ([**@denialhaag**],
  [**@simon1hofmann**], [**@burgholzer**])

#### Compiler transformations

- 🐛 Preserve symbolic Euler chains and lower nested modifiers in controlled
  composites. Handle runtime phases and global phases in classical control flow.
  ([#2559], [#2594], [#2624]) ([**@simon1hofmann**], [**@denialhaag**],
  [**@burgholzer**])
- 🐛 Preserve classical QCO builder values and forwarded idle-loop qubit
  producers. ([#2560], [#2610]) ([**@simon1hofmann**], [**@burgholzer**])

#### Decision diagrams

- 🐛 Preserve wide states, extreme magnitude sums, and matrix root scales. Keep
  hashing and shared addition caches consistent. ([#2606], [#2609], [#2617],
  [#2636], [#2637]) ([**@burgholzer**], [**@simon1hofmann**])
- 🐛 Fix DD text parsing, reject malformed records and invalid capacities or
  fidelity indices, and report file-write failures. ([#2731], [#2734])
  ([**@burgholzer**])

#### Device access and builds

- 🐛 Contain native allocation failures and isolate unrecoverable DDSIM runtime
  failures. ([#2668], [#2715]) ([**@akshaysoftware**], [**@burgholzer**])
- 🐛 Validate QIR ABI and runtime calls, and preserve output through JIT
  teardown. ([#2731], [#2734]) ([**@burgholzer**])
- 🐛 Preserve consumer CMake settings and fix Windows exports and relative
  provider paths. ([#2717], [#2719], [#2730], [#2731]) ([**@burgholzer**])

### Removed

- 🔥 Remove obsolete QDMI metadata, calibration APIs, and
  `ProgramFormat.BATCH_JOB`. Use provider APIs for calibration and native
  program lists for batches. ([#2233], [#2373]) ([**@burgholzer**],
  [**@ystade**])
- 🔥 Remove packaged Slurm device-opening adapters. Pass explicit device IDs to
  the built-in driver and request the matching Slurm licenses. ([#2599])
  ([**@flowerthrower**], [**@burgholzer**])

## [4.0.0] - 2026-09-11

### MQT Core 4: a compiler foundation built on MLIR and LLVM

MQT Core 4 is a major architectural release centered on the
**MQT Compiler Collection**, a quantum-classical compilation framework built on
**MLIR and LLVM**. It replaces the classic circuit representation with a
compiler infrastructure that connects program import, optimization, hardware
mapping, program exchange, and execution through C++, Python, and `mqt-cc`.

The new foundation makes quantum operations and classical computation part of
the same structured program. Quantum dialects work with MLIR's classical
arithmetic, functions, and control flow, so the compiler can represent loops,
reusable functions, and measurement feedback throughout supported pipelines.

The central changes are:

- **A new program model.** QC provides reference-based quantum operations for
  frontend interoperability; QCO uses linear quantum values for transformations.
  QTensor and CBit represent quantum and classical registers. Typed programs,
  builders, and verifiers expose this structure to compiler users and
  developers.
- **A shared, extensible compilation pipeline.** Import OpenQASM or Qiskit,
  inspect intermediate representations, compose optimization passes, synthesize
  gates, and place and route programs for a device's operations and topology.
  Python, C++, and the command-line driver use the same compiler infrastructure.
- **Compilation connected to execution.** Exchange structured programs through
  jeff or emit OpenQASM and QIR. QIR lowering produces LLVM text or bitcode for
  Base and Adaptive profiles; DDSIM uses LLVM JIT compilation and the DD runtime
  to execute supported QIR through QDMI. QCO also supports direct DD simulation,
  sampling, and unitary construction.
- **Workflows built around the compiler.** Typed benchmarks, SDK integrations,
  device-directed compilation, and six executable tutorials connect program
  construction to results. Python wheels include the compiler and local
  simulator; source builds enable the LLVM/MLIR compiler by default.

**Upgrading from v3 requires an explicit migration.** Classic circuit APIs,
including `QuantumComputation`, are removed. The low-level DD and QDMI libraries
remain available. Start with the [v3-to-v4 upgrade guide](UPGRADING.md#400) for
the new program model, migration paths, API replacements, and build changes
relative to v3.10.0. The entries below retain the contributing PRs and authors.

### Added

#### Compiler APIs and representations

- ✨ Introduce the MLIR/LLVM-based MQT Compiler Collection with typed QC, QCO,
  OpenQASM, jeff, and QIR programs; shared C++ and Python compilation APIs;
  inspection methods; and the `mqt-cc` driver. ([#1264], [#1470], [#1471],
  [#1815], [#1914], [#2149], [#2343], [#2519]) ([**@burgholzer**],
  [**@denialhaag**], [**@simon1hofmann**], [**@taminob**])

- ✨ Add QC/QCO program builders with implicit locations, tracked qubits and
  tensors, register names, gate matrices, and checked linear quantum values.
  Preserve caller-owned inputs and reject invalid programs at checked
  boundaries. ([#1402], [#1428], [#1430], [#1443], [#1446], [#1465], [#1472],
  [#1474], [#1510], [#1542], [#1580], [#1602], [#1620], [#1623], [#1626],
  [#1627], [#1728], [#1730], [#1781], [#1869], [#1872], [#2014], [#2017],
  [#2136], [#2213], [#2220], [#2266], [#2295], [#2296], [#2300], [#2514])
  ([**@burgholzer**], [**@denialhaag**], [**@li-mingbao**],
  [**@MatthiasReumann**], [**@simon1hofmann**], [**@taminob**])

- ✨ Represent classical registers and structured `if`, `for`, `while`, and
  switch control flow across QC and QCO, including `break`, `continue`, wide
  register arithmetic, and reusable quantum functions with tracked wire
  correspondence. ([#1506], [#1638], [#1700], [#1717], [#1749], [#1806],
  [#1808], [#1824], [#1925], [#1927], [#1935], [#1936], [#1938], [#1975],
  [#1976], [#2026], [#2158], [#2181], [#2193], [#2194], [#2297], [#2307],
  [#2308], [#2320], [#2322], [#2336], [#2344], [#2357], [#2369], [#2443],
  [#2448], [#2464]) ([**@burgholzer**], [**@denialhaag**], [**@DRovara**],
  [**@li-mingbao**], [**@MatthiasReumann**], [**@simon1hofmann**])

- ✨ Canonicalize quantum gates, modifiers, and static qubits while preserving
  phase, wire correspondence, and side effects. Bound angle arithmetic and
  reduce repeated traversal and validation work. ([#1330], [#1426], [#1436],
  [#1464], [#1475], [#1550], [#1554], [#1567], [#1569], [#1603], [#1751],
  [#1762], [#1782], [#1807], [#1985], [#2041], [#2210], [#2281], [#2282],
  [#2290], [#2291], [#2293], [#2435], [#2477], [#2484], [#2485], [#2486],
  [#2492], [#2502], [#2505], [#2516], [#2524]) ([**@burgholzer**],
  [**@denialhaag**], [**@DRovara**], [**@Ectras**], [**@J4MMlE**],
  [**@simon1hofmann**], [**@taminob**])

#### Compilation for devices

- ✨ Compile for immutable device targets through C++, Python, and `mqt-cc`.
  Match ordered operation availability, native gates, and payload capabilities;
  legalize supported control flow; and reuse compiled payloads for explicit
  device submission. ([#1687], [#1993], [#1999], [#2049], [#2162], [#2211],
  [#2215], [#2218], [#2219], [#2285], [#2323], [#2495], [#2497], [#2506],
  [#2510]) ([**@burgholzer**], [**@denialhaag**], [**@MatthiasReumann**],
  [**@simon1hofmann**])

- ✨ Place and route QCO programs across sparse and directional device
  topologies, preserving classical feed-forward and quantum wire mappings
  through branches, loops, and switches. ([#1537], [#1547], [#1581], [#1583],
  [#1588], [#1600], [#1664], [#1709], [#1716], [#1748], [#1805], [#1870],
  [#1904], [#1911], [#1951], [#1956], [#1997], [#2004], [#2007], [#2016],
  [#2060], [#2119], [#2179], [#2184], [#2185], [#2205], [#2240], [#2301],
  [#2316], [#2351], [#2436], [#2489]) ([**@burgholzer**], [**@denialhaag**],
  [**@MatthiasReumann**], [**@rturrado**], [**@simon1hofmann**])

- ✨ Evaluate multiple initial layouts, including identity and greedy
  candidates, with CPU-based default trial counts. Reuse routing search storage
  and avoid repeated program-graph and liveness analysis. ([#1568], [#1574],
  [#1930], [#2180], [#2488], [#2499], [#2500], [#2517], [#2535])
  ([**@burgholzer**], [**@MatthiasReumann**], [**@simon1hofmann**])

#### Optimization and synthesis

- ✨ Optimize single-qubit runs with Hadamard lifting, quaternion-based rotation
  merging, Euler synthesis, and fusion of constant or parameterized unitaries.
  ([#1407], [#1605], [#1672], [#1674], [#2002], [#2038], [#2228], [#2478])
  ([**@burgholzer**], [**@denialhaag**], [**@J4MMlE**], [**@lirem101**],
  [**@MatthiasReumann**], [**@simon1hofmann**], [**@taminob**])

- ✨ Decompose multi-controlled X, Z, phase, Pauli rotations, and SWAP
  operations. Fuse two-qubit unitaries and synthesize target-native entanglers,
  including RXX, RYY, RZX, RZZ, iSWAP, ECR, and optimal square-root iSWAP
  circuits. ([#1774], [#1802], [#1803], [#1809], [#1810], [#1814], [#1832],
  [#1850], [#1865], [#1961], [#1996], [#1998], [#2001], [#2444], [#2467],
  [#2468], [#2478], [#2507], [#2531]) ([**@burgholzer**], [**@denialhaag**],
  [**@simon1hofmann**])

- ✨ Normalize global phases and expand multi-operation quantum modifiers while
  preserving full-unitary semantics. ([#1986], [#1995], [#2006], [#2015],
  [#2189]) ([**@burgholzer**], [**@denialhaag**], [**@simon1hofmann**])

- ✨ Add measurement lifting, classical-control replacement, explicit dead-gate
  elimination, quantum-loop unrolling, qubit reuse, and Pauli twirling.
  ([#1705], [#1718], [#1755], [#1756], [#1923], [#1924], [#2039], [#2118],
  [#2216], [#2224]) ([**@burgholzer**], [**@denialhaag**], [**@DRovara**],
  [**@MatthiasReumann**], [**@simon1hofmann**])

#### Program import and exchange

- ✨ Import OpenQASM 2 and 3 into QC and emit OpenQASM 3 with reusable gates,
  structured control flow, fixed-width angles, affine qubit indices, and
  dynamically bounded loops. Diagnose unsupported inputs and bound frontend and
  export resource use. ([#1780], [#1910], [#1987], [#1994], [#2003], [#2050],
  [#2169], [#2203], [#2304], [#2338], [#2456], [#2465], [#2482], [#2483],
  [#2515]) ([**@burgholzer**], [**@denialhaag**], [**@J4MMlE**],
  [**@simon1hofmann**])

- ✨ Import and export Qiskit circuits, reusable custom gates, captured
  classical expressions, and structured control flow. Preserve measurements,
  wide register comparisons, and target-aware gate definitions. ([#2031],
  [#2133], [#2140], [#2175], [#2176], [#2223], [#2342], [#2348], [#2398],
  [#2439], [#2452], [#2461], [#2508]) ([**@burgholzer**], [**@denialhaag**],
  [**@MatthiasReumann**], [**@simon1hofmann**])

- ✨ Preserve symbolic Qiskit parameters and parameter-vector provenance through
  supported compiler conversions. ([#2150], [#2178]) ([**@burgholzer**],
  [**@simon1hofmann**])

- ✨ Exchange jeff programs as bytes or files, preserving supported gates,
  phase, scalar control-flow state, arrays, and reusable functions. Use native
  integer arithmetic and report recoverable deserialization failures. ([#1479],
  [#1548], [#1565], [#1637], [#1676], [#1706], [#1776], [#1836], [#1934],
  [#1939], [#2000], [#2018], [#2105], [#2212], [#2339], [#2451], [#2457],
  [#2525]) ([**@burgholzer**], [**@denialhaag**], [**@simon1hofmann**])

- ✨ Generate QIR 2.1 Base and Adaptive profiles as LLVM text or bitcode. Derive
  capability and resource metadata, lower reusable functions and classical
  computation, preserve output order, and reject unsupported Base control flow
  during conversion. ([#1446], [#1513], [#1521], [#1548], [#1567], [#1569],
  [#1570], [#1572], [#1580], [#1620], [#1624], [#1626], [#1648], [#1710],
  [#1751], [#1787], [#1815], [#1823], [#1933], [#1978], [#1979], [#2026],
  [#2030], [#2066], [#2217], [#2294], [#2302], [#2340], [#2446], [#2447],
  [#2449], [#2463], [#2526]) ([**@burgholzer**], [**@denialhaag**],
  [**@li-mingbao**], [**@MatthiasReumann**], [**@simon1hofmann**])

#### Decision diagrams and execution

- ✨ Construct functionality, simulate, and sample QCO programs through C++ and
  Python, with dense-array helpers for supported compiler inputs. Support
  classical arithmetic, structured control flow, dynamic quantum data, and
  statically sized entry-block registers for unitary construction. ([#1915],
  [#1973], [#2077], [#2078], [#2079], [#2334], [#2455], [#2474], [#2518],
  [#2526]) ([**@burgholzer**], [**@denialhaag**], [**@simon1hofmann**])

- ✨ Return ordered DDSIM QIR shots and matching histograms, including
  variable-length recorded outputs. ([#2368]) ([**@burgholzer**])

- ✨ Extract statevectors from eligible Adaptive QIR with classical control
  flow, dynamic allocations, and direct helpers. Retain uncollapsed states after
  eligible OpenQASM and QIR terminal sampling, with lazy dense and sparse result
  queries. ([#2491], [#2494], [#2512]) ([**@burgholzer**])

- ✨ Capture framed, typed QIR output records through DDSIM with `custom2=True`
  and result `CUSTOM1`, alongside ordinary shots and counts. ([#2526])
  ([**@burgholzer**], [**@simon1hofmann**])

#### Structured benchmarks

- ✨ Add typed quantum benchmarks with versioned instance specifications,
  analytic references, deterministic manifests, and C++, Python, and CLI
  interfaces. Families cover BV, GHZ, Grover, QFT, QPE, multiplexers,
  teleportation, QFT adders, modular multiplication, and repeat-until-success
  programs. ([#2135], [#2299], [#2315], [#2324], [#2337], [#2380], [#2402],
  [#2404], [#2409], [#2410], [#2493]) ([**@burgholzer**], [**@denialhaag**])

#### Documentation and development

- 📝 Connect compilation, execution, device access, and program exchange in the
  user guide. Add six executable compiler tutorials and checked Python/C++
  examples with downloadable notebooks. ([#1555], [#1635], [#1773], [#1899],
  [#1959], [#2058], [#2165], [#2462], [#2503], [#2509], [#2526])
  ([**@burgholzer**], [**@denialhaag**], [**@MatthiasReumann**],
  [**@simon1hofmann**], [**@ystade**])

- 📝 Consolidate development policy and agent guidance, including compiler
  contracts, terminology, validation, and reproducible benchmarks. ([#1905],
  [#1907], [#1908], [#1909], [#1960], [#2072], [#2120], [#2128], [#2256],
  [#2272], [#2354], [#2490], [#2496], [#2498], [#2501], [#2523], [#2526])
  ([**@burgholzer**], [**@denialhaag**], [**@simon1hofmann**])

- 🐳 Add a dev container for local development. ([#1786]) ([**@denialhaag**])

### Changed

#### Builds and supported configurations

- 🔧 Build the LLVM/MLIR 23.1.1 compiler infrastructure and DDSIM device by
  default. Support LLVM builds without exceptions or RTTI, and use
  `BUILD_MQT_CORE_MLIR=OFF` for DD/QDMI builds that omit the compiler and DDSIM.
  ([#1356], [#1549], [#1953], [#2125], [#2127], [#2284], [#2298], [#2538])
  ([**@burgholzer**], [**@denialhaag**], [**@simon1hofmann**])

- 💥 Require CMake 3.28 or newer for source builds and embedded projects, with
  native dependency exclusions and system include handling. ([#2421])
  ([**@burgholzer**])

- ⚡ Reduce build, documentation, and test-discovery overhead. Share Ninja
  presets and generate C++ lint prerequisites without a full build while
  honoring disabled interprocedural optimization. ([#1944], [#1954], [#1988],
  [#2047], [#2075], [#2083], [#2426], [#2459], [#2470]) ([**@burgholzer**],
  [**@denialhaag**])

- 📦 Use `vcs-versioning` and standard dynamic metadata for SCM-derived Python
  package versions, with lower bounds for build dependencies. ([#1544], [#2065],
  [#2145], [#2163]) ([**@burgholzer**], [**@denialhaag**])

- ⬆️ Update clang-tidy to version 23 and adapt the C++ sources to its
  diagnostics. Format TableGen files and align LLVM include and namespace
  conventions. ([#1573], [#1673], [#1675], [#1765], [#2028], [#2328])
  ([**@burgholzer**], [**@denialhaag**], [**@simon1hofmann**])

#### Runtime and client behavior

- 💥 Align QIR execution with QIR 2.1 runtime and QIS signatures, isolated
  per-job state, deterministic seeded sampling, and checked state extraction.
  Optimize eligible terminal sampling and output preparation; verify Base output
  records against QIR-Runner. ([#2034], [#2035], [#2036], [#2044], [#2466],
  [#2513]) ([**@burgholzer**])

- ⚡ Reduce QDMI discovery, result-decoding, and Slurm overhead. Release the
  Python GIL during native QDMI calls and avoid repeated capability and result
  queries. ([#2440], [#2460], [#2472], [#2475], [#2481], [#2511])
  ([**@burgholzer**])

- ⚡ Reduce DD cache clearing, element lookup, export, and allocation overhead,
  and avoid repeated QC/QCO conversion work. ([#2441], [#2453], [#2473],
  [#2474], [#2479]) ([**@burgholzer**])

### Fixed

#### Decision diagrams

- 🐛 Correct DD cache invalidation after garbage collection, compressed-matrix
  entries, partial traces, Kronecker products, numeric-table reuse, and logical
  Python vector indexing. Reject malformed paths and ragged dense matrices.
  ([#2441], [#2453], [#2479]) ([**@burgholzer**])

- 🐛 Use deterministic, collision-free DOT node IDs, define signed
  complex-weight hashing, and preserve real-number collection flags during
  relinking. ([#2518]) ([**@burgholzer**])

#### Device access

- 🐛 Preserve QDMI provider lifetimes and target metadata; validate job
  parameters and decoded results; and propagate execution failures through SDK
  integrations. ([#2440], [#2454], [#2458], [#2511], [#2512])
  ([**@burgholzer**])

### Removed

- 💥 Remove `qc::QuantumComputation`, `MQT::CoreIR`, `MQT::CoreQASM`, classic
  Python circuit APIs, and circuit-taking DD helpers. Use compiler-backed QC/QCO
  APIs or remain on the v3 release series. ([#2054], [#2288])
  ([**@burgholzer**], [**@simon1hofmann**])

- 💥 Remove the standalone QIR runner and make the QIR runtime and JIT internal
  DDSIM implementation details. Execute QIR through QDMI. ([#2246])
  ([**@burgholzer**], [**@denialhaag**])

## [3.10.0] - 2026-09-05

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#3100)._

### Added

- ✨ Expose ordered shots from DDSIM QDMI OpenQASM jobs, with matching
  histograms ([#2368]) ([**@burgholzer**])

### Changed

- ⚡ Run PennyLane QDMI jobs concurrently and release the GIL during waits and
  result retrieval ([#2349]) ([**@burgholzer**])
- 💥 Raise the minimum Qiskit version from 1.1.0 to 2.1.0 ([#2358])
  ([**@burgholzer**])
- 💥 Replace the QDMI-specific primitives with native Qiskit primitives and
  typed backend factories. Sampler and `memory=True` require genuine QDMI
  `SHOTS` ([#2358]) ([**@burgholzer**])
- ⬆️ Update `nanobind` to version 3.0.1 ([#2209], [#2283]) ([**@denialhaag**],
  [**@burgholzer**])
- 💥 Move circuit IR OpenQASM serialization from operation subclasses to
  `qasm3::Serializer` in `qasm3/Serializer.hpp` ([#2249]) ([**@simon1hofmann**])
- 💥 Drop support for x86 macOS and stop publishing the respective wheels
  ([#2259]) ([**@denialhaag**])
- ⬆️ Raise the macOS deployment target to 13.3 to enable `std::format` in libc++
  ([#2259]) ([**@denialhaag**])
- 💥 Require Python 3.11 or newer ([#2209]) ([**@denialhaag**],
  [**@burgholzer**])
- 📦 Publish one split-mode `cp311-abi3` wheel for GIL-enabled CPython 3.11 and
  newer ([#2209]) ([**@denialhaag**], [**@burgholzer**])
- 📦 Publish one `cp315-abi3t` wheel for free-threaded CPython 3.15 and newer
  ([#2209]) ([**@denialhaag**], [**@burgholzer**])
- ⚡ Remove an extra dense copy from `VectorDD.get_vector` ([#2209])
  ([**@burgholzer**])
- 🐛 Protect process-wide DD, IR, and QDMI state for free-threaded Python
  ([#2209]) ([**@burgholzer**])
- 💥 Prune dead and misleading CoreIR APIs, including renaming the non-garbage
  logical output count to `getNoutputQubits()` and `num_output_qubits` ([#2112])
  ([**@simon1hofmann**])

### Removed

- 💥 Remove test-only DD state generators, recursive functionality construction,
  and DD-specific named-gate helpers ([#2257], [#2335]) ([**@simon1hofmann**])
- 💥 Remove the `spdlog` dependency from source builds, installed CMake
  packages, and Python wheels. QDMI diagnostics continue to be written to
  standard error ([#2270]) ([**@denialhaag**])
- 💥 Remove `CircuitOptimizer`. Move circuit flattening and final-measurement
  removal to `QuantumComputation`, equivalence-checking transformations to
  [MQT QCEC], and mapping transformations to [MQT QMAP]. Move single-qubit gate
  fusion to both downstream packages. Remove the public circuit dependency graph
  and transformations without production consumers ([#2262])
  ([**@simon1hofmann**])
- 💥 Remove `MQT::CoreAlgorithms`, its fixed-circuit factories, and the legacy
  DD package evaluation. MQT Core provides no direct replacement ([#2214])
  ([**@burgholzer**])
- 💥 Remove the unused decision-diagram approximation algorithm, including the
  `dd/Approximation.hpp` header, `dd::ApproximationMetadata`, and
  `dd::approximate`. No replacement is provided ([#2154]) ([**@burgholzer**])
- 💥 Remove `nlohmann_json` from the public package contract. MQT Core no longer
  installs or exports the library, no installed header exposes a `nlohmann`
  type, and the decision-diagram statistics report through strings and streams
  ([#2138]) ([**@denialhaag**])
- 💥 Remove the neutral-atom stack, which moves to [MQT QMAP]. This drops the
  neutral-atom computation model, the neutral-atom FoMaC device session, the
  neutral-atom QDMI device and its configuration, the `mqt.core.na` Python
  module, `AodOperation`, and the `Move`, `Bridge`, `AodActivate`,
  `AodDeactivate`, and `AodMove` operation kinds ([#2137]) ([**@denialhaag**])
- 💥 Remove the random-number generator, seed, and `getGenerator()` method from
  `QuantumComputation`; randomized algorithms now own generators initialized
  from their seed arguments ([#2111]) ([**@simon1hofmann**])
- 💥 Remove the FoMaC compatibility name from the C++ and Python QDMI APIs. Use
  the `qdmi` C++ namespace, headers, library, and CMake target; the
  `mqt.core.qdmi` Python module; and module-level functions in
  `mqt.core.qdmi.driver` ([#2115]) ([**@burgholzer**])
- 💥 Remove the ZX-calculus library, including the `mqt-core-zx` target,
  `MQT::CoreZX` alias, `zx` headers and namespace, and its Boost.Multiprecision
  and GMP build support. Equivalence-checking users should use [MQT QCEC]; its
  ZX implementation is internal and does not provide a replacement public API
  ([#2082]) ([**@burgholzer**])
- 🔥 Remove density matrix support from the DD package ([#1466])
  ([**@burgholzer**])
- 🔥 Remove `datastructures` (`ds`) (sub)library ([#1458])
  ([**@burgholzer**])

### Fixed

- 🐛 Initialize Qiskit classical bits before OpenQASM 3 serialization so
  partially measured circuits preserve their zero values ([#2399])
  ([**@burgholzer**])
- 🐛 Handle empty DDSIM results and NUL-terminated QDMI result buffers ([#2288])
  ([**@simon1hofmann**])
- 🐛 Validate output permutations before I/O mapping initialization ([#2278])
  ([**@denialhaag**])

## [3.9.2] - 2026-08-26

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#392)._

### Added

- ✨ Allow C++ and Python QDMI job submissions to omit the shot count, leaving
  repetition semantics to the program and device ([#2258]) ([**@burgholzer**])

## [3.9.1] - 2026-08-25

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#391)._

### Added

- 🚸 Let PennyLane QDMI devices reuse an already-open session, including a
  device selected from a Slurm license ([#2232]) ([**@burgholzer**])
- ✨ Let a package register a program serializer for a program format through
  the `mqt.core.qiskit.program_serializers` entry point group ([#2114])
  ([**@marcelwa**], [**@burgholzer**])
- ✨ Add `mqt.core.qdmi.is_binary_program_format`, which states whether a
  program format requires exact-byte submission ([#2114]) ([**@marcelwa**],
  [**@burgholzer**])

### Removed

- 💥 Remove the IQM JSON converter `qiskit_to_iqm_json` and the `MoveGate` from
  the Qiskit plugin, which [QDMI-on-IQM] now owns ([#2114]) ([**@marcelwa**],
  [**@burgholzer**])

## [3.9.0] - 2026-08-19

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#390)._

### Added

- ✨ Add PennyLane support for gate-based QDMI devices ([#2005], [#2147])
  ([**@burgholzer**], [**@marcelwa**])
- ✨ Add `Device::submitCalibrationJob` and
  `mqt.core.qdmi.Device.submit_calibration_job` for triggering a calibration run
  ([#2148]) ([**@marcelwa**], [**@burgholzer**])
- ✨ Add SpecAudits, a method and probe script for auditing tests that pin
  behavior the project never specified ([#2124]) ([**@marcelwa**])
- 🚸 Add typed stable-ID construction for Qiskit backends, lazy provider
  discovery, and sampler and estimator factories with explicit shot and
  precision defaults ([#2084]) ([**@burgholzer**])
- 🧪 Test static Slurm license admission and QDMI execution with DDSIM and the
  superconducting device, and document the cluster setup ([#2043])
  ([**@burgholzer**])
- ✨ Add C++ FoMaC and Python QDMI adapters that open the device named by one
  local Slurm license environment value ([#2025]) ([**@burgholzer**])
- ✨ Add generic C++ FoMaC and Python QDMI support for custom device properties
  that contain operation handles ([#2042]) ([**@burgholzer**])
- 📝 Generate `llms.txt` documentation indexes with Sphinx-LLM ([#1989],
  [#2046]) ([**@denialhaag**], [**@burgholzer**])
- ✨ Support retrieving existing jobs by ID through the QDMI client API, C++
  FoMaC API, and Python QDMI API, and expose optional device queue length and
  job queue position ([#2008], [#2010]) ([**@burgholzer**])
- 🐍 Build CPython 3.15 wheels. Their post-build tests remain disabled until
  test dependency wheels are available ([#2011]) ([**@denialhaag**])
- ✨ Bundle reusable IQM Garnet and Emerald superconducting device models with
  stable QDMI registry IDs ([#1992]) ([**@burgholzer**])
- ✨ Expose compressed vector and matrix DD serialization through bytes-based
  Python APIs ([#1983]) ([**@burgholzer**])
- ✨ Make the neutral-atom and superconducting QDMI devices runtime configurable
  with session-owned topology, operations, and calibration data ([#1974],
  [#1980]) ([**@burgholzer**])
- ✨ Expose registered QDMI device IDs without loading device libraries
  ([#1972]) ([**@burgholzer**])
- ✨ Add typed runtime configuration transport and relocatable assets for QDMI
  device descriptions ([#1967]) ([**@burgholzer**])

### Changed

- ⬆️ Update QDMI to version 1.3.3 ([#2168]) ([**@denialhaag**])
- ⬆️ Update `nanobind` to version 2.15.0 ([#2141]) ([**@denialhaag**])
- 💥 Replace the MQT-specific QDMI primitive `options` mappings with explicit
  shot and precision defaults ([#2084]) ([**@burgholzer**])
- ♻️ Simplify Python optional-dependency checks while preserving the Qiskit and
  PennyLane availability flags ([#2108]) ([**@simon1hofmann**])
- 💥 Remove the unused `pybind11` CMake helper and rename
  `add_mqt_python_binding_nanobind` to `add_mqt_python_binding` ([#2106])
  ([**@denialhaag**])
- 💥 Move Python QDMI entities and the neutral-atom specialization to QDMI
  namespaces, expose device registration and opening through
  `mqt.core.qdmi.driver`, retain v3 FoMaC compatibility aliases, and let the
  Qiskit adapter open stable device IDs directly ([#2074]) ([**@burgholzer**])
- 🚀 Reduce ZX diagram growth for multi-controlled X gates with an exact
  ancilla-free quadratic decomposition ([#1984]) ([**@burgholzer**])

### Fixed

- 🐛 Distinguish scalar OpenQASM qubits from one-element qubit registers and
  reject indexing scalar qubits ([#2157]) ([**@DRovara**], [**@burgholzer**])
- 🐛 Preserve the original OpenQASM type error when an assignment's right-hand
  expression cannot be typed ([#2156]) ([**@DRovara**], [**@burgholzer**])

### Removed

- 💥 Remove batch job submission from the QDMI client. `Device::submitJob` now
  states that MQT Core does not support batch jobs ([#2148]) ([**@marcelwa**],
  [**@burgholzer**])
- 💥 Remove QDMI device configuration through `[tool.qdmi]` in `pyproject.toml`
  and the vendored toml++ header ([#2116]) ([**@denialhaag**])

## [3.8.0] - 2026-07-30

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#380)._

### Added

- ✨ Add binary-safe QDMI program submission and retrieval to FoMaC, including
  explicit text and exact-byte APIs and all standard QDMI program formats
  ([#1957]) ([**@burgholzer**])
- ✨ Add versioned, relocatable configuration and stable-ID registration for
  QDMI device libraries, including disabled-ID reservations, fresh device
  sessions, idempotent registration, and external-device target metadata
  ([#1912]) ([**@burgholzer**])
- ✨ Add native relative-phase CCX (`rccx`) support across the IR, DD package,
  ZX diagrams, OpenQASM import/export, and Python/Qiskit bindings ([#1886],
  [#1950]) ([**@simon1hofmann**])
- ✨ Add support for QDMI child devices to the driver and FoMaC libraries
  ([#1897], [#1952]) ([**@burgholzer**])
- ✨ Add typed custom property and result queries to the C++ and Python FoMaC
  libraries ([#1895]) ([**@burgholzer**])
- ✨ Add support for custom job parameters to C++ and Python FoMaC library
  ([#1887]) ([**@flowerthrower**], [**@burgholzer**])
- ✨ Add labeled and ordered output schemas to the QIR runtime ([#1877])
  ([**@rturrado**])
- ✨ Add boolean, integer, floating-point, tuple, and array record output
  functions to the QIR runtime ([#1799]) ([**@rturrado**])
- ✨ Add the reusable in-process `MQT::CoreQIRJIT` library and QIR program
  format support to the DDSIM QDMI device ([#1766]) ([**@rturrado**])

### Changed

- ⬆️ Raise the minimum supported QDMI version to 1.3.2 ([#1897])
  ([**@burgholzer**])

### Removed

- 🔥 Replace the unstable C++ `Driver::addDynamicDeviceLibrary` and Python
  `add_dynamic_device_library` APIs with definition registration and stable-ID
  opening ([#1912]) ([**@burgholzer**])

### Fixed

- 🐛 Allow MQT Core to be embedded as a CMake subproject without target
  collisions and make its bundled QDMI devices individually configurable
  ([#1965]) ([**@burgholzer**])
- 🐛 Fix QIR function names for adjoint gates ([#1830]) ([**@denialhaag**])

## [3.7.0] - 2026-07-09

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#370)._

### Added

- ✨ Add support for IQM's `move` gate in the QDMI Qiskit backend converter
  ([#1844], [#1848]) ([**@burgholzer**], [**@marcelwa**])
- 🚸 Add `const` version of the `CompoundOperation`'s `getOps()` function
  ([#1826]) ([**@ystade**])
- 🚸 Add [CMake presets] to provide a standardized and reproducible way to
  configure builds ([#1660]) ([**@denialhaag**])

### Changed

- ⬆️ Update QDMI to version 1.3.2 ([#1873]) ([**@denialhaag**])
- ♻️ Improve implementation and usability of FoMaC classes ([#1849])
  ([**@MatthiasReumann**])
- ⬆️ Update `nanobind` to version 2.13.0 ([#1817])
- ⬆️ Update [munich-quantum-toolkit/workflows] to `v2.0.1` ([#1660], [#1737])
  ([**@denialhaag**])

### Removed

- 📝 Remove support for generating LaTeX documentation ([#1828])
  ([**@denialhaag**])

### Fixed

- 🐛 Fix invalid `prop_type` for `QDMI_DEVICE_PROPERTY_COUPLINGMAP` in QDMI SC
  Device ([#1842]) ([**@MatthiasReumann**])

## [3.6.1] - 2026-05-20

### Changed

- 🚸 Improve native gate support for the Qiskit-to-OpenQASM3 conversion in the
  QDMI-Qiskit interface ([#1719]) ([**@burgholzer**])

### Fixed

- 🏁 Fix dynamic loading of QDMI device DLLs on Windows when an absolute path is
  provided ([#1720]) ([**@burgholzer**])

## [3.6.0] - 2026-05-13

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#360)._

### Added

- 🚸 Add a measurement instruction to the default SC QDMI device ([#1694])
  ([**@burgholzer**])
- ✨ Add support for multi-controlled gates to the QDMI Qiskit backend converter
  ([#1694]) ([**@burgholzer**])

### Changed

- ♻️ Build all built-in QDMI devices as shared libraries ([#1694])
  ([**@burgholzer**])
- ⬆️ Update minimum supported Qiskit version to 1.1.0 ([#1694])
  ([**@burgholzer**])

### Fixed

- 🐛 Fix missing `nlohmann_json.natvis` in Windows component-based CMake
  installs ([#1702]) ([**@burgholzer**])
- 🐛 Fix segfault in DD `sample` method when idle classical bits are present
  ([#1694]) ([**@burgholzer**])

### Removed

- 🔥 Remove shared library wrappers for QDMI devices ([#1694])
  ([**@burgholzer**])

## [3.5.1] - 2026-04-23

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#351)._

### Fixed

- 🐛 Fix malformed include directories in exported `nlohmann_json` CMake targets
  for component-based installs ([#1662]) ([**@burgholzer**])

## [3.5.0] - 2026-04-21

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#350)._

### Added

- ✨ Add support for multi-controlled gates to ZX package ([#1380])
  ([**@keefehuang**], [**@denialhaag**])
- ✨ Add Sampler and Estimator primitives to the QDMI-Qiskit interface ([#1507])
  ([**@marcelwa**])

### Changed

- ⬆️ Update `nanobind` to version 2.12.0 ([#1528])
- ⬆️ Update QDMI to version 1.3.0 ([#1652]) ([**@burgholzer**])
- 📦 Switch to component-based installation for the MQT Core Python package
  ([#1596]) ([**@burgholzer**])
- ⬆️ Update QDMI to latest version from stable `v1.2.x` branch ([#1593])
  ([**@burgholzer**])
- ⬆️ Update `clang-tidy` to version 22 ([#1564]) ([**@denialhaag**],
  [**@burgholzer**])
- 👷 Build on `macos-26`/`macos-26-intel` by default and
  `macos-15`/`macos-15-intel` for extensive tests ([#1571]) ([**@denialhaag**])

## [3.4.1] - 2026-02-01

### Changed

- ⬆️ Update `nanobind` to version 2.11.0 ([#1481]) ([**@denialhaag**])
- ⬆️ Update Boost to version 1.89.0 ([#1453]) ([**@burgholzer**])
- ⬆️ Update QDMI to latest version from stable `v1.2.x` branch ([#1453])
  ([**@burgholzer**])
- ⬆️ Update `spdlog` to version 1.17.0 ([#1453]) ([**@burgholzer**])
- ♻️ Use `llc` instead of random `clang` for compiling QIR test circuits to
  improve robustness and handle opaque pointers correctly across LLVM versions
  ([#1447]) ([**@burgholzer**])
- ♻️ Extract singleton pattern into reusable template base class for QDMI
  devices and driver ([#1444]) ([**@ystade**], [**@burgholzer**])
- 🚚 Reorganize QDMI code structure by moving devices into dedicated
  subdirectories and separating driver and common utilities ([#1444])
  ([**@ystade**])

### Removed

- 🔥 No longer actively type check Python code with `mypy` and solely rely on
  `ty` ([#1437]) ([**@burgholzer**])

## [3.4.0] - 2026-01-08

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#340)._

### Added

- ✨ Return device handle from `add_dynamic_device_library` for direct backend
  creation ([#1381]) ([**@marcelwa**])
- ✨ Add IQM JSON support for job submission in Qiskit-QDMI Backend ([#1375],
  [#1382]) ([**@marcelwa**], [**@burgholzer**])
- ✨ Add authentication support for QDMI sessions with token, username/password,
  auth file, auth URL, and project ID parameters ([#1355]) ([**@marcelwa**])
- ✨ Add a new QDMI device that represents a superconducting architecture
  featuring a coupling map ([#1328]) ([**@ystade**])
- ✨ Add bi-directional iterator that traverses the def-use chain of a qubit
  value ([#1310]) ([**@MatthiasReumann**])
- ✨ Add `OptionalDependencyTester` to lazily handle optional Python
  dependencies like Qiskit ([#1243]) ([**@marcelwa**], [**@burgholzer**])
- ✨ Expose the QDMI job interface through FoMaC ([#1243]) ([**@marcelwa**],
  [**@burgholzer**])
- ✨ Add Qiskit backend wrapper with job submission support for QDMI devices
  through a provider interface ([#1243], [#1385]) ([**@marcelwa**],
  [**@burgholzer**])
- ✨ Support `QDMI_DEVICE_PROPERTY_SUPPORTEDPROGRAMFORMATS` in the NA QDMI
  Device and the DDSIM QDMI Device ([#1243]) ([**@marcelwa**],
  [**@burgholzer**])
- ✨ Support `QDMI_DEVICE_JOB_PROPERTY_PROGRAM` in the NA QDMI Device ([#1243])
  ([**@marcelwa**], [**@burgholzer**])

### Changed

- 📦🏁 Build Windows x86 wheels on `windows-2025` runner for newer compiler
  ([#1415]) ([**@burgholzer**])
- 👷 Build on `macos-15`/`windows-2025` by default and `macos-14`/`windows-2022`
  for extensive tests ([#1414]) ([**@burgholzer**])
- 📦🍎 Build macOS arm64 wheels on macos-15 runner for newer compiler ([#1413])
  ([**@burgholzer**])
- ⚡ Improve uv build caching by removing unconditional `reinstall-package` and
  configuring dedicated `cache-keys` ([#1412]) ([**@burgholzer**])
- 👨‍💻📦 Build `spdlog` and QDMI generators as shared libraries in Python package
  builds ([#1411], [#1403]) ([**@burgholzer**])
- ♻️🏁 Remove Windows-specific restrictions for dynamic QDMI device library
  handling ([#1406]) ([**@burgholzer**])
- ♻️ Migrate Python bindings from `pybind11` to `nanobind` ([#1383])
  ([**@denialhaag**], [**@burgholzer**])
- 📦️ Provide Stable ABI wheels for Python 3.12+ ([#1383]) ([**@burgholzer**],
  [**@denialhaag**])
- 🚚 Create dedicated `mqt.core.na` submodule to closely follow the structure of
  other submodules ([#1383]) ([**@burgholzer**])
- ✨ Add common definitions and utilities for QDMI ([#1355]) ([**@burgholzer**])
- 🚚 Move `NA` QDMI device in its right place next to other QDMI devices
  ([#1355]) ([**@burgholzer**])
- ♻️ Allow repeated loading of QDMI device library with potentially different
  session configurations ([#1355]) ([**@burgholzer**])
- ♻️ Enable thread-safe reference counting for QDMI devices singletons ([#1355])
  ([**@burgholzer**])
- ♻️ Refactor `FoMaC` singleton to instantiable `Session` class with
  configurable authentication parameters ([#1355]) ([**@marcelwa**])
- 👷 Stop testing on `ubuntu-22.04` and `ubuntu-22.04-arm` runners ([#1359])
  ([**@denialhaag**], [**@burgholzer**])
- 👷 Stop testing with `clang-19` and start testing with `clang-21` ([#1359])
  ([**@denialhaag**], [**@burgholzer**])
- 👷 Fix macOS tests with Homebrew Clang via new
  [munich-quantum-toolkit/workflows] version ([#1359]) ([**@denialhaag**],
  [**@burgholzer**])
- 👷 Re-enable macOS tests with GCC by disabling module scanning ([#1359])
  ([**@denialhaag**], [**@burgholzer**])
- ♻️ Group circuit operations into scheduling units for MLIR routing ([#1301])
  ([**@MatthiasReumann**])
- 👷 Use `munich-quantum-software/setup-mlir` to set up MLIR ([#1294])
  ([**@denialhaag**])
- ♻️ Preserve tuple structure and improve site type clarity of the MQT NA
  Default QDMI Device ([#1299]) ([**@marcelwa**])
- ♻️ Move DD package evaluation module to standalone script ([#1327])
  ([**@burgholzer**])
- ⬆️ Bump QDMI version to 1.2.0 ([#1243]) ([**@marcelwa**], [**@burgholzer**])

### Fixed

- 🔧 Install all available QDMI device targets in Python package builds
  ([#1403]) ([**@burgholzer**])
- 🐛 Fix operation validation in Qiskit backend to handle device-specific gate
  naming conventions ([#1384]) ([**@marcelwa**])
- 🐛 Fix conditional branch handling when importing MLIR from
  `QuantumComputation` ([#1378]) ([**@lirem101**])
- 🐛 Fix custom QDMI property and parameter handling in SC and NA devices
  ([#1355]) ([**@burgholzer**])
- 🚨 Fix argument naming of `QuantumComputation` and `CompoundOperation` dunder
  methods for properly implementing the `MutableSequence` protocol ([#1338])
  ([**@burgholzer**])
- 🐛 Fix memory management in dynamic QDMI device by making it explicit
  ([#1336]) ([**@ystade**])

### Removed

- 🔥 Remove wheel builds for Python 3.13t ([#1371]) ([**@burgholzer**])
- 🔥 Remove the `evaluation` extra from the MQT Core Python package ([#1327])
  ([**@burgholzer**])
- 🔥 Remove the `mqt-core-dd-compare` entry point from the MQT Core Python
  package ([#1327]) ([**@burgholzer**])

## [3.3.3] - 2025-11-10

### Added

- ✨ Add support for bridge gates for the neutral atom hybrid mapper ([#1293])
  ([**@lsschmid**])

### Fixed

- 🐛 Revert change to `opTypeFromString()` signature made in [#1283] ([#1300])
  ([**@denialhaag**])

## [3.3.2] - 2025-11-04

### Added

- ✨ Add DD-based simulator QDMI device ([#1287]) ([**@burgholzer**])
- ✨ A `--reuse-qubits` pass implementing an advanced form of qubit reuse to
  reduce the qubit count of quantum circuits ([#1108]) ([**@DRovara**])
- ✨ A `--lift-measurements` pass that attempts to move measurements up as much
  as possible, used for instance to enable better qubit reuse ([#1108])
  ([**@DRovara**])
- ✨ Add native support for `R(theta, phi)` gate ([#1283]) ([**@burgholzer**])
- ✨ Add A\*-search-based routing algorithm to MLIR transpilation routines
  ([#1237], [#1271], [#1279]) ([**@MatthiasReumann**])

### Fixed

- 🐛 Fix edge-case in validation of `NAComputation` ([#1276]) ([**@ystade**])
- 🐛 Allow integer QASM version declarations ([#1269]) ([**@denialhaag**])

## [3.3.1] - 2025-10-14

### Fixed

- 🐛 Ensure `spdlog` dependency can be found from `mqt-core` install ([#1263])
  ([**@burgholzer**])

## [3.3.0] - 2025-10-13

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#330)._

### Added

- 👷 Enable testing on Python 3.14 ([#1246]) ([**@denialhaag**])
- ✨ Add dedicated `PlacementPass` to MLIR transpilation routines ([#1232])
  ([**@MatthiasReumann**])
- ✨ Add an NA-specific FoMaC implementation ([#1223], [#1236]) ([**@ystade**],
  [**@burgholzer**])
- ✨ Enable import of BarrierOp into MQTRef ([#1224]) ([**@denialhaag**])
- ✨ Add naive quantum program routing MLIR pass ([#1148])
  ([**@MatthiasReumann**])
- ✨ Add QIR runtime using DD-based simulation ([#1210]) ([**@ystade**],
  [**@burgholzer**])
- ✨ Add SWAP reconstruction patterns to the newly-named
  `SwapReconstructionAndElision` MLIR pass ([#1207]) ([**@taminob**],
  [**@burgholzer**])
- ✨ Add two-way conversions between MQTRef and QIR ([#1091])
  ([**@li-mingbao**])
- 🚸 Define custom assembly formats for MLIR operations ([#1209])
  ([**@denialhaag**])
- ✨ Add support for translating `IfElseOperation`s to the `MQTRef` MLIR dialect
  ([#1164]) ([**@denialhaag**], [**@burgholzer**])
- ✨ Add MQT's implementation of a generic FoMaC with Python bindings ([#1150],
  [#1186], [#1223]) ([**@ystade**])
- ✨ Add new MLIR pass `ElidePermutations` for SWAP gate elimination ([#1151])
  ([**@taminob**])
- ✨ Add new pattern to MLIR pass `GateElimination` for identity gate removal
  ([#1140]) ([**@taminob**])
- ✨ Add Clifford block collection pass to `CircuitOptimizer` module ([#885])
  ([**@jannikpflieger**], [**@burgholzer**])
- ✨ Add `isControlled()` method to the `UnitaryInterface` MLIR class ([#1157])
  ([**@taminob**], [**@burgholzer**])
- 📝 Integrate generated MLIR documentation ([#1147]) ([**@denialhaag**],
  [**@burgholzer**])
- ✨ Add `IfElseOperation` to C++ library and Python package to support Qiskit's
  `IfElseOp` ([#1117]) ([**@denialhaag**], [**@burgholzer**],
  [**@lavanya-m-k**])
- ✨ Add `allocQubit` and `deallocQubit` operations for dynamically working with
  single qubits to the MLIR dialects ([#1139]) ([**@DRovara**],
  [**@burgholzer**])
- ✨ Add `qubit` operation for static qubit addressing to the MLIR dialects
  ([#1098], [#1116]) ([**@MatthiasReumann**])
- ✨ Add MQT's implementation of a QDMI Driver ([#1010]) ([**@ystade**])
- ✨ Add MQT's implementation of a QDMI Device for neutral atom-based quantum
  computing ([#996], [#1010], [#1100]) ([**@ystade**], [**@burgholzer**])
- ✨ Add translation from `QuantumComputation` to the `MQTRef` MLIR dialect
  ([#1099]) ([**@denialhaag**], [**@burgholzer**])
- ✨ Add `reset` operations to the MLIR dialects ([#1106]) ([**@DRovara**])

### Changed

- ♻️ Replace custom `AllocOp`, `DeallocOp`, `ExtractOp`, and `InsertOp` with
  MLIR-native `memref` operations ([#1211]) ([**@denialhaag**])
- 🚚 Rename MLIR pass `ElidePermutations` to `SwapReconstructionAndElision`
  ([#1207]) ([**@taminob**])
- ⬆️ Require LLVM 21 for building the MLIR library ([#1180]) ([**@denialhaag**])
- ⬆️ Update to version 21 of `clang-tidy` ([#1180]) ([**@denialhaag**])
- 🚚 Rename MLIR pass `CancelConsecutiveInverses` to `GateElimination` ([#1140])
  ([**@taminob**])
- 🚚 Rename `xxminusyy` to `xx_minus_yy` and `xxplusyy` to `xx_plus_yy` in MLIR
  dialects ([#1071]) ([**@BertiFlorea**], [**@denialhaag**])
- 🚸 Add custom assembly format for operations in the MLIR dialects ([#1139])
  ([**@burgholzer**])
- 🚸 Enable `InferTypeOpInterface` in the MLIR dialects to reduce explicit type
  information ([#1139]) ([**@burgholzer**])
- 🚚 Rename `check-quantum-opt` test target to `mqt-core-mlir-lit-test`
  ([#1139]) ([**@burgholzer**])
- ♻️ Update the `measure` operations in the MLIR dialects to no longer support
  more than one qubit being measured at once ([#1106]) ([**@DRovara**])
- 🚚 Rename `XXminusYY` to `XXminusYYOp` and `XXplusYY` to `XXplusYYOp` in MLIR
  dialects ([#1099]) ([**@denialhaag**])
- 🚚 Rename `MQTDyn` MLIR dialect to `MQTRef` ([#1098]) ([**@MatthiasReumann**])

### Removed

- 🔥 Drop support for Python 3.9 ([#1181]) ([**@denialhaag**])
- 🔥 Remove `ClassicControlledOperation` from C++ library and Python package
  ([#1117]) ([**@denialhaag**])

### Fixed

- 🐛 Fix CMake installation to make `find_package(mqt-core CONFIG)` succeed
  ([#1247]) ([**@burgholzer**], [**@denialhaag**])
- 🏁 Fix stack overflows in OpenQASM layout parsing on Windows for large
  circuits ([#1235]) ([**@burgholzer**])
- ✨ Add missing `StandardOperation` conversions in MLIR roundtrip pass
  ([#1071]) ([**@BertiFlorea**], [**@denialhaag**])

## [3.2.1] - 2025-08-01

### Fixed

- 🐛 Fix usage of `std::accumulate` by changing accumulator parameter from
  reference to value ([#1089]) ([**@denialhaag**])
- 🐛 Fix erroneous `contains` check in DD package ([#1088]) ([**@denialhaag**])

## [3.2.0] - 2025-07-31

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#320)._

### Added

- 🐍 Start building CPython 3.14 wheels ([#1076]) ([**@denialhaag**])
- ✨ Add MQT-internal MLIR dialect conversions ([#1001]) ([**@li-mingbao**])

### Changed

- ✨ Expose enums to Python via `pybind11`'s new (`enum.Enum`-compatible)
  `py::native_enum` ([#1075]) ([**@denialhaag**])
- ⬆️ Require C++20 ([#897]) ([**@burgholzer**], [**@denialhaag**])

## [3.1.0] - 2025-07-11

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#310)._

### Added

- ✨ Add MLIR pass for merging rotation gates ([#1019]) ([**@denialhaag**])
- ✨ Add functions to generate random vector DDs ([#975])
  ([**@MatthiasReumann**])
- ✨ Add function to approximate decision diagrams ([#908])
  ([**@MatthiasReumann**])
- 📦 Add Windows ARM64 wheels ([#926]) ([**@burgholzer**])
- 📝 Add documentation page for MLIR ([#931]) ([**@ystade**])
- ✨ Initial implementation of the mqtdyn Dialect ([#900]) ([**@DRovara**],
  [**@ystade**])

### Fixed

- 🐛 Fix bug in MLIR roundtrip passes caused by accessing an invalidated
  iterator after erasure in a loop ([#932]) ([**@flowerthrower**])
- 🐛 Add missing support for `sxdg` gates in Qiskit circuit import ([#930])
  ([**@burgholzer**])
- 🐛 Fix bug related to initialization of operations with duplicate operands
  ([#964]) ([**@ystade**])
- 🐛 Open issue for Qiskit upstream test only when the test is actually failing
  not when it was cancelled ([#973]) ([**@ystade**])
- 🐛 Fix parsing of `GPhase` in the `MQTOpt` MLIR dialect ([#1042])
  ([**@ystade**], [**@DRovara**])

### Changed

- ⬆️ Bump shared library ABI version from `3.0` to `3.1` ([#1047])
  ([**@denialhaag**])
- ♻️ Switch from reference counting to mark-and-sweep garbage collection in
  decision diagram package ([#1020]) ([**@MatthiasReumann**], [**@burgholzer**],
  [**@q-inho**])
- ♻️ Move the C++ code for the Python bindings to the top-level `bindings`
  directory ([#982]) ([**@denialhaag**])
- ♻️ Move all Python code (no tests) to the top-level `python` directory
  ([#982]) ([**@denialhaag**])
- ⚡ Improve performance of getNqubits for StandardOperations ([#959])
  ([**@ystade**])
- ♻️ Move Make-State Functionality To StateGeneration ([#984])
  ([**@MatthiasReumann**])
- ♻️ Outsource definition of standard operations from MLIR dialects to reduce
  redundancy ([#933]) ([**@ystade**])
- ♻️ Unify operands and results in MLIR dialects ([#931]) ([**@ystade**])
- ⏪️ Restore support for (MLIR and) LLVM v19 ([#934]) ([**@flowerthrower**],
  [**@ystade**])
- ⬆️ Update nlohmann_json to `v3.12.0` ([#921]) ([**@burgholzer**])

## [3.0.2] - 2025-04-07

### Added

- 📝 Add JOSS journal reference and citation information ([#913])
  ([**@burgholzer**])
- 📝 Add new links to Python package metadata ([#911]) ([**@burgholzer**])

### Fixed

- 📝 Fix old links in Python package metadata ([#911]) ([**@burgholzer**])

## [3.0.1] - 2025-04-07

### Fixed

- 🐛 Fix doxygen build on RtD to include C++ API docs ([#912])
  ([**@burgholzer**])

## [3.0.0] - 2025-04-06

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#300)._

### Added

- ✨ Ship shared C++ libraries with `mqt-core` Python package ([#662])
  ([**@burgholzer**])
- ✨ Add Python bindings for the DD package ([#838]) ([**@burgholzer**])
- ✨ Add direct MQT `QuantumComputation` to Qiskit `QuantumCircuit` export
  ([#859]) ([**@burgholzer**])
- ✨ Support for Qiskit 2.0+ ([#860]) ([**@burgholzer**])
- ✨ Add initial infrastructure for MLIR within the MQT ([#878], [#879], [#892],
  [#893], [#895]) ([**@burgholzer**], [**@ystade**], [**@DRovara**],
  [**@flowerthrower**], [**@BertiFlorea**])
- ✨ Add State Preparation Algorithm ([#543]) ([**@M-J-Hochreiter**])
- 🚸 Add support for indexed identifiers to OpenQASM 3 parser ([#832])
  ([**@burgholzer**])
- 🚸 Allow indexed registers as operation arguments ([#839]) ([**@burgholzer**])
- 📝 Add documentation for the DD package ([#831]) ([**@burgholzer**])
- 📝 Add documentation for the ZX package ([#817]) ([**@pehamTom**])
- 📝 Add C++ API docs setup ([#817]) ([**@pehamTom**], [**@burgholzer**])

### Changed

- **Breaking**: 🚚 MQT Core has moved to the [munich-quantum-toolkit] GitHub
  organization
- **Breaking**: ✨ Adopt [PEP 735] dependency groups ([#762])
  ([**@burgholzer**])
- **Breaking**: ♻️ Encapsulate the OpenQASM parser in its own library ([#822])
  ([**@burgholzer**])
- **Breaking**: ♻️ Replace `Config` template from DD package with constructor
  argument ([#886]) ([**@burgholzer**])
- **Breaking**: ♻️ Remove template parameters from `MemoryManager` and adjacent
  classes ([#866]) ([**@rotmanjanez**])
- **Breaking**: ♻️ Refactor algorithms to use factory functions instead of
  inheritance ([**@a9b7e70**]) ([**@burgholzer**])
- **Breaking**: ♻️ Change pointer parameters to references in DD package
  ([#798]) ([**@burgholzer**])
- **Breaking**: ♻️ Change registers from typedef to actual type ([#807])
  ([**@burgholzer**])
- **Breaking**: ♻️ Refactor `NAComputation` class hierarchy ([#846], [#877])
  ([**@ystade**])
- **Breaking**: ⬆️ Bump minimum required CMake version to `3.24.0` ([#879])
  ([**@burgholzer**])
- **Breaking**: ⬆️ Bump minimum required `uv` version to `0.5.20` ([#802])
  ([**@burgholzer**])
- 📝 Rework existing project documentation ([#789], [#842]) ([**@burgholzer**])
- 📄 Use [PEP 639] license expressions ([#847]) ([**@burgholzer**])

### Removed

- **Breaking**: 🔥 Remove the `Teleportation` gate from the IR ([#882])
  ([**@burgholzer**])
- **Breaking**: 🔥 Remove parsers for `.real`, `.qc`, `.tfc`, and `GRCS` files
  ([#822]) ([**@burgholzer**])
- **Breaking**: 🔥 Remove tensor dump functionality ([#798]) ([**@burgholzer**])
- **Breaking**: 🔥 Remove `extract_probability_vector` functionality ([#883])
  ([**@burgholzer**])

### Fixed

- 🐛 Fix Qiskit layout import and handling ([#849], [#858]) ([**@burgholzer**])
- 🐛 Properly handle timing literals in QASM parser ([#724]) ([**@burgholzer**])
- 🐛 Fix stripping of idle qubits ([#763]) ([**@burgholzer**])
- 🐛 Fix permutation handling in OpenQASM dump ([#810]) ([**@burgholzer**])
- 🐛 Fix out-of-bounds error in ZX `EdgeIterator` ([#758]) ([**@burgholzer**])
- 🐛 Fix endianness in DCX and XX_minus_YY gate matrix definition ([#741])
  ([**@burgholzer**])
- 🐛 Fix needless dummy register in empty circuit construction ([#758])
  ([**@burgholzer**])

## [2.7.0] - 2024-10-08

_📚 Refer to the
[GitHub Release Notes](https://github.com/munich-quantum-toolkit/core/releases)
for previous changelogs._

<!-- Version links -->

[4.3.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v4.3.0
[4.2.1]: https://github.com/munich-quantum-toolkit/core/releases/tag/v4.2.1
[4.2.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v4.2.0
[4.1.1]: https://github.com/munich-quantum-toolkit/core/releases/tag/v4.1.1
[4.1.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v4.1.0
[4.0.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v4.0.0
[3.10.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.10.0
[3.9.2]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.9.2
[3.9.1]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.9.1
[3.9.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.9.0
[3.8.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.8.0
[3.7.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.7.0
[3.6.1]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.6.1
[3.6.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.6.0
[3.5.1]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.5.1
[3.5.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.5.0
[3.4.1]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.4.1
[3.4.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.4.0
[3.3.3]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.3.3
[3.3.2]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.3.2
[3.3.1]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.3.1
[3.3.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.3.0
[3.2.1]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.2.1
[3.2.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.2.0
[3.1.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.1.0
[3.0.2]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.0.2
[3.0.1]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.0.1
[3.0.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v3.0.0
[2.7.0]: https://github.com/munich-quantum-toolkit/core/releases/tag/v2.7.0

<!-- PR links (sorted by PR number in descending order) -->

[#4030]: https://github.com/munich-quantum-toolkit/core/pull/4030
[#4027]: https://github.com/munich-quantum-toolkit/core/pull/4027
[#4026]: https://github.com/munich-quantum-toolkit/core/pull/4026
[#4025]: https://github.com/munich-quantum-toolkit/core/pull/4025
[#4021]: https://github.com/munich-quantum-toolkit/core/pull/4021
[#4020]: https://github.com/munich-quantum-toolkit/core/pull/4020
[#4011]: https://github.com/munich-quantum-toolkit/core/pull/4011
[#4010]: https://github.com/munich-quantum-toolkit/core/pull/4010
[#4009]: https://github.com/munich-quantum-toolkit/core/pull/4009
[#4008]: https://github.com/munich-quantum-toolkit/core/pull/4008
[#4007]: https://github.com/munich-quantum-toolkit/core/pull/4007
[#4006]: https://github.com/munich-quantum-toolkit/core/pull/4006
[#4004]: https://github.com/munich-quantum-toolkit/core/pull/4004
[#4003]: https://github.com/munich-quantum-toolkit/core/pull/4003
[#4001]: https://github.com/munich-quantum-toolkit/core/pull/4001
[#4000]: https://github.com/munich-quantum-toolkit/core/pull/4000
[#3999]: https://github.com/munich-quantum-toolkit/core/pull/3999
[#3998]: https://github.com/munich-quantum-toolkit/core/pull/3998
[#3997]: https://github.com/munich-quantum-toolkit/core/pull/3997
[#3996]: https://github.com/munich-quantum-toolkit/core/pull/3996
[#3995]: https://github.com/munich-quantum-toolkit/core/pull/3995
[#3994]: https://github.com/munich-quantum-toolkit/core/pull/3994
[#3993]: https://github.com/munich-quantum-toolkit/core/pull/3993
[#3992]: https://github.com/munich-quantum-toolkit/core/pull/3992
[#3991]: https://github.com/munich-quantum-toolkit/core/pull/3991
[#3990]: https://github.com/munich-quantum-toolkit/core/pull/3990
[#3989]: https://github.com/munich-quantum-toolkit/core/pull/3989
[#3988]: https://github.com/munich-quantum-toolkit/core/pull/3988
[#3986]: https://github.com/munich-quantum-toolkit/core/pull/3986
[#3984]: https://github.com/munich-quantum-toolkit/core/pull/3984
[#3983]: https://github.com/munich-quantum-toolkit/core/pull/3983
[#3982]: https://github.com/munich-quantum-toolkit/core/pull/3982
[#3981]: https://github.com/munich-quantum-toolkit/core/pull/3981
[#3980]: https://github.com/munich-quantum-toolkit/core/pull/3980
[#3979]: https://github.com/munich-quantum-toolkit/core/pull/3979
[#3978]: https://github.com/munich-quantum-toolkit/core/pull/3978
[#3977]: https://github.com/munich-quantum-toolkit/core/pull/3977
[#3976]: https://github.com/munich-quantum-toolkit/core/pull/3976
[#3974]: https://github.com/munich-quantum-toolkit/core/pull/3974
[#3970]: https://github.com/munich-quantum-toolkit/core/pull/3970
[#3968]: https://github.com/munich-quantum-toolkit/core/pull/3968
[#3967]: https://github.com/munich-quantum-toolkit/core/pull/3967
[#3965]: https://github.com/munich-quantum-toolkit/core/pull/3965
[#3963]: https://github.com/munich-quantum-toolkit/core/pull/3963
[#3962]: https://github.com/munich-quantum-toolkit/core/pull/3962
[#3961]: https://github.com/munich-quantum-toolkit/core/pull/3961
[#3959]: https://github.com/munich-quantum-toolkit/core/pull/3959
[#3958]: https://github.com/munich-quantum-toolkit/core/pull/3958
[#3957]: https://github.com/munich-quantum-toolkit/core/pull/3957
[#3955]: https://github.com/munich-quantum-toolkit/core/pull/3955
[#3954]: https://github.com/munich-quantum-toolkit/core/pull/3954
[#3953]: https://github.com/munich-quantum-toolkit/core/pull/3953
[#3952]: https://github.com/munich-quantum-toolkit/core/pull/3952
[#3951]: https://github.com/munich-quantum-toolkit/core/pull/3951
[#3950]: https://github.com/munich-quantum-toolkit/core/pull/3950
[#3949]: https://github.com/munich-quantum-toolkit/core/pull/3949
[#3948]: https://github.com/munich-quantum-toolkit/core/pull/3948
[#3947]: https://github.com/munich-quantum-toolkit/core/pull/3947
[#3946]: https://github.com/munich-quantum-toolkit/core/pull/3946
[#3945]: https://github.com/munich-quantum-toolkit/core/pull/3945
[#3944]: https://github.com/munich-quantum-toolkit/core/pull/3944
[#3943]: https://github.com/munich-quantum-toolkit/core/pull/3943
[#3942]: https://github.com/munich-quantum-toolkit/core/pull/3942
[#3941]: https://github.com/munich-quantum-toolkit/core/pull/3941
[#3939]: https://github.com/munich-quantum-toolkit/core/pull/3939
[#3938]: https://github.com/munich-quantum-toolkit/core/pull/3938
[#3937]: https://github.com/munich-quantum-toolkit/core/pull/3937
[#3936]: https://github.com/munich-quantum-toolkit/core/pull/3936
[#3935]: https://github.com/munich-quantum-toolkit/core/pull/3935
[#3934]: https://github.com/munich-quantum-toolkit/core/pull/3934
[#3933]: https://github.com/munich-quantum-toolkit/core/pull/3933
[#3931]: https://github.com/munich-quantum-toolkit/core/pull/3931
[#3930]: https://github.com/munich-quantum-toolkit/core/pull/3930
[#3929]: https://github.com/munich-quantum-toolkit/core/pull/3929
[#3928]: https://github.com/munich-quantum-toolkit/core/pull/3928
[#3927]: https://github.com/munich-quantum-toolkit/core/pull/3927
[#3925]: https://github.com/munich-quantum-toolkit/core/pull/3925
[#3924]: https://github.com/munich-quantum-toolkit/core/pull/3924
[#3923]: https://github.com/munich-quantum-toolkit/core/pull/3923
[#3922]: https://github.com/munich-quantum-toolkit/core/pull/3922
[#3921]: https://github.com/munich-quantum-toolkit/core/pull/3921
[#3919]: https://github.com/munich-quantum-toolkit/core/pull/3919
[#3918]: https://github.com/munich-quantum-toolkit/core/pull/3918
[#3916]: https://github.com/munich-quantum-toolkit/core/pull/3916
[#3915]: https://github.com/munich-quantum-toolkit/core/pull/3915
[#3913]: https://github.com/munich-quantum-toolkit/core/pull/3913
[#3911]: https://github.com/munich-quantum-toolkit/core/pull/3911
[#3910]: https://github.com/munich-quantum-toolkit/core/pull/3910
[#3906]: https://github.com/munich-quantum-toolkit/core/pull/3906
[#3903]: https://github.com/munich-quantum-toolkit/core/pull/3903
[#3902]: https://github.com/munich-quantum-toolkit/core/pull/3902
[#3900]: https://github.com/munich-quantum-toolkit/core/pull/3900
[#3898]: https://github.com/munich-quantum-toolkit/core/pull/3898
[#3896]: https://github.com/munich-quantum-toolkit/core/pull/3896
[#3894]: https://github.com/munich-quantum-toolkit/core/pull/3894
[#3889]: https://github.com/munich-quantum-toolkit/core/pull/3889
[#3888]: https://github.com/munich-quantum-toolkit/core/pull/3888
[#3887]: https://github.com/munich-quantum-toolkit/core/pull/3887
[#3885]: https://github.com/munich-quantum-toolkit/core/pull/3885
[#3881]: https://github.com/munich-quantum-toolkit/core/pull/3881
[#3879]: https://github.com/munich-quantum-toolkit/core/pull/3879
[#3878]: https://github.com/munich-quantum-toolkit/core/pull/3878
[#3877]: https://github.com/munich-quantum-toolkit/core/pull/3877
[#3874]: https://github.com/munich-quantum-toolkit/core/pull/3874
[#3872]: https://github.com/munich-quantum-toolkit/core/pull/3872
[#3870]: https://github.com/munich-quantum-toolkit/core/pull/3870
[#3868]: https://github.com/munich-quantum-toolkit/core/pull/3868
[#3866]: https://github.com/munich-quantum-toolkit/core/pull/3866
[#3865]: https://github.com/munich-quantum-toolkit/core/pull/3865
[#3864]: https://github.com/munich-quantum-toolkit/core/pull/3864
[#3863]: https://github.com/munich-quantum-toolkit/core/pull/3863
[#3862]: https://github.com/munich-quantum-toolkit/core/pull/3862
[#3860]: https://github.com/munich-quantum-toolkit/core/pull/3860
[#3859]: https://github.com/munich-quantum-toolkit/core/pull/3859
[#3858]: https://github.com/munich-quantum-toolkit/core/pull/3858
[#3856]: https://github.com/munich-quantum-toolkit/core/pull/3856
[#3855]: https://github.com/munich-quantum-toolkit/core/pull/3855
[#3854]: https://github.com/munich-quantum-toolkit/core/pull/3854
[#3853]: https://github.com/munich-quantum-toolkit/core/pull/3853
[#3844]: https://github.com/munich-quantum-toolkit/core/pull/3844
[#3843]: https://github.com/munich-quantum-toolkit/core/pull/3843
[#3841]: https://github.com/munich-quantum-toolkit/core/pull/3841
[#3838]: https://github.com/munich-quantum-toolkit/core/pull/3838
[#3836]: https://github.com/munich-quantum-toolkit/core/pull/3836
[#3835]: https://github.com/munich-quantum-toolkit/core/pull/3835
[#3834]: https://github.com/munich-quantum-toolkit/core/pull/3834
[#3833]: https://github.com/munich-quantum-toolkit/core/pull/3833
[#3832]: https://github.com/munich-quantum-toolkit/core/pull/3832
[#3831]: https://github.com/munich-quantum-toolkit/core/pull/3831
[#3829]: https://github.com/munich-quantum-toolkit/core/pull/3829
[#3828]: https://github.com/munich-quantum-toolkit/core/pull/3828
[#3827]: https://github.com/munich-quantum-toolkit/core/pull/3827
[#3826]: https://github.com/munich-quantum-toolkit/core/pull/3826
[#3824]: https://github.com/munich-quantum-toolkit/core/pull/3824
[#3823]: https://github.com/munich-quantum-toolkit/core/pull/3823
[#3822]: https://github.com/munich-quantum-toolkit/core/pull/3822
[#3821]: https://github.com/munich-quantum-toolkit/core/pull/3821
[#3820]: https://github.com/munich-quantum-toolkit/core/pull/3820
[#3819]: https://github.com/munich-quantum-toolkit/core/pull/3819
[#3817]: https://github.com/munich-quantum-toolkit/core/pull/3817
[#3816]: https://github.com/munich-quantum-toolkit/core/pull/3816
[#3815]: https://github.com/munich-quantum-toolkit/core/pull/3815
[#3812]: https://github.com/munich-quantum-toolkit/core/pull/3812
[#3811]: https://github.com/munich-quantum-toolkit/core/pull/3811
[#3810]: https://github.com/munich-quantum-toolkit/core/pull/3810
[#3798]: https://github.com/munich-quantum-toolkit/core/pull/3798
[#3797]: https://github.com/munich-quantum-toolkit/core/pull/3797
[#3795]: https://github.com/munich-quantum-toolkit/core/pull/3795
[#3786]: https://github.com/munich-quantum-toolkit/core/pull/3786
[#3785]: https://github.com/munich-quantum-toolkit/core/pull/3785
[#3784]: https://github.com/munich-quantum-toolkit/core/pull/3784
[#3782]: https://github.com/munich-quantum-toolkit/core/pull/3782
[#3781]: https://github.com/munich-quantum-toolkit/core/pull/3781
[#3780]: https://github.com/munich-quantum-toolkit/core/pull/3780
[#3779]: https://github.com/munich-quantum-toolkit/core/pull/3779
[#3778]: https://github.com/munich-quantum-toolkit/core/pull/3778
[#3777]: https://github.com/munich-quantum-toolkit/core/pull/3777
[#3776]: https://github.com/munich-quantum-toolkit/core/pull/3776
[#3774]: https://github.com/munich-quantum-toolkit/core/pull/3774
[#3773]: https://github.com/munich-quantum-toolkit/core/pull/3773
[#3772]: https://github.com/munich-quantum-toolkit/core/pull/3772
[#3771]: https://github.com/munich-quantum-toolkit/core/pull/3771
[#3770]: https://github.com/munich-quantum-toolkit/core/pull/3770
[#3769]: https://github.com/munich-quantum-toolkit/core/pull/3769
[#3768]: https://github.com/munich-quantum-toolkit/core/pull/3768
[#3767]: https://github.com/munich-quantum-toolkit/core/pull/3767
[#3766]: https://github.com/munich-quantum-toolkit/core/pull/3766
[#3765]: https://github.com/munich-quantum-toolkit/core/pull/3765
[#3764]: https://github.com/munich-quantum-toolkit/core/pull/3764
[#3763]: https://github.com/munich-quantum-toolkit/core/pull/3763
[#3762]: https://github.com/munich-quantum-toolkit/core/pull/3762
[#3761]: https://github.com/munich-quantum-toolkit/core/pull/3761
[#3759]: https://github.com/munich-quantum-toolkit/core/pull/3759
[#3758]: https://github.com/munich-quantum-toolkit/core/pull/3758
[#3756]: https://github.com/munich-quantum-toolkit/core/pull/3756
[#3755]: https://github.com/munich-quantum-toolkit/core/pull/3755
[#3754]: https://github.com/munich-quantum-toolkit/core/pull/3754
[#3753]: https://github.com/munich-quantum-toolkit/core/pull/3753
[#3751]: https://github.com/munich-quantum-toolkit/core/pull/3751
[#3750]: https://github.com/munich-quantum-toolkit/core/pull/3750
[#3748]: https://github.com/munich-quantum-toolkit/core/pull/3748
[#3744]: https://github.com/munich-quantum-toolkit/core/pull/3744
[#3743]: https://github.com/munich-quantum-toolkit/core/pull/3743
[#3742]: https://github.com/munich-quantum-toolkit/core/pull/3742
[#3741]: https://github.com/munich-quantum-toolkit/core/pull/3741
[#3740]: https://github.com/munich-quantum-toolkit/core/pull/3740
[#3739]: https://github.com/munich-quantum-toolkit/core/pull/3739
[#3738]: https://github.com/munich-quantum-toolkit/core/pull/3738
[#3737]: https://github.com/munich-quantum-toolkit/core/pull/3737
[#3735]: https://github.com/munich-quantum-toolkit/core/pull/3735
[#3730]: https://github.com/munich-quantum-toolkit/core/pull/3730
[#3729]: https://github.com/munich-quantum-toolkit/core/pull/3729
[#3728]: https://github.com/munich-quantum-toolkit/core/pull/3728
[#3727]: https://github.com/munich-quantum-toolkit/core/pull/3727
[#3726]: https://github.com/munich-quantum-toolkit/core/pull/3726
[#3725]: https://github.com/munich-quantum-toolkit/core/pull/3725
[#3723]: https://github.com/munich-quantum-toolkit/core/pull/3723
[#3721]: https://github.com/munich-quantum-toolkit/core/pull/3721
[#3717]: https://github.com/munich-quantum-toolkit/core/pull/3717
[#3716]: https://github.com/munich-quantum-toolkit/core/pull/3716
[#3712]: https://github.com/munich-quantum-toolkit/core/pull/3712
[#3711]: https://github.com/munich-quantum-toolkit/core/pull/3711
[#3710]: https://github.com/munich-quantum-toolkit/core/pull/3710
[#3708]: https://github.com/munich-quantum-toolkit/core/pull/3708
[#3707]: https://github.com/munich-quantum-toolkit/core/pull/3707
[#3706]: https://github.com/munich-quantum-toolkit/core/pull/3706
[#3703]: https://github.com/munich-quantum-toolkit/core/pull/3703
[#3702]: https://github.com/munich-quantum-toolkit/core/pull/3702
[#3701]: https://github.com/munich-quantum-toolkit/core/pull/3701
[#3699]: https://github.com/munich-quantum-toolkit/core/pull/3699
[#3698]: https://github.com/munich-quantum-toolkit/core/pull/3698
[#3697]: https://github.com/munich-quantum-toolkit/core/pull/3697
[#3696]: https://github.com/munich-quantum-toolkit/core/pull/3696
[#3695]: https://github.com/munich-quantum-toolkit/core/pull/3695
[#3691]: https://github.com/munich-quantum-toolkit/core/pull/3691
[#3687]: https://github.com/munich-quantum-toolkit/core/pull/3687
[#3685]: https://github.com/munich-quantum-toolkit/core/pull/3685
[#3683]: https://github.com/munich-quantum-toolkit/core/pull/3683
[#3681]: https://github.com/munich-quantum-toolkit/core/pull/3681
[#3680]: https://github.com/munich-quantum-toolkit/core/pull/3680
[#3679]: https://github.com/munich-quantum-toolkit/core/pull/3679
[#3678]: https://github.com/munich-quantum-toolkit/core/pull/3678
[#3677]: https://github.com/munich-quantum-toolkit/core/pull/3677
[#3676]: https://github.com/munich-quantum-toolkit/core/pull/3676
[#3675]: https://github.com/munich-quantum-toolkit/core/pull/3675
[#3674]: https://github.com/munich-quantum-toolkit/core/pull/3674
[#3672]: https://github.com/munich-quantum-toolkit/core/pull/3672
[#3670]: https://github.com/munich-quantum-toolkit/core/pull/3670
[#3668]: https://github.com/munich-quantum-toolkit/core/pull/3668
[#3667]: https://github.com/munich-quantum-toolkit/core/pull/3667
[#3665]: https://github.com/munich-quantum-toolkit/core/pull/3665
[#3664]: https://github.com/munich-quantum-toolkit/core/pull/3664
[#3663]: https://github.com/munich-quantum-toolkit/core/pull/3663
[#3662]: https://github.com/munich-quantum-toolkit/core/pull/3662
[#3661]: https://github.com/munich-quantum-toolkit/core/pull/3661
[#3660]: https://github.com/munich-quantum-toolkit/core/pull/3660
[#3659]: https://github.com/munich-quantum-toolkit/core/pull/3659
[#3658]: https://github.com/munich-quantum-toolkit/core/pull/3658
[#3657]: https://github.com/munich-quantum-toolkit/core/pull/3657
[#3656]: https://github.com/munich-quantum-toolkit/core/pull/3656
[#3655]: https://github.com/munich-quantum-toolkit/core/pull/3655
[#3653]: https://github.com/munich-quantum-toolkit/core/pull/3653
[#3652]: https://github.com/munich-quantum-toolkit/core/pull/3652
[#3651]: https://github.com/munich-quantum-toolkit/core/pull/3651
[#3650]: https://github.com/munich-quantum-toolkit/core/pull/3650
[#3649]: https://github.com/munich-quantum-toolkit/core/pull/3649
[#3648]: https://github.com/munich-quantum-toolkit/core/pull/3648
[#3647]: https://github.com/munich-quantum-toolkit/core/pull/3647
[#3645]: https://github.com/munich-quantum-toolkit/core/pull/3645
[#3644]: https://github.com/munich-quantum-toolkit/core/pull/3644
[#3643]: https://github.com/munich-quantum-toolkit/core/pull/3643
[#3642]: https://github.com/munich-quantum-toolkit/core/pull/3642
[#3641]: https://github.com/munich-quantum-toolkit/core/pull/3641
[#3640]: https://github.com/munich-quantum-toolkit/core/pull/3640
[#3639]: https://github.com/munich-quantum-toolkit/core/pull/3639
[#3636]: https://github.com/munich-quantum-toolkit/core/pull/3636
[#3635]: https://github.com/munich-quantum-toolkit/core/pull/3635
[#3634]: https://github.com/munich-quantum-toolkit/core/pull/3634
[#3633]: https://github.com/munich-quantum-toolkit/core/pull/3633
[#3632]: https://github.com/munich-quantum-toolkit/core/pull/3632
[#3630]: https://github.com/munich-quantum-toolkit/core/pull/3630
[#3629]: https://github.com/munich-quantum-toolkit/core/pull/3629
[#3628]: https://github.com/munich-quantum-toolkit/core/pull/3628
[#3626]: https://github.com/munich-quantum-toolkit/core/pull/3626
[#3625]: https://github.com/munich-quantum-toolkit/core/pull/3625
[#3624]: https://github.com/munich-quantum-toolkit/core/pull/3624
[#3623]: https://github.com/munich-quantum-toolkit/core/pull/3623
[#3622]: https://github.com/munich-quantum-toolkit/core/pull/3622
[#3620]: https://github.com/munich-quantum-toolkit/core/pull/3620
[#3619]: https://github.com/munich-quantum-toolkit/core/pull/3619
[#3616]: https://github.com/munich-quantum-toolkit/core/pull/3616
[#3615]: https://github.com/munich-quantum-toolkit/core/pull/3615
[#3614]: https://github.com/munich-quantum-toolkit/core/pull/3614
[#3613]: https://github.com/munich-quantum-toolkit/core/pull/3613
[#3612]: https://github.com/munich-quantum-toolkit/core/pull/3612
[#3611]: https://github.com/munich-quantum-toolkit/core/pull/3611
[#3610]: https://github.com/munich-quantum-toolkit/core/pull/3610
[#3609]: https://github.com/munich-quantum-toolkit/core/pull/3609
[#3608]: https://github.com/munich-quantum-toolkit/core/pull/3608
[#3607]: https://github.com/munich-quantum-toolkit/core/pull/3607
[#3606]: https://github.com/munich-quantum-toolkit/core/pull/3606
[#3605]: https://github.com/munich-quantum-toolkit/core/pull/3605
[#3604]: https://github.com/munich-quantum-toolkit/core/pull/3604
[#3603]: https://github.com/munich-quantum-toolkit/core/pull/3603
[#3602]: https://github.com/munich-quantum-toolkit/core/pull/3602
[#3601]: https://github.com/munich-quantum-toolkit/core/pull/3601
[#3600]: https://github.com/munich-quantum-toolkit/core/pull/3600
[#3598]: https://github.com/munich-quantum-toolkit/core/pull/3598
[#3597]: https://github.com/munich-quantum-toolkit/core/pull/3597
[#3596]: https://github.com/munich-quantum-toolkit/core/pull/3596
[#3594]: https://github.com/munich-quantum-toolkit/core/pull/3594
[#3593]: https://github.com/munich-quantum-toolkit/core/pull/3593
[#3592]: https://github.com/munich-quantum-toolkit/core/pull/3592
[#3591]: https://github.com/munich-quantum-toolkit/core/pull/3591
[#3590]: https://github.com/munich-quantum-toolkit/core/pull/3590
[#3589]: https://github.com/munich-quantum-toolkit/core/pull/3589
[#3588]: https://github.com/munich-quantum-toolkit/core/pull/3588
[#3587]: https://github.com/munich-quantum-toolkit/core/pull/3587
[#3586]: https://github.com/munich-quantum-toolkit/core/pull/3586
[#3583]: https://github.com/munich-quantum-toolkit/core/pull/3583
[#3582]: https://github.com/munich-quantum-toolkit/core/pull/3582
[#3581]: https://github.com/munich-quantum-toolkit/core/pull/3581
[#3578]: https://github.com/munich-quantum-toolkit/core/pull/3578
[#3577]: https://github.com/munich-quantum-toolkit/core/pull/3577
[#3575]: https://github.com/munich-quantum-toolkit/core/pull/3575
[#3574]: https://github.com/munich-quantum-toolkit/core/pull/3574
[#3573]: https://github.com/munich-quantum-toolkit/core/pull/3573
[#3570]: https://github.com/munich-quantum-toolkit/core/pull/3570
[#3569]: https://github.com/munich-quantum-toolkit/core/pull/3569
[#3568]: https://github.com/munich-quantum-toolkit/core/pull/3568
[#3567]: https://github.com/munich-quantum-toolkit/core/pull/3567
[#3566]: https://github.com/munich-quantum-toolkit/core/pull/3566
[#3564]: https://github.com/munich-quantum-toolkit/core/pull/3564
[#3562]: https://github.com/munich-quantum-toolkit/core/pull/3562
[#3561]: https://github.com/munich-quantum-toolkit/core/pull/3561
[#3560]: https://github.com/munich-quantum-toolkit/core/pull/3560
[#3558]: https://github.com/munich-quantum-toolkit/core/pull/3558
[#3556]: https://github.com/munich-quantum-toolkit/core/pull/3556
[#3555]: https://github.com/munich-quantum-toolkit/core/pull/3555
[#3554]: https://github.com/munich-quantum-toolkit/core/pull/3554
[#3553]: https://github.com/munich-quantum-toolkit/core/pull/3553
[#3552]: https://github.com/munich-quantum-toolkit/core/pull/3552
[#3551]: https://github.com/munich-quantum-toolkit/core/pull/3551
[#3550]: https://github.com/munich-quantum-toolkit/core/pull/3550
[#3549]: https://github.com/munich-quantum-toolkit/core/pull/3549
[#3548]: https://github.com/munich-quantum-toolkit/core/pull/3548
[#3547]: https://github.com/munich-quantum-toolkit/core/pull/3547
[#3546]: https://github.com/munich-quantum-toolkit/core/pull/3546
[#3545]: https://github.com/munich-quantum-toolkit/core/pull/3545
[#3544]: https://github.com/munich-quantum-toolkit/core/pull/3544
[#3543]: https://github.com/munich-quantum-toolkit/core/pull/3543
[#3542]: https://github.com/munich-quantum-toolkit/core/pull/3542
[#3541]: https://github.com/munich-quantum-toolkit/core/pull/3541
[#3540]: https://github.com/munich-quantum-toolkit/core/pull/3540
[#3539]: https://github.com/munich-quantum-toolkit/core/pull/3539
[#3538]: https://github.com/munich-quantum-toolkit/core/pull/3538
[#3537]: https://github.com/munich-quantum-toolkit/core/pull/3537
[#3535]: https://github.com/munich-quantum-toolkit/core/pull/3535
[#3534]: https://github.com/munich-quantum-toolkit/core/pull/3534
[#3533]: https://github.com/munich-quantum-toolkit/core/pull/3533
[#3532]: https://github.com/munich-quantum-toolkit/core/pull/3532
[#3531]: https://github.com/munich-quantum-toolkit/core/pull/3531
[#3530]: https://github.com/munich-quantum-toolkit/core/pull/3530
[#3529]: https://github.com/munich-quantum-toolkit/core/pull/3529
[#3528]: https://github.com/munich-quantum-toolkit/core/pull/3528
[#3527]: https://github.com/munich-quantum-toolkit/core/pull/3527
[#3526]: https://github.com/munich-quantum-toolkit/core/pull/3526
[#3525]: https://github.com/munich-quantum-toolkit/core/pull/3525
[#3524]: https://github.com/munich-quantum-toolkit/core/pull/3524
[#3523]: https://github.com/munich-quantum-toolkit/core/pull/3523
[#3522]: https://github.com/munich-quantum-toolkit/core/pull/3522
[#3521]: https://github.com/munich-quantum-toolkit/core/pull/3521
[#3520]: https://github.com/munich-quantum-toolkit/core/pull/3520
[#3519]: https://github.com/munich-quantum-toolkit/core/pull/3519
[#3518]: https://github.com/munich-quantum-toolkit/core/pull/3518
[#3517]: https://github.com/munich-quantum-toolkit/core/pull/3517
[#3516]: https://github.com/munich-quantum-toolkit/core/pull/3516
[#3515]: https://github.com/munich-quantum-toolkit/core/pull/3515
[#3514]: https://github.com/munich-quantum-toolkit/core/pull/3514
[#3513]: https://github.com/munich-quantum-toolkit/core/pull/3513
[#3512]: https://github.com/munich-quantum-toolkit/core/pull/3512
[#3511]: https://github.com/munich-quantum-toolkit/core/pull/3511
[#3510]: https://github.com/munich-quantum-toolkit/core/pull/3510
[#3509]: https://github.com/munich-quantum-toolkit/core/pull/3509
[#3508]: https://github.com/munich-quantum-toolkit/core/pull/3508
[#3506]: https://github.com/munich-quantum-toolkit/core/pull/3506
[#3505]: https://github.com/munich-quantum-toolkit/core/pull/3505
[#3503]: https://github.com/munich-quantum-toolkit/core/pull/3503
[#3502]: https://github.com/munich-quantum-toolkit/core/pull/3502
[#3501]: https://github.com/munich-quantum-toolkit/core/pull/3501
[#3500]: https://github.com/munich-quantum-toolkit/core/pull/3500
[#3498]: https://github.com/munich-quantum-toolkit/core/pull/3498
[#3497]: https://github.com/munich-quantum-toolkit/core/pull/3497
[#3496]: https://github.com/munich-quantum-toolkit/core/pull/3496
[#3495]: https://github.com/munich-quantum-toolkit/core/pull/3495
[#3494]: https://github.com/munich-quantum-toolkit/core/pull/3494
[#3493]: https://github.com/munich-quantum-toolkit/core/pull/3493
[#3492]: https://github.com/munich-quantum-toolkit/core/pull/3492
[#3491]: https://github.com/munich-quantum-toolkit/core/pull/3491
[#3490]: https://github.com/munich-quantum-toolkit/core/pull/3490
[#3489]: https://github.com/munich-quantum-toolkit/core/pull/3489
[#3488]: https://github.com/munich-quantum-toolkit/core/pull/3488
[#3487]: https://github.com/munich-quantum-toolkit/core/pull/3487
[#3486]: https://github.com/munich-quantum-toolkit/core/pull/3486
[#3485]: https://github.com/munich-quantum-toolkit/core/pull/3485
[#3483]: https://github.com/munich-quantum-toolkit/core/pull/3483
[#3481]: https://github.com/munich-quantum-toolkit/core/pull/3481
[#3478]: https://github.com/munich-quantum-toolkit/core/pull/3478
[#3477]: https://github.com/munich-quantum-toolkit/core/pull/3477
[#3476]: https://github.com/munich-quantum-toolkit/core/pull/3476
[#3475]: https://github.com/munich-quantum-toolkit/core/pull/3475
[#3474]: https://github.com/munich-quantum-toolkit/core/pull/3474
[#3473]: https://github.com/munich-quantum-toolkit/core/pull/3473
[#3472]: https://github.com/munich-quantum-toolkit/core/pull/3472
[#3471]: https://github.com/munich-quantum-toolkit/core/pull/3471
[#3470]: https://github.com/munich-quantum-toolkit/core/pull/3470
[#3469]: https://github.com/munich-quantum-toolkit/core/pull/3469
[#3468]: https://github.com/munich-quantum-toolkit/core/pull/3468
[#3467]: https://github.com/munich-quantum-toolkit/core/pull/3467
[#3466]: https://github.com/munich-quantum-toolkit/core/pull/3466
[#3465]: https://github.com/munich-quantum-toolkit/core/pull/3465
[#3464]: https://github.com/munich-quantum-toolkit/core/pull/3464
[#3463]: https://github.com/munich-quantum-toolkit/core/pull/3463
[#3462]: https://github.com/munich-quantum-toolkit/core/pull/3462
[#3461]: https://github.com/munich-quantum-toolkit/core/pull/3461
[#3460]: https://github.com/munich-quantum-toolkit/core/pull/3460
[#3459]: https://github.com/munich-quantum-toolkit/core/pull/3459
[#3457]: https://github.com/munich-quantum-toolkit/core/pull/3457
[#3452]: https://github.com/munich-quantum-toolkit/core/pull/3452
[#3451]: https://github.com/munich-quantum-toolkit/core/pull/3451
[#3450]: https://github.com/munich-quantum-toolkit/core/pull/3450
[#3449]: https://github.com/munich-quantum-toolkit/core/pull/3449
[#3448]: https://github.com/munich-quantum-toolkit/core/pull/3448
[#3447]: https://github.com/munich-quantum-toolkit/core/pull/3447
[#3446]: https://github.com/munich-quantum-toolkit/core/pull/3446
[#3445]: https://github.com/munich-quantum-toolkit/core/pull/3445
[#3444]: https://github.com/munich-quantum-toolkit/core/pull/3444
[#3443]: https://github.com/munich-quantum-toolkit/core/pull/3443
[#3442]: https://github.com/munich-quantum-toolkit/core/pull/3442
[#3441]: https://github.com/munich-quantum-toolkit/core/pull/3441
[#3440]: https://github.com/munich-quantum-toolkit/core/pull/3440
[#3439]: https://github.com/munich-quantum-toolkit/core/pull/3439
[#3438]: https://github.com/munich-quantum-toolkit/core/pull/3438
[#3437]: https://github.com/munich-quantum-toolkit/core/pull/3437
[#3436]: https://github.com/munich-quantum-toolkit/core/pull/3436
[#3435]: https://github.com/munich-quantum-toolkit/core/pull/3435
[#3434]: https://github.com/munich-quantum-toolkit/core/pull/3434
[#3433]: https://github.com/munich-quantum-toolkit/core/pull/3433
[#3432]: https://github.com/munich-quantum-toolkit/core/pull/3432
[#3431]: https://github.com/munich-quantum-toolkit/core/pull/3431
[#3429]: https://github.com/munich-quantum-toolkit/core/pull/3429
[#3428]: https://github.com/munich-quantum-toolkit/core/pull/3428
[#3427]: https://github.com/munich-quantum-toolkit/core/pull/3427
[#3426]: https://github.com/munich-quantum-toolkit/core/pull/3426
[#3425]: https://github.com/munich-quantum-toolkit/core/pull/3425
[#3423]: https://github.com/munich-quantum-toolkit/core/pull/3423
[#3421]: https://github.com/munich-quantum-toolkit/core/pull/3421
[#3418]: https://github.com/munich-quantum-toolkit/core/pull/3418
[#3417]: https://github.com/munich-quantum-toolkit/core/pull/3417
[#3416]: https://github.com/munich-quantum-toolkit/core/pull/3416
[#3415]: https://github.com/munich-quantum-toolkit/core/pull/3415
[#3413]: https://github.com/munich-quantum-toolkit/core/pull/3413
[#3412]: https://github.com/munich-quantum-toolkit/core/pull/3412
[#3409]: https://github.com/munich-quantum-toolkit/core/pull/3409
[#3408]: https://github.com/munich-quantum-toolkit/core/pull/3408
[#3406]: https://github.com/munich-quantum-toolkit/core/pull/3406
[#3405]: https://github.com/munich-quantum-toolkit/core/pull/3405
[#3404]: https://github.com/munich-quantum-toolkit/core/pull/3404
[#3403]: https://github.com/munich-quantum-toolkit/core/pull/3403
[#3395]: https://github.com/munich-quantum-toolkit/core/pull/3395
[#3394]: https://github.com/munich-quantum-toolkit/core/pull/3394
[#3393]: https://github.com/munich-quantum-toolkit/core/pull/3393
[#3392]: https://github.com/munich-quantum-toolkit/core/pull/3392
[#3388]: https://github.com/munich-quantum-toolkit/core/pull/3388
[#3387]: https://github.com/munich-quantum-toolkit/core/pull/3387
[#3386]: https://github.com/munich-quantum-toolkit/core/pull/3386
[#3384]: https://github.com/munich-quantum-toolkit/core/pull/3384
[#3382]: https://github.com/munich-quantum-toolkit/core/pull/3382
[#3381]: https://github.com/munich-quantum-toolkit/core/pull/3381
[#3379]: https://github.com/munich-quantum-toolkit/core/pull/3379
[#3377]: https://github.com/munich-quantum-toolkit/core/pull/3377
[#3375]: https://github.com/munich-quantum-toolkit/core/pull/3375
[#3372]: https://github.com/munich-quantum-toolkit/core/pull/3372
[#3371]: https://github.com/munich-quantum-toolkit/core/pull/3371
[#3370]: https://github.com/munich-quantum-toolkit/core/pull/3370
[#3369]: https://github.com/munich-quantum-toolkit/core/pull/3369
[#3368]: https://github.com/munich-quantum-toolkit/core/pull/3368
[#3367]: https://github.com/munich-quantum-toolkit/core/pull/3367
[#3366]: https://github.com/munich-quantum-toolkit/core/pull/3366
[#3365]: https://github.com/munich-quantum-toolkit/core/pull/3365
[#3360]: https://github.com/munich-quantum-toolkit/core/pull/3360
[#3359]: https://github.com/munich-quantum-toolkit/core/pull/3359
[#3358]: https://github.com/munich-quantum-toolkit/core/pull/3358
[#3357]: https://github.com/munich-quantum-toolkit/core/pull/3357
[#3351]: https://github.com/munich-quantum-toolkit/core/pull/3351
[#3349]: https://github.com/munich-quantum-toolkit/core/pull/3349
[#3348]: https://github.com/munich-quantum-toolkit/core/pull/3348
[#3346]: https://github.com/munich-quantum-toolkit/core/pull/3346
[#3343]: https://github.com/munich-quantum-toolkit/core/pull/3343
[#3341]: https://github.com/munich-quantum-toolkit/core/pull/3341
[#3339]: https://github.com/munich-quantum-toolkit/core/pull/3339
[#3338]: https://github.com/munich-quantum-toolkit/core/pull/3338
[#3337]: https://github.com/munich-quantum-toolkit/core/pull/3337
[#3336]: https://github.com/munich-quantum-toolkit/core/pull/3336
[#3334]: https://github.com/munich-quantum-toolkit/core/pull/3334
[#3332]: https://github.com/munich-quantum-toolkit/core/pull/3332
[#3331]: https://github.com/munich-quantum-toolkit/core/pull/3331
[#3326]: https://github.com/munich-quantum-toolkit/core/pull/3326
[#3324]: https://github.com/munich-quantum-toolkit/core/pull/3324
[#3322]: https://github.com/munich-quantum-toolkit/core/pull/3322
[#3321]: https://github.com/munich-quantum-toolkit/core/pull/3321
[#3320]: https://github.com/munich-quantum-toolkit/core/pull/3320
[#3317]: https://github.com/munich-quantum-toolkit/core/pull/3317
[#3316]: https://github.com/munich-quantum-toolkit/core/pull/3316
[#3314]: https://github.com/munich-quantum-toolkit/core/pull/3314
[#3313]: https://github.com/munich-quantum-toolkit/core/pull/3313
[#3312]: https://github.com/munich-quantum-toolkit/core/pull/3312
[#3311]: https://github.com/munich-quantum-toolkit/core/pull/3311
[#3310]: https://github.com/munich-quantum-toolkit/core/pull/3310
[#3309]: https://github.com/munich-quantum-toolkit/core/pull/3309
[#3308]: https://github.com/munich-quantum-toolkit/core/pull/3308
[#3307]: https://github.com/munich-quantum-toolkit/core/pull/3307
[#3303]: https://github.com/munich-quantum-toolkit/core/pull/3303
[#3302]: https://github.com/munich-quantum-toolkit/core/pull/3302
[#3301]: https://github.com/munich-quantum-toolkit/core/pull/3301
[#3299]: https://github.com/munich-quantum-toolkit/core/pull/3299
[#3298]: https://github.com/munich-quantum-toolkit/core/pull/3298
[#3295]: https://github.com/munich-quantum-toolkit/core/pull/3295
[#3294]: https://github.com/munich-quantum-toolkit/core/pull/3294
[#3292]: https://github.com/munich-quantum-toolkit/core/pull/3292
[#3291]: https://github.com/munich-quantum-toolkit/core/pull/3291
[#3290]: https://github.com/munich-quantum-toolkit/core/pull/3290
[#3285]: https://github.com/munich-quantum-toolkit/core/pull/3285
[#3284]: https://github.com/munich-quantum-toolkit/core/pull/3284
[#3283]: https://github.com/munich-quantum-toolkit/core/pull/3283
[#3282]: https://github.com/munich-quantum-toolkit/core/pull/3282
[#3281]: https://github.com/munich-quantum-toolkit/core/pull/3281
[#3280]: https://github.com/munich-quantum-toolkit/core/pull/3280
[#3278]: https://github.com/munich-quantum-toolkit/core/pull/3278
[#3277]: https://github.com/munich-quantum-toolkit/core/pull/3277
[#3276]: https://github.com/munich-quantum-toolkit/core/pull/3276
[#3275]: https://github.com/munich-quantum-toolkit/core/pull/3275
[#3274]: https://github.com/munich-quantum-toolkit/core/pull/3274
[#3273]: https://github.com/munich-quantum-toolkit/core/pull/3273
[#3272]: https://github.com/munich-quantum-toolkit/core/pull/3272
[#3271]: https://github.com/munich-quantum-toolkit/core/pull/3271
[#3270]: https://github.com/munich-quantum-toolkit/core/pull/3270
[#3268]: https://github.com/munich-quantum-toolkit/core/pull/3268
[#3267]: https://github.com/munich-quantum-toolkit/core/pull/3267
[#3266]: https://github.com/munich-quantum-toolkit/core/pull/3266
[#3265]: https://github.com/munich-quantum-toolkit/core/pull/3265
[#3264]: https://github.com/munich-quantum-toolkit/core/pull/3264
[#3262]: https://github.com/munich-quantum-toolkit/core/pull/3262
[#3261]: https://github.com/munich-quantum-toolkit/core/pull/3261
[#3260]: https://github.com/munich-quantum-toolkit/core/pull/3260
[#3256]: https://github.com/munich-quantum-toolkit/core/pull/3256
[#3255]: https://github.com/munich-quantum-toolkit/core/pull/3255
[#3253]: https://github.com/munich-quantum-toolkit/core/pull/3253
[#3249]: https://github.com/munich-quantum-toolkit/core/pull/3249
[#3248]: https://github.com/munich-quantum-toolkit/core/pull/3248
[#3246]: https://github.com/munich-quantum-toolkit/core/pull/3246
[#3245]: https://github.com/munich-quantum-toolkit/core/pull/3245
[#3242]: https://github.com/munich-quantum-toolkit/core/pull/3242
[#3241]: https://github.com/munich-quantum-toolkit/core/pull/3241
[#3236]: https://github.com/munich-quantum-toolkit/core/pull/3236
[#3235]: https://github.com/munich-quantum-toolkit/core/pull/3235
[#3233]: https://github.com/munich-quantum-toolkit/core/pull/3233
[#3232]: https://github.com/munich-quantum-toolkit/core/pull/3232
[#3231]: https://github.com/munich-quantum-toolkit/core/pull/3231
[#3230]: https://github.com/munich-quantum-toolkit/core/pull/3230
[#3229]: https://github.com/munich-quantum-toolkit/core/pull/3229
[#3227]: https://github.com/munich-quantum-toolkit/core/pull/3227
[#3225]: https://github.com/munich-quantum-toolkit/core/pull/3225
[#3224]: https://github.com/munich-quantum-toolkit/core/pull/3224
[#3221]: https://github.com/munich-quantum-toolkit/core/pull/3221
[#3220]: https://github.com/munich-quantum-toolkit/core/pull/3220
[#3218]: https://github.com/munich-quantum-toolkit/core/pull/3218
[#3217]: https://github.com/munich-quantum-toolkit/core/pull/3217
[#3213]: https://github.com/munich-quantum-toolkit/core/pull/3213
[#3212]: https://github.com/munich-quantum-toolkit/core/pull/3212
[#3209]: https://github.com/munich-quantum-toolkit/core/pull/3209
[#3206]: https://github.com/munich-quantum-toolkit/core/pull/3206
[#3205]: https://github.com/munich-quantum-toolkit/core/pull/3205
[#3204]: https://github.com/munich-quantum-toolkit/core/pull/3204
[#3203]: https://github.com/munich-quantum-toolkit/core/pull/3203
[#3200]: https://github.com/munich-quantum-toolkit/core/pull/3200
[#3199]: https://github.com/munich-quantum-toolkit/core/pull/3199
[#3198]: https://github.com/munich-quantum-toolkit/core/pull/3198
[#3196]: https://github.com/munich-quantum-toolkit/core/pull/3196
[#3193]: https://github.com/munich-quantum-toolkit/core/pull/3193
[#3192]: https://github.com/munich-quantum-toolkit/core/pull/3192
[#3190]: https://github.com/munich-quantum-toolkit/core/pull/3190
[#3189]: https://github.com/munich-quantum-toolkit/core/pull/3189
[#3188]: https://github.com/munich-quantum-toolkit/core/pull/3188
[#3185]: https://github.com/munich-quantum-toolkit/core/pull/3185
[#3180]: https://github.com/munich-quantum-toolkit/core/pull/3180
[#3179]: https://github.com/munich-quantum-toolkit/core/pull/3179
[#3175]: https://github.com/munich-quantum-toolkit/core/pull/3175
[#3174]: https://github.com/munich-quantum-toolkit/core/pull/3174
[#3173]: https://github.com/munich-quantum-toolkit/core/pull/3173
[#3172]: https://github.com/munich-quantum-toolkit/core/pull/3172
[#3171]: https://github.com/munich-quantum-toolkit/core/pull/3171
[#3170]: https://github.com/munich-quantum-toolkit/core/pull/3170
[#3169]: https://github.com/munich-quantum-toolkit/core/pull/3169
[#3168]: https://github.com/munich-quantum-toolkit/core/pull/3168
[#3167]: https://github.com/munich-quantum-toolkit/core/pull/3167
[#3165]: https://github.com/munich-quantum-toolkit/core/pull/3165
[#3164]: https://github.com/munich-quantum-toolkit/core/pull/3164
[#3163]: https://github.com/munich-quantum-toolkit/core/pull/3163
[#3162]: https://github.com/munich-quantum-toolkit/core/pull/3162
[#3161]: https://github.com/munich-quantum-toolkit/core/pull/3161
[#3160]: https://github.com/munich-quantum-toolkit/core/pull/3160
[#3159]: https://github.com/munich-quantum-toolkit/core/pull/3159
[#3158]: https://github.com/munich-quantum-toolkit/core/pull/3158
[#3157]: https://github.com/munich-quantum-toolkit/core/pull/3157
[#3154]: https://github.com/munich-quantum-toolkit/core/pull/3154
[#3153]: https://github.com/munich-quantum-toolkit/core/pull/3153
[#3151]: https://github.com/munich-quantum-toolkit/core/pull/3151
[#3149]: https://github.com/munich-quantum-toolkit/core/pull/3149
[#3148]: https://github.com/munich-quantum-toolkit/core/pull/3148
[#3147]: https://github.com/munich-quantum-toolkit/core/pull/3147
[#3146]: https://github.com/munich-quantum-toolkit/core/pull/3146
[#3144]: https://github.com/munich-quantum-toolkit/core/pull/3144
[#3143]: https://github.com/munich-quantum-toolkit/core/pull/3143
[#3141]: https://github.com/munich-quantum-toolkit/core/pull/3141
[#3140]: https://github.com/munich-quantum-toolkit/core/pull/3140
[#3138]: https://github.com/munich-quantum-toolkit/core/pull/3138
[#3134]: https://github.com/munich-quantum-toolkit/core/pull/3134
[#3133]: https://github.com/munich-quantum-toolkit/core/pull/3133
[#3132]: https://github.com/munich-quantum-toolkit/core/pull/3132
[#3131]: https://github.com/munich-quantum-toolkit/core/pull/3131
[#3130]: https://github.com/munich-quantum-toolkit/core/pull/3130
[#3125]: https://github.com/munich-quantum-toolkit/core/pull/3125
[#3118]: https://github.com/munich-quantum-toolkit/core/pull/3118
[#3117]: https://github.com/munich-quantum-toolkit/core/pull/3117
[#3114]: https://github.com/munich-quantum-toolkit/core/pull/3114
[#3113]: https://github.com/munich-quantum-toolkit/core/pull/3113
[#3112]: https://github.com/munich-quantum-toolkit/core/pull/3112
[#3111]: https://github.com/munich-quantum-toolkit/core/pull/3111
[#3110]: https://github.com/munich-quantum-toolkit/core/pull/3110
[#3108]: https://github.com/munich-quantum-toolkit/core/pull/3108
[#3107]: https://github.com/munich-quantum-toolkit/core/pull/3107
[#3106]: https://github.com/munich-quantum-toolkit/core/pull/3106
[#3105]: https://github.com/munich-quantum-toolkit/core/pull/3105
[#3104]: https://github.com/munich-quantum-toolkit/core/pull/3104
[#3103]: https://github.com/munich-quantum-toolkit/core/pull/3103
[#3102]: https://github.com/munich-quantum-toolkit/core/pull/3102
[#3101]: https://github.com/munich-quantum-toolkit/core/pull/3101
[#3098]: https://github.com/munich-quantum-toolkit/core/pull/3098
[#3097]: https://github.com/munich-quantum-toolkit/core/pull/3097
[#3096]: https://github.com/munich-quantum-toolkit/core/pull/3096
[#3095]: https://github.com/munich-quantum-toolkit/core/pull/3095
[#3094]: https://github.com/munich-quantum-toolkit/core/pull/3094
[#3091]: https://github.com/munich-quantum-toolkit/core/pull/3091
[#3090]: https://github.com/munich-quantum-toolkit/core/pull/3090
[#3089]: https://github.com/munich-quantum-toolkit/core/pull/3089
[#3088]: https://github.com/munich-quantum-toolkit/core/pull/3088
[#3087]: https://github.com/munich-quantum-toolkit/core/pull/3087
[#3086]: https://github.com/munich-quantum-toolkit/core/pull/3086
[#3085]: https://github.com/munich-quantum-toolkit/core/pull/3085
[#3084]: https://github.com/munich-quantum-toolkit/core/pull/3084
[#3083]: https://github.com/munich-quantum-toolkit/core/pull/3083
[#3079]: https://github.com/munich-quantum-toolkit/core/pull/3079
[#3078]: https://github.com/munich-quantum-toolkit/core/pull/3078
[#3077]: https://github.com/munich-quantum-toolkit/core/pull/3077
[#3074]: https://github.com/munich-quantum-toolkit/core/pull/3074
[#3073]: https://github.com/munich-quantum-toolkit/core/pull/3073
[#3071]: https://github.com/munich-quantum-toolkit/core/pull/3071
[#3070]: https://github.com/munich-quantum-toolkit/core/pull/3070
[#3069]: https://github.com/munich-quantum-toolkit/core/pull/3069
[#3068]: https://github.com/munich-quantum-toolkit/core/pull/3068
[#3067]: https://github.com/munich-quantum-toolkit/core/pull/3067
[#3066]: https://github.com/munich-quantum-toolkit/core/pull/3066
[#3065]: https://github.com/munich-quantum-toolkit/core/pull/3065
[#3064]: https://github.com/munich-quantum-toolkit/core/pull/3064
[#3062]: https://github.com/munich-quantum-toolkit/core/pull/3062
[#3061]: https://github.com/munich-quantum-toolkit/core/pull/3061
[#3060]: https://github.com/munich-quantum-toolkit/core/pull/3060
[#3059]: https://github.com/munich-quantum-toolkit/core/pull/3059
[#3058]: https://github.com/munich-quantum-toolkit/core/pull/3058
[#3057]: https://github.com/munich-quantum-toolkit/core/pull/3057
[#3056]: https://github.com/munich-quantum-toolkit/core/pull/3056
[#3055]: https://github.com/munich-quantum-toolkit/core/pull/3055
[#3054]: https://github.com/munich-quantum-toolkit/core/pull/3054
[#3051]: https://github.com/munich-quantum-toolkit/core/pull/3051
[#3049]: https://github.com/munich-quantum-toolkit/core/pull/3049
[#3048]: https://github.com/munich-quantum-toolkit/core/pull/3048
[#3047]: https://github.com/munich-quantum-toolkit/core/pull/3047
[#3046]: https://github.com/munich-quantum-toolkit/core/pull/3046
[#3045]: https://github.com/munich-quantum-toolkit/core/pull/3045
[#3043]: https://github.com/munich-quantum-toolkit/core/pull/3043
[#3042]: https://github.com/munich-quantum-toolkit/core/pull/3042
[#3041]: https://github.com/munich-quantum-toolkit/core/pull/3041
[#3039]: https://github.com/munich-quantum-toolkit/core/pull/3039
[#3037]: https://github.com/munich-quantum-toolkit/core/pull/3037
[#3033]: https://github.com/munich-quantum-toolkit/core/pull/3033
[#3032]: https://github.com/munich-quantum-toolkit/core/pull/3032
[#3031]: https://github.com/munich-quantum-toolkit/core/pull/3031
[#3030]: https://github.com/munich-quantum-toolkit/core/pull/3030
[#3029]: https://github.com/munich-quantum-toolkit/core/pull/3029
[#3027]: https://github.com/munich-quantum-toolkit/core/pull/3027
[#3024]: https://github.com/munich-quantum-toolkit/core/pull/3024
[#3022]: https://github.com/munich-quantum-toolkit/core/pull/3022
[#3019]: https://github.com/munich-quantum-toolkit/core/pull/3019
[#3018]: https://github.com/munich-quantum-toolkit/core/pull/3018
[#3015]: https://github.com/munich-quantum-toolkit/core/pull/3015
[#3014]: https://github.com/munich-quantum-toolkit/core/pull/3014
[#3009]: https://github.com/munich-quantum-toolkit/core/pull/3009
[#3008]: https://github.com/munich-quantum-toolkit/core/pull/3008
[#3005]: https://github.com/munich-quantum-toolkit/core/pull/3005
[#3004]: https://github.com/munich-quantum-toolkit/core/pull/3004
[#3003]: https://github.com/munich-quantum-toolkit/core/pull/3003
[#2999]: https://github.com/munich-quantum-toolkit/core/pull/2999
[#2996]: https://github.com/munich-quantum-toolkit/core/pull/2996
[#2995]: https://github.com/munich-quantum-toolkit/core/pull/2995
[#2993]: https://github.com/munich-quantum-toolkit/core/pull/2993
[#2991]: https://github.com/munich-quantum-toolkit/core/pull/2991
[#2990]: https://github.com/munich-quantum-toolkit/core/pull/2990
[#2989]: https://github.com/munich-quantum-toolkit/core/pull/2989
[#2988]: https://github.com/munich-quantum-toolkit/core/pull/2988
[#2987]: https://github.com/munich-quantum-toolkit/core/pull/2987
[#2986]: https://github.com/munich-quantum-toolkit/core/pull/2986
[#2985]: https://github.com/munich-quantum-toolkit/core/pull/2985
[#2980]: https://github.com/munich-quantum-toolkit/core/pull/2980
[#2978]: https://github.com/munich-quantum-toolkit/core/pull/2978
[#2977]: https://github.com/munich-quantum-toolkit/core/pull/2977
[#2976]: https://github.com/munich-quantum-toolkit/core/pull/2976
[#2975]: https://github.com/munich-quantum-toolkit/core/pull/2975
[#2973]: https://github.com/munich-quantum-toolkit/core/pull/2973
[#2972]: https://github.com/munich-quantum-toolkit/core/pull/2972
[#2971]: https://github.com/munich-quantum-toolkit/core/pull/2971
[#2970]: https://github.com/munich-quantum-toolkit/core/pull/2970
[#2968]: https://github.com/munich-quantum-toolkit/core/pull/2968
[#2967]: https://github.com/munich-quantum-toolkit/core/pull/2967
[#2966]: https://github.com/munich-quantum-toolkit/core/pull/2966
[#2965]: https://github.com/munich-quantum-toolkit/core/pull/2965
[#2964]: https://github.com/munich-quantum-toolkit/core/pull/2964
[#2962]: https://github.com/munich-quantum-toolkit/core/pull/2962
[#2961]: https://github.com/munich-quantum-toolkit/core/pull/2961
[#2960]: https://github.com/munich-quantum-toolkit/core/pull/2960
[#2959]: https://github.com/munich-quantum-toolkit/core/pull/2959
[#2958]: https://github.com/munich-quantum-toolkit/core/pull/2958
[#2957]: https://github.com/munich-quantum-toolkit/core/pull/2957
[#2955]: https://github.com/munich-quantum-toolkit/core/pull/2955
[#2954]: https://github.com/munich-quantum-toolkit/core/pull/2954
[#2953]: https://github.com/munich-quantum-toolkit/core/pull/2953
[#2946]: https://github.com/munich-quantum-toolkit/core/pull/2946
[#2944]: https://github.com/munich-quantum-toolkit/core/pull/2944
[#2943]: https://github.com/munich-quantum-toolkit/core/pull/2943
[#2941]: https://github.com/munich-quantum-toolkit/core/pull/2941
[#2940]: https://github.com/munich-quantum-toolkit/core/pull/2940
[#2938]: https://github.com/munich-quantum-toolkit/core/pull/2938
[#2937]: https://github.com/munich-quantum-toolkit/core/pull/2937
[#2936]: https://github.com/munich-quantum-toolkit/core/pull/2936
[#2935]: https://github.com/munich-quantum-toolkit/core/pull/2935
[#2933]: https://github.com/munich-quantum-toolkit/core/pull/2933
[#2932]: https://github.com/munich-quantum-toolkit/core/pull/2932
[#2931]: https://github.com/munich-quantum-toolkit/core/pull/2931
[#2930]: https://github.com/munich-quantum-toolkit/core/pull/2930
[#2929]: https://github.com/munich-quantum-toolkit/core/pull/2929
[#2928]: https://github.com/munich-quantum-toolkit/core/pull/2928
[#2927]: https://github.com/munich-quantum-toolkit/core/pull/2927
[#2925]: https://github.com/munich-quantum-toolkit/core/pull/2925
[#2924]: https://github.com/munich-quantum-toolkit/core/pull/2924
[#2921]: https://github.com/munich-quantum-toolkit/core/pull/2921
[#2920]: https://github.com/munich-quantum-toolkit/core/pull/2920
[#2918]: https://github.com/munich-quantum-toolkit/core/pull/2918
[#2917]: https://github.com/munich-quantum-toolkit/core/pull/2917
[#2914]: https://github.com/munich-quantum-toolkit/core/pull/2914
[#2913]: https://github.com/munich-quantum-toolkit/core/pull/2913
[#2912]: https://github.com/munich-quantum-toolkit/core/pull/2912
[#2910]: https://github.com/munich-quantum-toolkit/core/pull/2910
[#2906]: https://github.com/munich-quantum-toolkit/core/pull/2906
[#2904]: https://github.com/munich-quantum-toolkit/core/pull/2904
[#2903]: https://github.com/munich-quantum-toolkit/core/pull/2903
[#2901]: https://github.com/munich-quantum-toolkit/core/pull/2901
[#2898]: https://github.com/munich-quantum-toolkit/core/pull/2898
[#2897]: https://github.com/munich-quantum-toolkit/core/pull/2897
[#2896]: https://github.com/munich-quantum-toolkit/core/pull/2896
[#2895]: https://github.com/munich-quantum-toolkit/core/pull/2895
[#2894]: https://github.com/munich-quantum-toolkit/core/pull/2894
[#2893]: https://github.com/munich-quantum-toolkit/core/pull/2893
[#2892]: https://github.com/munich-quantum-toolkit/core/pull/2892
[#2891]: https://github.com/munich-quantum-toolkit/core/pull/2891
[#2890]: https://github.com/munich-quantum-toolkit/core/pull/2890
[#2889]: https://github.com/munich-quantum-toolkit/core/pull/2889
[#2886]: https://github.com/munich-quantum-toolkit/core/pull/2886
[#2884]: https://github.com/munich-quantum-toolkit/core/pull/2884
[#2883]: https://github.com/munich-quantum-toolkit/core/pull/2883
[#2882]: https://github.com/munich-quantum-toolkit/core/pull/2882
[#2881]: https://github.com/munich-quantum-toolkit/core/pull/2881
[#2880]: https://github.com/munich-quantum-toolkit/core/pull/2880
[#2879]: https://github.com/munich-quantum-toolkit/core/pull/2879
[#2878]: https://github.com/munich-quantum-toolkit/core/pull/2878
[#2877]: https://github.com/munich-quantum-toolkit/core/pull/2877
[#2875]: https://github.com/munich-quantum-toolkit/core/pull/2875
[#2874]: https://github.com/munich-quantum-toolkit/core/pull/2874
[#2873]: https://github.com/munich-quantum-toolkit/core/pull/2873
[#2872]: https://github.com/munich-quantum-toolkit/core/pull/2872
[#2870]: https://github.com/munich-quantum-toolkit/core/pull/2870
[#2869]: https://github.com/munich-quantum-toolkit/core/pull/2869
[#2868]: https://github.com/munich-quantum-toolkit/core/pull/2868
[#2867]: https://github.com/munich-quantum-toolkit/core/pull/2867
[#2865]: https://github.com/munich-quantum-toolkit/core/pull/2865
[#2860]: https://github.com/munich-quantum-toolkit/core/pull/2860
[#2859]: https://github.com/munich-quantum-toolkit/core/pull/2859
[#2858]: https://github.com/munich-quantum-toolkit/core/pull/2858
[#2857]: https://github.com/munich-quantum-toolkit/core/pull/2857
[#2856]: https://github.com/munich-quantum-toolkit/core/pull/2856
[#2855]: https://github.com/munich-quantum-toolkit/core/pull/2855
[#2854]: https://github.com/munich-quantum-toolkit/core/pull/2854
[#2853]: https://github.com/munich-quantum-toolkit/core/pull/2853
[#2852]: https://github.com/munich-quantum-toolkit/core/pull/2852
[#2851]: https://github.com/munich-quantum-toolkit/core/pull/2851
[#2849]: https://github.com/munich-quantum-toolkit/core/pull/2849
[#2846]: https://github.com/munich-quantum-toolkit/core/pull/2846
[#2845]: https://github.com/munich-quantum-toolkit/core/pull/2845
[#2844]: https://github.com/munich-quantum-toolkit/core/pull/2844
[#2843]: https://github.com/munich-quantum-toolkit/core/pull/2843
[#2842]: https://github.com/munich-quantum-toolkit/core/pull/2842
[#2841]: https://github.com/munich-quantum-toolkit/core/pull/2841
[#2840]: https://github.com/munich-quantum-toolkit/core/pull/2840
[#2839]: https://github.com/munich-quantum-toolkit/core/pull/2839
[#2837]: https://github.com/munich-quantum-toolkit/core/pull/2837
[#2836]: https://github.com/munich-quantum-toolkit/core/pull/2836
[#2834]: https://github.com/munich-quantum-toolkit/core/pull/2834
[#2833]: https://github.com/munich-quantum-toolkit/core/pull/2833
[#2831]: https://github.com/munich-quantum-toolkit/core/pull/2831
[#2830]: https://github.com/munich-quantum-toolkit/core/pull/2830
[#2825]: https://github.com/munich-quantum-toolkit/core/pull/2825
[#2824]: https://github.com/munich-quantum-toolkit/core/pull/2824
[#2823]: https://github.com/munich-quantum-toolkit/core/pull/2823
[#2822]: https://github.com/munich-quantum-toolkit/core/pull/2822
[#2821]: https://github.com/munich-quantum-toolkit/core/pull/2821
[#2819]: https://github.com/munich-quantum-toolkit/core/pull/2819
[#2818]: https://github.com/munich-quantum-toolkit/core/pull/2818
[#2817]: https://github.com/munich-quantum-toolkit/core/pull/2817
[#2816]: https://github.com/munich-quantum-toolkit/core/pull/2816
[#2815]: https://github.com/munich-quantum-toolkit/core/pull/2815
[#2814]: https://github.com/munich-quantum-toolkit/core/pull/2814
[#2813]: https://github.com/munich-quantum-toolkit/core/pull/2813
[#2812]: https://github.com/munich-quantum-toolkit/core/pull/2812
[#2810]: https://github.com/munich-quantum-toolkit/core/pull/2810
[#2807]: https://github.com/munich-quantum-toolkit/core/pull/2807
[#2806]: https://github.com/munich-quantum-toolkit/core/pull/2806
[#2803]: https://github.com/munich-quantum-toolkit/core/pull/2803
[#2802]: https://github.com/munich-quantum-toolkit/core/pull/2802
[#2801]: https://github.com/munich-quantum-toolkit/core/pull/2801
[#2800]: https://github.com/munich-quantum-toolkit/core/pull/2800
[#2798]: https://github.com/munich-quantum-toolkit/core/pull/2798
[#2797]: https://github.com/munich-quantum-toolkit/core/pull/2797
[#2791]: https://github.com/munich-quantum-toolkit/core/pull/2791
[#2789]: https://github.com/munich-quantum-toolkit/core/pull/2789
[#2788]: https://github.com/munich-quantum-toolkit/core/pull/2788
[#2787]: https://github.com/munich-quantum-toolkit/core/pull/2787
[#2782]: https://github.com/munich-quantum-toolkit/core/pull/2782
[#2780]: https://github.com/munich-quantum-toolkit/core/pull/2780
[#2778]: https://github.com/munich-quantum-toolkit/core/pull/2778
[#2777]: https://github.com/munich-quantum-toolkit/core/pull/2777
[#2776]: https://github.com/munich-quantum-toolkit/core/pull/2776
[#2775]: https://github.com/munich-quantum-toolkit/core/pull/2775
[#2774]: https://github.com/munich-quantum-toolkit/core/pull/2774
[#2772]: https://github.com/munich-quantum-toolkit/core/pull/2772
[#2770]: https://github.com/munich-quantum-toolkit/core/pull/2770
[#2769]: https://github.com/munich-quantum-toolkit/core/pull/2769
[#2767]: https://github.com/munich-quantum-toolkit/core/pull/2767
[#2766]: https://github.com/munich-quantum-toolkit/core/pull/2766
[#2764]: https://github.com/munich-quantum-toolkit/core/pull/2764
[#2759]: https://github.com/munich-quantum-toolkit/core/pull/2759
[#2758]: https://github.com/munich-quantum-toolkit/core/pull/2758
[#2757]: https://github.com/munich-quantum-toolkit/core/pull/2757
[#2756]: https://github.com/munich-quantum-toolkit/core/pull/2756
[#2755]: https://github.com/munich-quantum-toolkit/core/pull/2755
[#2754]: https://github.com/munich-quantum-toolkit/core/pull/2754
[#2753]: https://github.com/munich-quantum-toolkit/core/pull/2753
[#2752]: https://github.com/munich-quantum-toolkit/core/pull/2752
[#2751]: https://github.com/munich-quantum-toolkit/core/pull/2751
[#2744]: https://github.com/munich-quantum-toolkit/core/pull/2744
[#2743]: https://github.com/munich-quantum-toolkit/core/pull/2743
[#2742]: https://github.com/munich-quantum-toolkit/core/pull/2742
[#2741]: https://github.com/munich-quantum-toolkit/core/pull/2741
[#2740]: https://github.com/munich-quantum-toolkit/core/pull/2740
[#2739]: https://github.com/munich-quantum-toolkit/core/pull/2739
[#2738]: https://github.com/munich-quantum-toolkit/core/pull/2738
[#2737]: https://github.com/munich-quantum-toolkit/core/pull/2737
[#2734]: https://github.com/munich-quantum-toolkit/core/pull/2734
[#2733]: https://github.com/munich-quantum-toolkit/core/pull/2733
[#2732]: https://github.com/munich-quantum-toolkit/core/pull/2732
[#2731]: https://github.com/munich-quantum-toolkit/core/pull/2731
[#2730]: https://github.com/munich-quantum-toolkit/core/pull/2730
[#2720]: https://github.com/munich-quantum-toolkit/core/pull/2720
[#2719]: https://github.com/munich-quantum-toolkit/core/pull/2719
[#2718]: https://github.com/munich-quantum-toolkit/core/pull/2718
[#2717]: https://github.com/munich-quantum-toolkit/core/pull/2717
[#2716]: https://github.com/munich-quantum-toolkit/core/pull/2716
[#2715]: https://github.com/munich-quantum-toolkit/core/pull/2715
[#2707]: https://github.com/munich-quantum-toolkit/core/pull/2707
[#2701]: https://github.com/munich-quantum-toolkit/core/pull/2701
[#2698]: https://github.com/munich-quantum-toolkit/core/pull/2698
[#2697]: https://github.com/munich-quantum-toolkit/core/pull/2697
[#2696]: https://github.com/munich-quantum-toolkit/core/pull/2696
[#2695]: https://github.com/munich-quantum-toolkit/core/pull/2695
[#2691]: https://github.com/munich-quantum-toolkit/core/pull/2691
[#2690]: https://github.com/munich-quantum-toolkit/core/pull/2690
[#2688]: https://github.com/munich-quantum-toolkit/core/pull/2688
[#2687]: https://github.com/munich-quantum-toolkit/core/pull/2687
[#2686]: https://github.com/munich-quantum-toolkit/core/pull/2686
[#2683]: https://github.com/munich-quantum-toolkit/core/pull/2683
[#2680]: https://github.com/munich-quantum-toolkit/core/pull/2680
[#2679]: https://github.com/munich-quantum-toolkit/core/pull/2679
[#2678]: https://github.com/munich-quantum-toolkit/core/pull/2678
[#2676]: https://github.com/munich-quantum-toolkit/core/pull/2676
[#2668]: https://github.com/munich-quantum-toolkit/core/pull/2668
[#2660]: https://github.com/munich-quantum-toolkit/core/pull/2660
[#2655]: https://github.com/munich-quantum-toolkit/core/pull/2655
[#2654]: https://github.com/munich-quantum-toolkit/core/pull/2654
[#2647]: https://github.com/munich-quantum-toolkit/core/pull/2647
[#2646]: https://github.com/munich-quantum-toolkit/core/pull/2646
[#2644]: https://github.com/munich-quantum-toolkit/core/pull/2644
[#2637]: https://github.com/munich-quantum-toolkit/core/pull/2637
[#2636]: https://github.com/munich-quantum-toolkit/core/pull/2636
[#2633]: https://github.com/munich-quantum-toolkit/core/pull/2633
[#2629]: https://github.com/munich-quantum-toolkit/core/pull/2629
[#2625]: https://github.com/munich-quantum-toolkit/core/pull/2625
[#2624]: https://github.com/munich-quantum-toolkit/core/pull/2624
[#2623]: https://github.com/munich-quantum-toolkit/core/pull/2623
[#2618]: https://github.com/munich-quantum-toolkit/core/pull/2618
[#2617]: https://github.com/munich-quantum-toolkit/core/pull/2617
[#2615]: https://github.com/munich-quantum-toolkit/core/pull/2615
[#2612]: https://github.com/munich-quantum-toolkit/core/pull/2612
[#2610]: https://github.com/munich-quantum-toolkit/core/pull/2610
[#2609]: https://github.com/munich-quantum-toolkit/core/pull/2609
[#2608]: https://github.com/munich-quantum-toolkit/core/pull/2608
[#2607]: https://github.com/munich-quantum-toolkit/core/pull/2607
[#2606]: https://github.com/munich-quantum-toolkit/core/pull/2606
[#2605]: https://github.com/munich-quantum-toolkit/core/pull/2605
[#2604]: https://github.com/munich-quantum-toolkit/core/pull/2604
[#2602]: https://github.com/munich-quantum-toolkit/core/pull/2602
[#2599]: https://github.com/munich-quantum-toolkit/core/pull/2599
[#2597]: https://github.com/munich-quantum-toolkit/core/pull/2597
[#2595]: https://github.com/munich-quantum-toolkit/core/pull/2595
[#2594]: https://github.com/munich-quantum-toolkit/core/pull/2594
[#2591]: https://github.com/munich-quantum-toolkit/core/pull/2591
[#2590]: https://github.com/munich-quantum-toolkit/core/pull/2590
[#2585]: https://github.com/munich-quantum-toolkit/core/pull/2585
[#2584]: https://github.com/munich-quantum-toolkit/core/pull/2584
[#2583]: https://github.com/munich-quantum-toolkit/core/pull/2583
[#2582]: https://github.com/munich-quantum-toolkit/core/pull/2582
[#2581]: https://github.com/munich-quantum-toolkit/core/pull/2581
[#2580]: https://github.com/munich-quantum-toolkit/core/pull/2580
[#2578]: https://github.com/munich-quantum-toolkit/core/pull/2578
[#2577]: https://github.com/munich-quantum-toolkit/core/pull/2577
[#2575]: https://github.com/munich-quantum-toolkit/core/pull/2575
[#2574]: https://github.com/munich-quantum-toolkit/core/pull/2574
[#2573]: https://github.com/munich-quantum-toolkit/core/pull/2573
[#2567]: https://github.com/munich-quantum-toolkit/core/pull/2567
[#2566]: https://github.com/munich-quantum-toolkit/core/pull/2566
[#2565]: https://github.com/munich-quantum-toolkit/core/pull/2565
[#2563]: https://github.com/munich-quantum-toolkit/core/pull/2563
[#2561]: https://github.com/munich-quantum-toolkit/core/pull/2561
[#2560]: https://github.com/munich-quantum-toolkit/core/pull/2560
[#2559]: https://github.com/munich-quantum-toolkit/core/pull/2559
[#2553]: https://github.com/munich-quantum-toolkit/core/pull/2553
[#2552]: https://github.com/munich-quantum-toolkit/core/pull/2552
[#2551]: https://github.com/munich-quantum-toolkit/core/pull/2551
[#2550]: https://github.com/munich-quantum-toolkit/core/pull/2550
[#2549]: https://github.com/munich-quantum-toolkit/core/pull/2549
[#2547]: https://github.com/munich-quantum-toolkit/core/pull/2547
[#2546]: https://github.com/munich-quantum-toolkit/core/pull/2546
[#2545]: https://github.com/munich-quantum-toolkit/core/pull/2545
[#2544]: https://github.com/munich-quantum-toolkit/core/pull/2544
[#2543]: https://github.com/munich-quantum-toolkit/core/pull/2543
[#2542]: https://github.com/munich-quantum-toolkit/core/pull/2542
[#2538]: https://github.com/munich-quantum-toolkit/core/pull/2538
[#2537]: https://github.com/munich-quantum-toolkit/core/pull/2537
[#2535]: https://github.com/munich-quantum-toolkit/core/pull/2535
[#2531]: https://github.com/munich-quantum-toolkit/core/pull/2531
[#2526]: https://github.com/munich-quantum-toolkit/core/pull/2526
[#2525]: https://github.com/munich-quantum-toolkit/core/pull/2525
[#2524]: https://github.com/munich-quantum-toolkit/core/pull/2524
[#2523]: https://github.com/munich-quantum-toolkit/core/pull/2523
[#2519]: https://github.com/munich-quantum-toolkit/core/pull/2519
[#2518]: https://github.com/munich-quantum-toolkit/core/pull/2518
[#2517]: https://github.com/munich-quantum-toolkit/core/pull/2517
[#2516]: https://github.com/munich-quantum-toolkit/core/pull/2516
[#2515]: https://github.com/munich-quantum-toolkit/core/pull/2515
[#2514]: https://github.com/munich-quantum-toolkit/core/pull/2514
[#2513]: https://github.com/munich-quantum-toolkit/core/pull/2513
[#2512]: https://github.com/munich-quantum-toolkit/core/pull/2512
[#2511]: https://github.com/munich-quantum-toolkit/core/pull/2511
[#2510]: https://github.com/munich-quantum-toolkit/core/pull/2510
[#2509]: https://github.com/munich-quantum-toolkit/core/pull/2509
[#2508]: https://github.com/munich-quantum-toolkit/core/pull/2508
[#2507]: https://github.com/munich-quantum-toolkit/core/pull/2507
[#2506]: https://github.com/munich-quantum-toolkit/core/pull/2506
[#2505]: https://github.com/munich-quantum-toolkit/core/pull/2505
[#2503]: https://github.com/munich-quantum-toolkit/core/pull/2503
[#2502]: https://github.com/munich-quantum-toolkit/core/pull/2502
[#2501]: https://github.com/munich-quantum-toolkit/core/pull/2501
[#2500]: https://github.com/munich-quantum-toolkit/core/pull/2500
[#2499]: https://github.com/munich-quantum-toolkit/core/pull/2499
[#2498]: https://github.com/munich-quantum-toolkit/core/pull/2498
[#2497]: https://github.com/munich-quantum-toolkit/core/pull/2497
[#2496]: https://github.com/munich-quantum-toolkit/core/pull/2496
[#2495]: https://github.com/munich-quantum-toolkit/core/pull/2495
[#2494]: https://github.com/munich-quantum-toolkit/core/pull/2494
[#2493]: https://github.com/munich-quantum-toolkit/core/pull/2493
[#2492]: https://github.com/munich-quantum-toolkit/core/pull/2492
[#2491]: https://github.com/munich-quantum-toolkit/core/pull/2491
[#2490]: https://github.com/munich-quantum-toolkit/core/pull/2490
[#2489]: https://github.com/munich-quantum-toolkit/core/pull/2489
[#2488]: https://github.com/munich-quantum-toolkit/core/pull/2488
[#2486]: https://github.com/munich-quantum-toolkit/core/pull/2486
[#2485]: https://github.com/munich-quantum-toolkit/core/pull/2485
[#2484]: https://github.com/munich-quantum-toolkit/core/pull/2484
[#2483]: https://github.com/munich-quantum-toolkit/core/pull/2483
[#2482]: https://github.com/munich-quantum-toolkit/core/pull/2482
[#2481]: https://github.com/munich-quantum-toolkit/core/pull/2481
[#2479]: https://github.com/munich-quantum-toolkit/core/pull/2479
[#2478]: https://github.com/munich-quantum-toolkit/core/pull/2478
[#2477]: https://github.com/munich-quantum-toolkit/core/pull/2477
[#2475]: https://github.com/munich-quantum-toolkit/core/pull/2475
[#2474]: https://github.com/munich-quantum-toolkit/core/pull/2474
[#2473]: https://github.com/munich-quantum-toolkit/core/pull/2473
[#2472]: https://github.com/munich-quantum-toolkit/core/pull/2472
[#2470]: https://github.com/munich-quantum-toolkit/core/pull/2470
[#2468]: https://github.com/munich-quantum-toolkit/core/pull/2468
[#2467]: https://github.com/munich-quantum-toolkit/core/pull/2467
[#2466]: https://github.com/munich-quantum-toolkit/core/pull/2466
[#2465]: https://github.com/munich-quantum-toolkit/core/pull/2465
[#2464]: https://github.com/munich-quantum-toolkit/core/pull/2464
[#2463]: https://github.com/munich-quantum-toolkit/core/pull/2463
[#2462]: https://github.com/munich-quantum-toolkit/core/pull/2462
[#2461]: https://github.com/munich-quantum-toolkit/core/pull/2461
[#2460]: https://github.com/munich-quantum-toolkit/core/pull/2460
[#2459]: https://github.com/munich-quantum-toolkit/core/pull/2459
[#2458]: https://github.com/munich-quantum-toolkit/core/pull/2458
[#2457]: https://github.com/munich-quantum-toolkit/core/pull/2457
[#2456]: https://github.com/munich-quantum-toolkit/core/pull/2456
[#2455]: https://github.com/munich-quantum-toolkit/core/pull/2455
[#2454]: https://github.com/munich-quantum-toolkit/core/pull/2454
[#2453]: https://github.com/munich-quantum-toolkit/core/pull/2453
[#2452]: https://github.com/munich-quantum-toolkit/core/pull/2452
[#2451]: https://github.com/munich-quantum-toolkit/core/pull/2451
[#2449]: https://github.com/munich-quantum-toolkit/core/pull/2449
[#2448]: https://github.com/munich-quantum-toolkit/core/pull/2448
[#2447]: https://github.com/munich-quantum-toolkit/core/pull/2447
[#2446]: https://github.com/munich-quantum-toolkit/core/pull/2446
[#2444]: https://github.com/munich-quantum-toolkit/core/pull/2444
[#2443]: https://github.com/munich-quantum-toolkit/core/pull/2443
[#2441]: https://github.com/munich-quantum-toolkit/core/pull/2441
[#2440]: https://github.com/munich-quantum-toolkit/core/pull/2440
[#2439]: https://github.com/munich-quantum-toolkit/core/pull/2439
[#2436]: https://github.com/munich-quantum-toolkit/core/pull/2436
[#2435]: https://github.com/munich-quantum-toolkit/core/pull/2435
[#2426]: https://github.com/munich-quantum-toolkit/core/pull/2426
[#2421]: https://github.com/munich-quantum-toolkit/core/pull/2421
[#2410]: https://github.com/munich-quantum-toolkit/core/pull/2410
[#2409]: https://github.com/munich-quantum-toolkit/core/pull/2409
[#2404]: https://github.com/munich-quantum-toolkit/core/pull/2404
[#2402]: https://github.com/munich-quantum-toolkit/core/pull/2402
[#2399]: https://github.com/munich-quantum-toolkit/core/pull/2399
[#2398]: https://github.com/munich-quantum-toolkit/core/pull/2398
[#2380]: https://github.com/munich-quantum-toolkit/core/pull/2380
[#2373]: https://github.com/munich-quantum-toolkit/core/pull/2373
[#2369]: https://github.com/munich-quantum-toolkit/core/pull/2369
[#2368]: https://github.com/munich-quantum-toolkit/core/pull/2368
[#2358]: https://github.com/munich-quantum-toolkit/core/pull/2358
[#2357]: https://github.com/munich-quantum-toolkit/core/pull/2357
[#2354]: https://github.com/munich-quantum-toolkit/core/pull/2354
[#2351]: https://github.com/munich-quantum-toolkit/core/pull/2351
[#2349]: https://github.com/munich-quantum-toolkit/core/pull/2349
[#2348]: https://github.com/munich-quantum-toolkit/core/pull/2348
[#2344]: https://github.com/munich-quantum-toolkit/core/pull/2344
[#2343]: https://github.com/munich-quantum-toolkit/core/pull/2343
[#2342]: https://github.com/munich-quantum-toolkit/core/pull/2342
[#2340]: https://github.com/munich-quantum-toolkit/core/pull/2340
[#2339]: https://github.com/munich-quantum-toolkit/core/pull/2339
[#2338]: https://github.com/munich-quantum-toolkit/core/pull/2338
[#2337]: https://github.com/munich-quantum-toolkit/core/pull/2337
[#2336]: https://github.com/munich-quantum-toolkit/core/pull/2336
[#2335]: https://github.com/munich-quantum-toolkit/core/pull/2335
[#2334]: https://github.com/munich-quantum-toolkit/core/pull/2334
[#2328]: https://github.com/munich-quantum-toolkit/core/pull/2328
[#2324]: https://github.com/munich-quantum-toolkit/core/pull/2324
[#2323]: https://github.com/munich-quantum-toolkit/core/pull/2323
[#2322]: https://github.com/munich-quantum-toolkit/core/pull/2322
[#2320]: https://github.com/munich-quantum-toolkit/core/pull/2320
[#2316]: https://github.com/munich-quantum-toolkit/core/pull/2316
[#2315]: https://github.com/munich-quantum-toolkit/core/pull/2315
[#2308]: https://github.com/munich-quantum-toolkit/core/pull/2308
[#2307]: https://github.com/munich-quantum-toolkit/core/pull/2307
[#2304]: https://github.com/munich-quantum-toolkit/core/pull/2304
[#2302]: https://github.com/munich-quantum-toolkit/core/pull/2302
[#2301]: https://github.com/munich-quantum-toolkit/core/pull/2301
[#2300]: https://github.com/munich-quantum-toolkit/core/pull/2300
[#2299]: https://github.com/munich-quantum-toolkit/core/pull/2299
[#2298]: https://github.com/munich-quantum-toolkit/core/pull/2298
[#2297]: https://github.com/munich-quantum-toolkit/core/pull/2297
[#2296]: https://github.com/munich-quantum-toolkit/core/pull/2296
[#2295]: https://github.com/munich-quantum-toolkit/core/pull/2295
[#2294]: https://github.com/munich-quantum-toolkit/core/pull/2294
[#2293]: https://github.com/munich-quantum-toolkit/core/pull/2293
[#2291]: https://github.com/munich-quantum-toolkit/core/pull/2291
[#2290]: https://github.com/munich-quantum-toolkit/core/pull/2290
[#2288]: https://github.com/munich-quantum-toolkit/core/pull/2288
[#2285]: https://github.com/munich-quantum-toolkit/core/pull/2285
[#2284]: https://github.com/munich-quantum-toolkit/core/pull/2284
[#2283]: https://github.com/munich-quantum-toolkit/core/pull/2283
[#2282]: https://github.com/munich-quantum-toolkit/core/pull/2282
[#2281]: https://github.com/munich-quantum-toolkit/core/pull/2281
[#2278]: https://github.com/munich-quantum-toolkit/core/pull/2278
[#2272]: https://github.com/munich-quantum-toolkit/core/pull/2272
[#2270]: https://github.com/munich-quantum-toolkit/core/pull/2270
[#2266]: https://github.com/munich-quantum-toolkit/core/pull/2266
[#2262]: https://github.com/munich-quantum-toolkit/core/pull/2262
[#2260]: https://github.com/munich-quantum-toolkit/core/pull/2260
[#2259]: https://github.com/munich-quantum-toolkit/core/pull/2259
[#2258]: https://github.com/munich-quantum-toolkit/core/pull/2258
[#2257]: https://github.com/munich-quantum-toolkit/core/pull/2257
[#2256]: https://github.com/munich-quantum-toolkit/core/pull/2256
[#2249]: https://github.com/munich-quantum-toolkit/core/pull/2249
[#2246]: https://github.com/munich-quantum-toolkit/core/pull/2246
[#2240]: https://github.com/munich-quantum-toolkit/core/pull/2240
[#2233]: https://github.com/munich-quantum-toolkit/core/pull/2233
[#2232]: https://github.com/munich-quantum-toolkit/core/pull/2232
[#2229]: https://github.com/munich-quantum-toolkit/core/pull/2229
[#2228]: https://github.com/munich-quantum-toolkit/core/pull/2228
[#2224]: https://github.com/munich-quantum-toolkit/core/pull/2224
[#2223]: https://github.com/munich-quantum-toolkit/core/pull/2223
[#2220]: https://github.com/munich-quantum-toolkit/core/pull/2220
[#2219]: https://github.com/munich-quantum-toolkit/core/pull/2219
[#2218]: https://github.com/munich-quantum-toolkit/core/pull/2218
[#2217]: https://github.com/munich-quantum-toolkit/core/pull/2217
[#2216]: https://github.com/munich-quantum-toolkit/core/pull/2216
[#2215]: https://github.com/munich-quantum-toolkit/core/pull/2215
[#2214]: https://github.com/munich-quantum-toolkit/core/pull/2214
[#2213]: https://github.com/munich-quantum-toolkit/core/pull/2213
[#2212]: https://github.com/munich-quantum-toolkit/core/pull/2212
[#2211]: https://github.com/munich-quantum-toolkit/core/pull/2211
[#2210]: https://github.com/munich-quantum-toolkit/core/pull/2210
[#2209]: https://github.com/munich-quantum-toolkit/core/pull/2209
[#2205]: https://github.com/munich-quantum-toolkit/core/pull/2205
[#2203]: https://github.com/munich-quantum-toolkit/core/pull/2203
[#2201]: https://github.com/munich-quantum-toolkit/core/pull/2201
[#2200]: https://github.com/munich-quantum-toolkit/core/pull/2200
[#2199]: https://github.com/munich-quantum-toolkit/core/pull/2199
[#2198]: https://github.com/munich-quantum-toolkit/core/pull/2198
[#2197]: https://github.com/munich-quantum-toolkit/core/pull/2197
[#2194]: https://github.com/munich-quantum-toolkit/core/pull/2194
[#2193]: https://github.com/munich-quantum-toolkit/core/pull/2193
[#2189]: https://github.com/munich-quantum-toolkit/core/pull/2189
[#2185]: https://github.com/munich-quantum-toolkit/core/pull/2185
[#2184]: https://github.com/munich-quantum-toolkit/core/pull/2184
[#2181]: https://github.com/munich-quantum-toolkit/core/pull/2181
[#2180]: https://github.com/munich-quantum-toolkit/core/pull/2180
[#2179]: https://github.com/munich-quantum-toolkit/core/pull/2179
[#2178]: https://github.com/munich-quantum-toolkit/core/pull/2178
[#2176]: https://github.com/munich-quantum-toolkit/core/pull/2176
[#2175]: https://github.com/munich-quantum-toolkit/core/pull/2175
[#2169]: https://github.com/munich-quantum-toolkit/core/pull/2169
[#2168]: https://github.com/munich-quantum-toolkit/core/pull/2168
[#2165]: https://github.com/munich-quantum-toolkit/core/pull/2165
[#2163]: https://github.com/munich-quantum-toolkit/core/pull/2163
[#2162]: https://github.com/munich-quantum-toolkit/core/pull/2162
[#2158]: https://github.com/munich-quantum-toolkit/core/pull/2158
[#2157]: https://github.com/munich-quantum-toolkit/core/pull/2157
[#2156]: https://github.com/munich-quantum-toolkit/core/pull/2156
[#2154]: https://github.com/munich-quantum-toolkit/core/pull/2154
[#2150]: https://github.com/munich-quantum-toolkit/core/pull/2150
[#2149]: https://github.com/munich-quantum-toolkit/core/pull/2149
[#2148]: https://github.com/munich-quantum-toolkit/core/pull/2148
[#2147]: https://github.com/munich-quantum-toolkit/core/pull/2147
[#2145]: https://github.com/munich-quantum-toolkit/core/pull/2145
[#2141]: https://github.com/munich-quantum-toolkit/core/pull/2141
[#2140]: https://github.com/munich-quantum-toolkit/core/pull/2140
[#2138]: https://github.com/munich-quantum-toolkit/core/pull/2138
[#2137]: https://github.com/munich-quantum-toolkit/core/pull/2137
[#2136]: https://github.com/munich-quantum-toolkit/core/pull/2136
[#2135]: https://github.com/munich-quantum-toolkit/core/pull/2135
[#2133]: https://github.com/munich-quantum-toolkit/core/pull/2133
[#2128]: https://github.com/munich-quantum-toolkit/core/pull/2128
[#2127]: https://github.com/munich-quantum-toolkit/core/pull/2127
[#2125]: https://github.com/munich-quantum-toolkit/core/pull/2125
[#2124]: https://github.com/munich-quantum-toolkit/core/pull/2124
[#2120]: https://github.com/munich-quantum-toolkit/core/pull/2120
[#2119]: https://github.com/munich-quantum-toolkit/core/pull/2119
[#2118]: https://github.com/munich-quantum-toolkit/core/pull/2118
[#2116]: https://github.com/munich-quantum-toolkit/core/pull/2116
[#2115]: https://github.com/munich-quantum-toolkit/core/pull/2115
[#2114]: https://github.com/munich-quantum-toolkit/core/pull/2114
[#2112]: https://github.com/munich-quantum-toolkit/core/pull/2112
[#2111]: https://github.com/munich-quantum-toolkit/core/pull/2111
[#2108]: https://github.com/munich-quantum-toolkit/core/pull/2108
[#2106]: https://github.com/munich-quantum-toolkit/core/pull/2106
[#2105]: https://github.com/munich-quantum-toolkit/core/pull/2105
[#2084]: https://github.com/munich-quantum-toolkit/core/pull/2084
[#2083]: https://github.com/munich-quantum-toolkit/core/pull/2083
[#2082]: https://github.com/munich-quantum-toolkit/core/pull/2082
[#2079]: https://github.com/munich-quantum-toolkit/core/pull/2079
[#2078]: https://github.com/munich-quantum-toolkit/core/pull/2078
[#2077]: https://github.com/munich-quantum-toolkit/core/pull/2077
[#2075]: https://github.com/munich-quantum-toolkit/core/pull/2075
[#2074]: https://github.com/munich-quantum-toolkit/core/pull/2074
[#2072]: https://github.com/munich-quantum-toolkit/core/pull/2072
[#2066]: https://github.com/munich-quantum-toolkit/core/pull/2066
[#2065]: https://github.com/munich-quantum-toolkit/core/pull/2065
[#2060]: https://github.com/munich-quantum-toolkit/core/pull/2060
[#2058]: https://github.com/munich-quantum-toolkit/core/pull/2058
[#2054]: https://github.com/munich-quantum-toolkit/core/pull/2054
[#2050]: https://github.com/munich-quantum-toolkit/core/pull/2050
[#2049]: https://github.com/munich-quantum-toolkit/core/pull/2049
[#2047]: https://github.com/munich-quantum-toolkit/core/pull/2047
[#2046]: https://github.com/munich-quantum-toolkit/core/pull/2046
[#2044]: https://github.com/munich-quantum-toolkit/core/pull/2044
[#2043]: https://github.com/munich-quantum-toolkit/core/pull/2043
[#2042]: https://github.com/munich-quantum-toolkit/core/pull/2042
[#2041]: https://github.com/munich-quantum-toolkit/core/pull/2041
[#2039]: https://github.com/munich-quantum-toolkit/core/pull/2039
[#2038]: https://github.com/munich-quantum-toolkit/core/pull/2038
[#2036]: https://github.com/munich-quantum-toolkit/core/pull/2036
[#2035]: https://github.com/munich-quantum-toolkit/core/pull/2035
[#2034]: https://github.com/munich-quantum-toolkit/core/pull/2034
[#2031]: https://github.com/munich-quantum-toolkit/core/pull/2031
[#2030]: https://github.com/munich-quantum-toolkit/core/pull/2030
[#2028]: https://github.com/munich-quantum-toolkit/core/pull/2028
[#2026]: https://github.com/munich-quantum-toolkit/core/pull/2026
[#2025]: https://github.com/munich-quantum-toolkit/core/pull/2025
[#2018]: https://github.com/munich-quantum-toolkit/core/pull/2018
[#2017]: https://github.com/munich-quantum-toolkit/core/pull/2017
[#2016]: https://github.com/munich-quantum-toolkit/core/pull/2016
[#2015]: https://github.com/munich-quantum-toolkit/core/pull/2015
[#2014]: https://github.com/munich-quantum-toolkit/core/pull/2014
[#2011]: https://github.com/munich-quantum-toolkit/core/pull/2011
[#2010]: https://github.com/munich-quantum-toolkit/core/pull/2010
[#2008]: https://github.com/munich-quantum-toolkit/core/pull/2008
[#2007]: https://github.com/munich-quantum-toolkit/core/pull/2007
[#2006]: https://github.com/munich-quantum-toolkit/core/pull/2006
[#2005]: https://github.com/munich-quantum-toolkit/core/pull/2005
[#2004]: https://github.com/munich-quantum-toolkit/core/pull/2004
[#2003]: https://github.com/munich-quantum-toolkit/core/pull/2003
[#2002]: https://github.com/munich-quantum-toolkit/core/pull/2002
[#2001]: https://github.com/munich-quantum-toolkit/core/pull/2001
[#2000]: https://github.com/munich-quantum-toolkit/core/pull/2000
[#1999]: https://github.com/munich-quantum-toolkit/core/pull/1999
[#1998]: https://github.com/munich-quantum-toolkit/core/pull/1998
[#1997]: https://github.com/munich-quantum-toolkit/core/pull/1997
[#1996]: https://github.com/munich-quantum-toolkit/core/pull/1996
[#1995]: https://github.com/munich-quantum-toolkit/core/pull/1995
[#1994]: https://github.com/munich-quantum-toolkit/core/pull/1994
[#1993]: https://github.com/munich-quantum-toolkit/core/pull/1993
[#1992]: https://github.com/munich-quantum-toolkit/core/pull/1992
[#1989]: https://github.com/munich-quantum-toolkit/core/pull/1989
[#1988]: https://github.com/munich-quantum-toolkit/core/pull/1988
[#1987]: https://github.com/munich-quantum-toolkit/core/pull/1987
[#1986]: https://github.com/munich-quantum-toolkit/core/pull/1986
[#1985]: https://github.com/munich-quantum-toolkit/core/pull/1985
[#1984]: https://github.com/munich-quantum-toolkit/core/pull/1984
[#1983]: https://github.com/munich-quantum-toolkit/core/pull/1983
[#1980]: https://github.com/munich-quantum-toolkit/core/pull/1980
[#1979]: https://github.com/munich-quantum-toolkit/core/pull/1979
[#1978]: https://github.com/munich-quantum-toolkit/core/pull/1978
[#1976]: https://github.com/munich-quantum-toolkit/core/pull/1976
[#1975]: https://github.com/munich-quantum-toolkit/core/pull/1975
[#1974]: https://github.com/munich-quantum-toolkit/core/pull/1974
[#1973]: https://github.com/munich-quantum-toolkit/core/pull/1973
[#1972]: https://github.com/munich-quantum-toolkit/core/pull/1972
[#1967]: https://github.com/munich-quantum-toolkit/core/pull/1967
[#1965]: https://github.com/munich-quantum-toolkit/core/pull/1965
[#1961]: https://github.com/munich-quantum-toolkit/core/pull/1961
[#1960]: https://github.com/munich-quantum-toolkit/core/pull/1960
[#1959]: https://github.com/munich-quantum-toolkit/core/pull/1959
[#1957]: https://github.com/munich-quantum-toolkit/core/pull/1957
[#1956]: https://github.com/munich-quantum-toolkit/core/pull/1956
[#1954]: https://github.com/munich-quantum-toolkit/core/pull/1954
[#1953]: https://github.com/munich-quantum-toolkit/core/pull/1953
[#1952]: https://github.com/munich-quantum-toolkit/core/pull/1952
[#1951]: https://github.com/munich-quantum-toolkit/core/pull/1951
[#1950]: https://github.com/munich-quantum-toolkit/core/pull/1950
[#1944]: https://github.com/munich-quantum-toolkit/core/pull/1944
[#1939]: https://github.com/munich-quantum-toolkit/core/pull/1939
[#1938]: https://github.com/munich-quantum-toolkit/core/pull/1938
[#1936]: https://github.com/munich-quantum-toolkit/core/pull/1936
[#1935]: https://github.com/munich-quantum-toolkit/core/pull/1935
[#1934]: https://github.com/munich-quantum-toolkit/core/pull/1934
[#1933]: https://github.com/munich-quantum-toolkit/core/pull/1933
[#1930]: https://github.com/munich-quantum-toolkit/core/pull/1930
[#1927]: https://github.com/munich-quantum-toolkit/core/pull/1927
[#1925]: https://github.com/munich-quantum-toolkit/core/pull/1925
[#1924]: https://github.com/munich-quantum-toolkit/core/pull/1924
[#1923]: https://github.com/munich-quantum-toolkit/core/pull/1923
[#1915]: https://github.com/munich-quantum-toolkit/core/pull/1915
[#1914]: https://github.com/munich-quantum-toolkit/core/pull/1914
[#1912]: https://github.com/munich-quantum-toolkit/core/pull/1912
[#1911]: https://github.com/munich-quantum-toolkit/core/pull/1911
[#1910]: https://github.com/munich-quantum-toolkit/core/pull/1910
[#1909]: https://github.com/munich-quantum-toolkit/core/pull/1909
[#1908]: https://github.com/munich-quantum-toolkit/core/pull/1908
[#1907]: https://github.com/munich-quantum-toolkit/core/pull/1907
[#1905]: https://github.com/munich-quantum-toolkit/core/pull/1905
[#1904]: https://github.com/munich-quantum-toolkit/core/pull/1904
[#1899]: https://github.com/munich-quantum-toolkit/core/pull/1899
[#1897]: https://github.com/munich-quantum-toolkit/core/pull/1897
[#1895]: https://github.com/munich-quantum-toolkit/core/pull/1895
[#1887]: https://github.com/munich-quantum-toolkit/core/pull/1887
[#1886]: https://github.com/munich-quantum-toolkit/core/pull/1886
[#1877]: https://github.com/munich-quantum-toolkit/core/pull/1877
[#1873]: https://github.com/munich-quantum-toolkit/core/pull/1873
[#1872]: https://github.com/munich-quantum-toolkit/core/pull/1872
[#1870]: https://github.com/munich-quantum-toolkit/core/pull/1870
[#1869]: https://github.com/munich-quantum-toolkit/core/pull/1869
[#1865]: https://github.com/munich-quantum-toolkit/core/pull/1865
[#1850]: https://github.com/munich-quantum-toolkit/core/pull/1850
[#1849]: https://github.com/munich-quantum-toolkit/core/pull/1849
[#1848]: https://github.com/munich-quantum-toolkit/core/pull/1848
[#1844]: https://github.com/munich-quantum-toolkit/core/pull/1844
[#1842]: https://github.com/munich-quantum-toolkit/core/pull/1842
[#1836]: https://github.com/munich-quantum-toolkit/core/pull/1836
[#1832]: https://github.com/munich-quantum-toolkit/core/pull/1832
[#1830]: https://github.com/munich-quantum-toolkit/core/pull/1830
[#1828]: https://github.com/munich-quantum-toolkit/core/pull/1828
[#1826]: https://github.com/munich-quantum-toolkit/core/pull/1826
[#1824]: https://github.com/munich-quantum-toolkit/core/pull/1824
[#1823]: https://github.com/munich-quantum-toolkit/core/pull/1823
[#1817]: https://github.com/munich-quantum-toolkit/core/pull/1817
[#1815]: https://github.com/munich-quantum-toolkit/core/pull/1815
[#1814]: https://github.com/munich-quantum-toolkit/core/pull/1814
[#1810]: https://github.com/munich-quantum-toolkit/core/pull/1810
[#1809]: https://github.com/munich-quantum-toolkit/core/pull/1809
[#1808]: https://github.com/munich-quantum-toolkit/core/pull/1808
[#1807]: https://github.com/munich-quantum-toolkit/core/pull/1807
[#1806]: https://github.com/munich-quantum-toolkit/core/pull/1806
[#1805]: https://github.com/munich-quantum-toolkit/core/pull/1805
[#1803]: https://github.com/munich-quantum-toolkit/core/pull/1803
[#1802]: https://github.com/munich-quantum-toolkit/core/pull/1802
[#1799]: https://github.com/munich-quantum-toolkit/core/pull/1799
[#1787]: https://github.com/munich-quantum-toolkit/core/pull/1787
[#1786]: https://github.com/munich-quantum-toolkit/core/pull/1786
[#1782]: https://github.com/munich-quantum-toolkit/core/pull/1782
[#1781]: https://github.com/munich-quantum-toolkit/core/pull/1781
[#1780]: https://github.com/munich-quantum-toolkit/core/pull/1780
[#1776]: https://github.com/munich-quantum-toolkit/core/pull/1776
[#1774]: https://github.com/munich-quantum-toolkit/core/pull/1774
[#1773]: https://github.com/munich-quantum-toolkit/core/pull/1773
[#1766]: https://github.com/munich-quantum-toolkit/core/pull/1766
[#1765]: https://github.com/munich-quantum-toolkit/core/pull/1765
[#1762]: https://github.com/munich-quantum-toolkit/core/pull/1762
[#1756]: https://github.com/munich-quantum-toolkit/core/pull/1756
[#1755]: https://github.com/munich-quantum-toolkit/core/pull/1755
[#1751]: https://github.com/munich-quantum-toolkit/core/pull/1751
[#1749]: https://github.com/munich-quantum-toolkit/core/pull/1749
[#1748]: https://github.com/munich-quantum-toolkit/core/pull/1748
[#1737]: https://github.com/munich-quantum-toolkit/core/pull/1737
[#1730]: https://github.com/munich-quantum-toolkit/core/pull/1730
[#1728]: https://github.com/munich-quantum-toolkit/core/pull/1728
[#1720]: https://github.com/munich-quantum-toolkit/core/pull/1720
[#1719]: https://github.com/munich-quantum-toolkit/core/pull/1719
[#1718]: https://github.com/munich-quantum-toolkit/core/pull/1718
[#1717]: https://github.com/munich-quantum-toolkit/core/pull/1717
[#1716]: https://github.com/munich-quantum-toolkit/core/pull/1716
[#1710]: https://github.com/munich-quantum-toolkit/core/pull/1710
[#1709]: https://github.com/munich-quantum-toolkit/core/pull/1709
[#1706]: https://github.com/munich-quantum-toolkit/core/pull/1706
[#1705]: https://github.com/munich-quantum-toolkit/core/pull/1705
[#1702]: https://github.com/munich-quantum-toolkit/core/pull/1702
[#1700]: https://github.com/munich-quantum-toolkit/core/pull/1700
[#1694]: https://github.com/munich-quantum-toolkit/core/pull/1694
[#1687]: https://github.com/munich-quantum-toolkit/core/pull/1687
[#1676]: https://github.com/munich-quantum-toolkit/core/pull/1676
[#1675]: https://github.com/munich-quantum-toolkit/core/pull/1675
[#1674]: https://github.com/munich-quantum-toolkit/core/pull/1674
[#1673]: https://github.com/munich-quantum-toolkit/core/pull/1673
[#1672]: https://github.com/munich-quantum-toolkit/core/pull/1672
[#1664]: https://github.com/munich-quantum-toolkit/core/pull/1664
[#1662]: https://github.com/munich-quantum-toolkit/core/pull/1662
[#1660]: https://github.com/munich-quantum-toolkit/core/pull/1660
[#1652]: https://github.com/munich-quantum-toolkit/core/pull/1652
[#1648]: https://github.com/munich-quantum-toolkit/core/pull/1648
[#1638]: https://github.com/munich-quantum-toolkit/core/pull/1638
[#1637]: https://github.com/munich-quantum-toolkit/core/pull/1637
[#1635]: https://github.com/munich-quantum-toolkit/core/pull/1635
[#1627]: https://github.com/munich-quantum-toolkit/core/pull/1627
[#1626]: https://github.com/munich-quantum-toolkit/core/pull/1626
[#1624]: https://github.com/munich-quantum-toolkit/core/pull/1624
[#1623]: https://github.com/munich-quantum-toolkit/core/pull/1623
[#1620]: https://github.com/munich-quantum-toolkit/core/pull/1620
[#1605]: https://github.com/munich-quantum-toolkit/core/pull/1605
[#1603]: https://github.com/munich-quantum-toolkit/core/pull/1603
[#1602]: https://github.com/munich-quantum-toolkit/core/pull/1602
[#1600]: https://github.com/munich-quantum-toolkit/core/pull/1600
[#1596]: https://github.com/munich-quantum-toolkit/core/pull/1596
[#1593]: https://github.com/munich-quantum-toolkit/core/pull/1593
[#1588]: https://github.com/munich-quantum-toolkit/core/pull/1588
[#1583]: https://github.com/munich-quantum-toolkit/core/pull/1583
[#1581]: https://github.com/munich-quantum-toolkit/core/pull/1581
[#1580]: https://github.com/munich-quantum-toolkit/core/pull/1580
[#1574]: https://github.com/munich-quantum-toolkit/core/pull/1574
[#1573]: https://github.com/munich-quantum-toolkit/core/pull/1573
[#1572]: https://github.com/munich-quantum-toolkit/core/pull/1572
[#1571]: https://github.com/munich-quantum-toolkit/core/pull/1571
[#1570]: https://github.com/munich-quantum-toolkit/core/pull/1570
[#1569]: https://github.com/munich-quantum-toolkit/core/pull/1569
[#1568]: https://github.com/munich-quantum-toolkit/core/pull/1568
[#1567]: https://github.com/munich-quantum-toolkit/core/pull/1567
[#1565]: https://github.com/munich-quantum-toolkit/core/pull/1565
[#1564]: https://github.com/munich-quantum-toolkit/core/pull/1564
[#1555]: https://github.com/munich-quantum-toolkit/core/pull/1555
[#1554]: https://github.com/munich-quantum-toolkit/core/pull/1554
[#1550]: https://github.com/munich-quantum-toolkit/core/pull/1550
[#1549]: https://github.com/munich-quantum-toolkit/core/pull/1549
[#1548]: https://github.com/munich-quantum-toolkit/core/pull/1548
[#1547]: https://github.com/munich-quantum-toolkit/core/pull/1547
[#1544]: https://github.com/munich-quantum-toolkit/core/pull/1544
[#1542]: https://github.com/munich-quantum-toolkit/core/pull/1542
[#1537]: https://github.com/munich-quantum-toolkit/core/pull/1537
[#1528]: https://github.com/munich-quantum-toolkit/core/pull/1528
[#1521]: https://github.com/munich-quantum-toolkit/core/pull/1521
[#1513]: https://github.com/munich-quantum-toolkit/core/pull/1513
[#1510]: https://github.com/munich-quantum-toolkit/core/pull/1510
[#1507]: https://github.com/munich-quantum-toolkit/core/pull/1507
[#1506]: https://github.com/munich-quantum-toolkit/core/pull/1506
[#1481]: https://github.com/munich-quantum-toolkit/core/pull/1481
[#1479]: https://github.com/munich-quantum-toolkit/core/pull/1479
[#1475]: https://github.com/munich-quantum-toolkit/core/pull/1475
[#1474]: https://github.com/munich-quantum-toolkit/core/pull/1474
[#1472]: https://github.com/munich-quantum-toolkit/core/pull/1472
[#1471]: https://github.com/munich-quantum-toolkit/core/pull/1471
[#1470]: https://github.com/munich-quantum-toolkit/core/pull/1470
[#1466]: https://github.com/munich-quantum-toolkit/core/pull/1466
[#1465]: https://github.com/munich-quantum-toolkit/core/pull/1465
[#1464]: https://github.com/munich-quantum-toolkit/core/pull/1464
[#1458]: https://github.com/munich-quantum-toolkit/core/pull/1458
[#1453]: https://github.com/munich-quantum-toolkit/core/pull/1453
[#1447]: https://github.com/munich-quantum-toolkit/core/pull/1447
[#1446]: https://github.com/munich-quantum-toolkit/core/pull/1446
[#1444]: https://github.com/munich-quantum-toolkit/core/pull/1444
[#1443]: https://github.com/munich-quantum-toolkit/core/pull/1443
[#1437]: https://github.com/munich-quantum-toolkit/core/pull/1437
[#1436]: https://github.com/munich-quantum-toolkit/core/pull/1436
[#1430]: https://github.com/munich-quantum-toolkit/core/pull/1430
[#1428]: https://github.com/munich-quantum-toolkit/core/pull/1428
[#1426]: https://github.com/munich-quantum-toolkit/core/pull/1426
[#1415]: https://github.com/munich-quantum-toolkit/core/pull/1415
[#1414]: https://github.com/munich-quantum-toolkit/core/pull/1414
[#1413]: https://github.com/munich-quantum-toolkit/core/pull/1413
[#1412]: https://github.com/munich-quantum-toolkit/core/pull/1412
[#1411]: https://github.com/munich-quantum-toolkit/core/pull/1411
[#1407]: https://github.com/munich-quantum-toolkit/core/pull/1407
[#1406]: https://github.com/munich-quantum-toolkit/core/pull/1406
[#1403]: https://github.com/munich-quantum-toolkit/core/pull/1403
[#1402]: https://github.com/munich-quantum-toolkit/core/pull/1402
[#1385]: https://github.com/munich-quantum-toolkit/core/pull/1385
[#1384]: https://github.com/munich-quantum-toolkit/core/pull/1384
[#1383]: https://github.com/munich-quantum-toolkit/core/pull/1383
[#1382]: https://github.com/munich-quantum-toolkit/core/pull/1382
[#1381]: https://github.com/munich-quantum-toolkit/core/pull/1381
[#1380]: https://github.com/munich-quantum-toolkit/core/pull/1380
[#1378]: https://github.com/munich-quantum-toolkit/core/pull/1378
[#1375]: https://github.com/munich-quantum-toolkit/core/pull/1375
[#1371]: https://github.com/munich-quantum-toolkit/core/pull/1371
[#1359]: https://github.com/munich-quantum-toolkit/core/pull/1359
[#1356]: https://github.com/munich-quantum-toolkit/core/pull/1356
[#1355]: https://github.com/munich-quantum-toolkit/core/pull/1355
[#1338]: https://github.com/munich-quantum-toolkit/core/pull/1338
[#1336]: https://github.com/munich-quantum-toolkit/core/pull/1336
[#1330]: https://github.com/munich-quantum-toolkit/core/pull/1330
[#1328]: https://github.com/munich-quantum-toolkit/core/pull/1328
[#1327]: https://github.com/munich-quantum-toolkit/core/pull/1327
[#1310]: https://github.com/munich-quantum-toolkit/core/pull/1310
[#1301]: https://github.com/munich-quantum-toolkit/core/pull/1301
[#1300]: https://github.com/munich-quantum-toolkit/core/pull/1300
[#1299]: https://github.com/munich-quantum-toolkit/core/pull/1299
[#1294]: https://github.com/munich-quantum-toolkit/core/pull/1294
[#1293]: https://github.com/munich-quantum-toolkit/core/pull/1293
[#1287]: https://github.com/munich-quantum-toolkit/core/pull/1287
[#1283]: https://github.com/munich-quantum-toolkit/core/pull/1283
[#1279]: https://github.com/munich-quantum-toolkit/core/pull/1279
[#1276]: https://github.com/munich-quantum-toolkit/core/pull/1276
[#1271]: https://github.com/munich-quantum-toolkit/core/pull/1271
[#1269]: https://github.com/munich-quantum-toolkit/core/pull/1269
[#1264]: https://github.com/munich-quantum-toolkit/core/pull/1264
[#1263]: https://github.com/munich-quantum-toolkit/core/pull/1263
[#1247]: https://github.com/munich-quantum-toolkit/core/pull/1247
[#1246]: https://github.com/munich-quantum-toolkit/core/pull/1246
[#1243]: https://github.com/munich-quantum-toolkit/core/pull/1243
[#1237]: https://github.com/munich-quantum-toolkit/core/pull/1237
[#1236]: https://github.com/munich-quantum-toolkit/core/pull/1236
[#1235]: https://github.com/munich-quantum-toolkit/core/pull/1235
[#1232]: https://github.com/munich-quantum-toolkit/core/pull/1232
[#1224]: https://github.com/munich-quantum-toolkit/core/pull/1224
[#1223]: https://github.com/munich-quantum-toolkit/core/pull/1223
[#1211]: https://github.com/munich-quantum-toolkit/core/pull/1211
[#1210]: https://github.com/munich-quantum-toolkit/core/pull/1210
[#1209]: https://github.com/munich-quantum-toolkit/core/pull/1209
[#1207]: https://github.com/munich-quantum-toolkit/core/pull/1207
[#1186]: https://github.com/munich-quantum-toolkit/core/pull/1186
[#1181]: https://github.com/munich-quantum-toolkit/core/pull/1181
[#1180]: https://github.com/munich-quantum-toolkit/core/pull/1180
[#1164]: https://github.com/munich-quantum-toolkit/core/pull/1164
[#1157]: https://github.com/munich-quantum-toolkit/core/pull/1157
[#1151]: https://github.com/munich-quantum-toolkit/core/pull/1151
[#1150]: https://github.com/munich-quantum-toolkit/core/pull/1150
[#1148]: https://github.com/munich-quantum-toolkit/core/pull/1148
[#1147]: https://github.com/munich-quantum-toolkit/core/pull/1147
[#1140]: https://github.com/munich-quantum-toolkit/core/pull/1140
[#1139]: https://github.com/munich-quantum-toolkit/core/pull/1139
[#1117]: https://github.com/munich-quantum-toolkit/core/pull/1117
[#1116]: https://github.com/munich-quantum-toolkit/core/pull/1116
[#1108]: https://github.com/munich-quantum-toolkit/core/pull/1108
[#1106]: https://github.com/munich-quantum-toolkit/core/pull/1106
[#1100]: https://github.com/munich-quantum-toolkit/core/pull/1100
[#1099]: https://github.com/munich-quantum-toolkit/core/pull/1099
[#1098]: https://github.com/munich-quantum-toolkit/core/pull/1098
[#1091]: https://github.com/munich-quantum-toolkit/core/pull/1091
[#1089]: https://github.com/munich-quantum-toolkit/core/pull/1089
[#1088]: https://github.com/munich-quantum-toolkit/core/pull/1088
[#1076]: https://github.com/munich-quantum-toolkit/core/pull/1076
[#1075]: https://github.com/munich-quantum-toolkit/core/pull/1075
[#1071]: https://github.com/munich-quantum-toolkit/core/pull/1071
[#1047]: https://github.com/munich-quantum-toolkit/core/pull/1047
[#1042]: https://github.com/munich-quantum-toolkit/core/pull/1042
[#1020]: https://github.com/munich-quantum-toolkit/core/pull/1020
[#1019]: https://github.com/munich-quantum-toolkit/core/pull/1019
[#1010]: https://github.com/munich-quantum-toolkit/core/pull/1010
[#1001]: https://github.com/munich-quantum-toolkit/core/pull/1001
[#996]: https://github.com/munich-quantum-toolkit/core/pull/996
[#984]: https://github.com/munich-quantum-toolkit/core/pull/984
[#982]: https://github.com/munich-quantum-toolkit/core/pull/982
[#975]: https://github.com/munich-quantum-toolkit/core/pull/975
[#973]: https://github.com/munich-quantum-toolkit/core/pull/973
[#964]: https://github.com/munich-quantum-toolkit/core/pull/964
[#959]: https://github.com/munich-quantum-toolkit/core/pull/959
[#934]: https://github.com/munich-quantum-toolkit/core/pull/934
[#933]: https://github.com/munich-quantum-toolkit/core/pull/933
[#932]: https://github.com/munich-quantum-toolkit/core/pull/932
[#931]: https://github.com/munich-quantum-toolkit/core/pull/931
[#930]: https://github.com/munich-quantum-toolkit/core/pull/930
[#926]: https://github.com/munich-quantum-toolkit/core/pull/926
[#921]: https://github.com/munich-quantum-toolkit/core/pull/921
[#913]: https://github.com/munich-quantum-toolkit/core/pull/913
[#912]: https://github.com/munich-quantum-toolkit/core/pull/912
[#911]: https://github.com/munich-quantum-toolkit/core/pull/911
[#908]: https://github.com/munich-quantum-toolkit/core/pull/908
[#900]: https://github.com/munich-quantum-toolkit/core/pull/900
[#897]: https://github.com/munich-quantum-toolkit/core/pull/897
[#895]: https://github.com/munich-quantum-toolkit/core/pull/895
[#893]: https://github.com/munich-quantum-toolkit/core/pull/893
[#892]: https://github.com/munich-quantum-toolkit/core/pull/892
[#886]: https://github.com/munich-quantum-toolkit/core/pull/886
[#885]: https://github.com/munich-quantum-toolkit/core/pull/885
[#883]: https://github.com/munich-quantum-toolkit/core/pull/883
[#882]: https://github.com/munich-quantum-toolkit/core/pull/882
[#879]: https://github.com/munich-quantum-toolkit/core/pull/879
[#878]: https://github.com/munich-quantum-toolkit/core/pull/878
[#877]: https://github.com/munich-quantum-toolkit/core/pull/877
[#866]: https://github.com/munich-quantum-toolkit/core/pull/866
[#860]: https://github.com/munich-quantum-toolkit/core/pull/860
[#859]: https://github.com/munich-quantum-toolkit/core/pull/859
[#858]: https://github.com/munich-quantum-toolkit/core/pull/858
[#849]: https://github.com/munich-quantum-toolkit/core/pull/849
[#847]: https://github.com/munich-quantum-toolkit/core/pull/847
[#846]: https://github.com/munich-quantum-toolkit/core/pull/846
[#842]: https://github.com/munich-quantum-toolkit/core/pull/842
[#839]: https://github.com/munich-quantum-toolkit/core/pull/839
[#838]: https://github.com/munich-quantum-toolkit/core/pull/838
[#832]: https://github.com/munich-quantum-toolkit/core/pull/832
[#831]: https://github.com/munich-quantum-toolkit/core/pull/831
[#822]: https://github.com/munich-quantum-toolkit/core/pull/822
[#817]: https://github.com/munich-quantum-toolkit/core/pull/817
[#810]: https://github.com/munich-quantum-toolkit/core/pull/810
[#807]: https://github.com/munich-quantum-toolkit/core/pull/807
[#802]: https://github.com/munich-quantum-toolkit/core/pull/802
[#798]: https://github.com/munich-quantum-toolkit/core/pull/798
[#789]: https://github.com/munich-quantum-toolkit/core/pull/789
[#763]: https://github.com/munich-quantum-toolkit/core/pull/763
[#762]: https://github.com/munich-quantum-toolkit/core/pull/762
[#758]: https://github.com/munich-quantum-toolkit/core/pull/758
[#741]: https://github.com/munich-quantum-toolkit/core/pull/741
[#724]: https://github.com/munich-quantum-toolkit/core/pull/724
[#662]: https://github.com/munich-quantum-toolkit/core/pull/662
[#543]: https://github.com/munich-quantum-toolkit/core/pull/543
[**@a9b7e70**]: https://github.com/munich-quantum-toolkit/core/pull/798/commits/a9b7e70aaeb532fe8e1e31a7decca86d81eb523f

<!-- Contributor -->

[**@burgholzer**]: https://github.com/burgholzer
[**@ystade**]: https://github.com/ystade
[**@DRovara**]: https://github.com/DRovara
[**@flowerthrower**]: https://github.com/flowerthrower
[**@BertiFlorea**]: https://github.com/BertiFlorea
[**@M-J-Hochreiter**]: https://github.com/M-J-Hochreiter
[**@rotmanjanez**]: https://github.com/rotmanjanez
[**@pehamTom**]: https://github.com/pehamTom
[**@MatthiasReumann**]: https://github.com/MatthiasReumann
[**@denialhaag**]: https://github.com/denialhaag
[**@q-inho**]: https://github.com/q-inho
[**@li-mingbao**]: https://github.com/li-mingbao
[**@lavanya-m-k**]: https://github.com/lavanya-m-k
[**@taminob**]: https://github.com/taminob
[**@lsschmid**]: https://github.com/lsschmid
[**@marcelwa**]: https://github.com/marcelwa
[**@lirem101**]: https://github.com/lirem101
[**@Ectras**]: https://github.com/Ectras
[**@simon1hofmann**]: https://github.com/simon1hofmann
[**@keefehuang**]: https://github.com/keefehuang
[**@J4MMlE**]: https://github.com/J4MMlE
[**@rturrado**]: https://github.com/rturrado
[**@akshaysoftware**]: https://github.com/akshaysoftware
[**@jannikpflieger**]: https://github.com/jannikpflieger

<!-- General links -->

[Keep a Changelog]: https://keepachangelog.com/en/1.1.0/
[Common Changelog]: https://common-changelog.org
[QDMI-on-IQM]: https://github.com/iqm-finland/QDMI-on-IQM
[Semantic Versioning]: https://semver.org/spec/v2.0.0.html
[munich-quantum-toolkit]: https://github.com/munich-quantum-toolkit
[PEP 794]: https://peps.python.org/pep-0794/
[PEP 639]: https://peps.python.org/pep-0639/
[PEP 735]: https://peps.python.org/pep-0735/
[CMake presets]: https://cmake.org/cmake/help/latest/manual/cmake-presets.7.html
[munich-quantum-toolkit/workflows]: https://github.com/munich-quantum-toolkit/workflows
[MQT QMAP]: https://github.com/munich-quantum-toolkit/qmap
[MQT QCEC]: https://github.com/munich-quantum-toolkit/qcec
[MQSC Orchestrator]: https://github.com/munich-quantum-software/orchestrator
