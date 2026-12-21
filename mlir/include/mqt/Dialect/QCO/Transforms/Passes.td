// Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
// Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
// All rights reserved.
//
// SPDX-License-Identifier: MIT
//
// Licensed under the MIT License

#ifndef MLIR_DIALECT_QCO_TRANSFORMS_PASSES_TD
#define MLIR_DIALECT_QCO_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

class TargetAwareQCOOptimization<string argument>
    : Pass<argument, "mlir::ModuleOp"> {
  list<Option> targetOptions = [Option<"useTarget", "use-target", "bool",
                                       "false",
                                       "Use the attached target environment; "
                                       "fail if it is missing or invalid.">];
  let options = targetOptions;
}

def CombineControlledGates
    : TargetAwareQCOOptimization<"combine-controlled-gates"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary =
      "Simplify reset controls and combine gates along the same wires";
  let description = [{
    Reset propagation and Toffoli reduction look through identity gates
    and exact zero-angle P, RX, RY, RZ, RXX, RYY, RZX and RZZ operations.
    Outside gate bodies, the pass removes these identities to expose
    adjacent controls. Adjacent fixed single-qubit inverses or rotations
    of the same kind with exactly opposite literal angles also cancel
    on the same ordered wires between controlled operations.

    Tracks known Pauli eigenstates along scalar wires after explicit resets.
    A zero control disables the body. The pass removes it only if its
    classical computations can be discarded. A one control can be removed
    from any controlled body. The pass follows newly exposed gates and
    keeps known bits and correlations on wires used as controls.

    A CX into a known zero or one establishes equal or opposite bits on the
    two wires, even when the control is in superposition. If both wires
    control a later operation, one equal control suffices and opposite
    controls disable the body. A CX between equal or opposite bits recovers
    a known zero or one on the target. Diagonal single-qubit gates preserve
    the relation, X and Y invert it, and SWAP moves it between wires.
    Barriers and unsupported operations stop propagation on affected wires.

    The pass cancels X pairs across controlled flips on the same target
    and single-qubit rotations about X. In blocks with resets it also
    considers CX pairs before decomposition.

    Cancels matching multi-controlled Paulis when the intervening operations
    preserve Z on the controls and the Pauli axis on the target. Control order
    can differ. Before routing, an intervening gate that uses a control on
    another edge can stop cancellation to preserve the fanout for placement.
    These rewrites run within a block before combining bodies and
    require uniform operation support when a target is specified.

    Removes a shared control from Toffolis in a function block when
    the resulting CX gates preserve all wire values and phases for
    control zero. The control can appear in either position. If the
    other controlled operations only apply phases on unchanged values,
    the pass can delete the Toffolis entirely.

    The pass follows up to 128 operations on the affected wires, tracks
    XORs through CX gates and compares phases on the resulting parities.
    It expresses controlled phases, controlled RZ and RZZ in terms of these
    parities. It combines constant angles when the sum is exact and compares
    quarter turns by tracking the phase on each bit and sign on each pair.
    A wire whose values agree can leave the network while the proof
    continues on the remaining wires. When the proof still needs the bit,
    it can follow a change of basis around a gate disabled by the shared
    control. H, SX, SXdg, RX and RY can restore the bit if the intervening
    phases align their rotation axes. Other targets can stay controlled,
    as in a controlled swap. When separate reductions of explicit Toffolis
    produce CX(a,b) CX(b,c) CX(a,b) across their boundary, the pass
    adds a and b directly to c with two CX gates.
    The pass recognizes explicit Toffolis and the six-CX decomposition
    with H, T and Tdg gates. Target compilation preserves native Toffolis
    even when only specific triples of sites support them. Before routing,
    the pass can leave a pair with an idle target in a Toffoli chain
    for joint decomposition after placement.

    Combines `qco.ctrl` operations in the same block when every control and
    target result is the corresponding input of the next operation. The
    control/target partition must match. Linear qubit values make intervening
    operations independent of these wires. The combined body is placed at the
    second operation, retaining dominance of captured parameters. Bodies stay
    within their block; the pass does not combine across loop iterations.

    If each body contains just one fixed single-qubit gate and the gates
    are inverses, the controls cancel. When removing an identity creates
    a choice of groupings, target compilation can compare the original
    runs with one regrouped circuit after routing and native synthesis.
    If either cancellation leaves the same fixed gate, the existing
    run takes precedence. Both groupings use the same rotation plans
    when available. The compiler ranks both groupings by two-qubit count,
    two-qubit depth, total depth and total gate count, in that order.
    Target pipelines preserve native control groups and their bodies, including
    fixed-parameter operations. They retain native controlled U fusion,
    then unroll surviving composites before routing and native synthesis.
    Keeping this pass separate prevents canonicalization from recreating
    composite target operations. Set `use-target=true` to use the attached
    `mqt.target_env`. The default ignores target metadata.
  }];
}

def ResynthesizeClifford : TargetAwareQCOOptimization<"resynthesize-clifford"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "mlir::arith::ArithDialect"];
  let summary = "Reduce multi-qubit Clifford blocks on scalar QCO wires";
  let description = [{
    Reduce Clifford blocks and sparse constant Pauli rotations inside each
    SSA block. Preserve wire order and phase, including in modifier bodies.
    After QCO cleanup, save entanglers without increasing two-qubit depth.
    With `use-target`, honor the prepared phase policy and allow placement
    of dense whole circuits on uniform CX or CZ graphs before routing.
    In a prepared straight-line circuit with uniform operation support, a
    terminal Clifford block can include an output permutation. If the inverse
    X and Z images of each output anticommute on a unique input, factor out
    the permutation and synthesize the remaining interactions. Non-Clifford
    rotations inside the block prevent recovery. Local rotations may follow
    the last interaction.
    The same circuit restrictions apply as for decomposed SWAP recovery
    in `elide-permutations`.
  }];
}

def ResynthesizeCNOTPhase : Pass<"resynthesize-cnot-phase", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary = "Reduce CNOT counts by resynthesizing parity networks";
  let description = [{
    Optimizes scalar regions containing CNOT (`qco.ctrl` with one control and
    a single `qco.x` body) and `rz`, `p`, `z`, `s`, `sdg`, `t`, and `tdg` gates.
    All phase parameters, including symbolic values, are retained unchanged.
    Each phase gate acts on the same input parity as before, preserving the
    complete unitary, including global phase, without angle arithmetic.

    Implements GraySynth from Amy, Azimzadeh, and Mosca,
    [On the CNOT-Complexity of CNOT-Phase Circuits](https://arxiv.org/abs/1712.01859),
    followed by Gaussian elimination to restore the final linear map. A
    candidate is independently replayed and installed only if it uses strictly
    fewer CNOTs. The number of phase gates stays unchanged. This is an
    all-to-all optimization. Run it before placement and routing.

    The default QCO pipeline sets `preserve-depth=true`. In this mode only
    the straight-line entry block on allocated wires is considered. The
    original is kept if wire depth would increase or cannot be determined.
    Explicit invocation without this option optimizes nested blocks as well
    and may increase depth. The default target compiler compares alternatives
    after native synthesis, including the cost of routing on device targets.

    Other gates touching a region's wires, tensor wire transfers, operations
    with effects, and region operations end a block. Disjoint operations
    without effects or regions may be crossed. Nested blocks are optimized
    independently, including modifier bodies. Run QCO cleanup first to expose
    scalar wires in tensor-backed programs. Unsupported operations are retained.
    Input that violates QCO's single-use wire contract is rejected.

    Blocks are split at the qubit and gate limits. Synthesis stops as soon as
    its CNOT budget cannot beat the original block. Parities use one 64-bit
    word; `max-qubits` must be between 1 and 64 and `max-gates` must be positive.
  }];
  let options =
      [Option<"maxQubits", "max-qubits", "unsigned", "64",
              "Maximum number of qubits per block (1 to 64).">,
       Option<"maxGates", "max-gates", "unsigned", "512",
              "Maximum number of supported gates per block.">,
       Option<
           "preserveDepth", "preserve-depth", "bool", "false",
           "Require nonincreasing wire depth in a straight-line entry block.">];
}

def MergeSingleQubitRotationGates
    : Pass<"merge-single-qubit-rotation-gates", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::math::MathDialect"];
  let summary =
      "Merge adjacent single-qubit gates and rotations across controlled gates";
  let description = [{
    Tries to merge each maximal run of at least two supported gates on the
    same qubit into a single U gate. These runs take precedence over merging across
    controlled gates. Adjacent runs support `rx`, `ry`, `rz`, `p`, `r`, `u2`, `u`, `x`, `y`,
    `z`, `h`, `s`, `sdg`, `t`, `tdg`, `sx`, `sxdg`, and `id`.

    Isolated rotations about the same axis can merge across one or more
    controlled gates on the same wire within a block. Angles can include
    runtime parameters. The Z-axis family includes `rz`, `p`, `z`, `s`, `sdg`,
    `t`, and `tdg` in any combination.

    On any control wire, the Z-axis family commutes with the entire
    controlled operation. On a target wire, the body must apply a single
    gate to that qubit. RX can cross `x`, `sx`, `sxdg`, or `rx`. RY can cross
    `y` or `ry`. The Z-axis family can cross any gate in that family.

    In `qco.pow` bodies and their transitive callees, only adjacent gates
    merge. Rounding can change the principal value of a fractional power.

    Constant runs use matrix composition and Euler synthesis, including
    constant subsequences in a symbolic run. Identity runs need no gate.
    Adjacent RX, RY, RZ, P or R gates of the same kind and axis can combine
    by adding angles or cancelling opposite terms. After counting repeated
    terms, adjacent fusion groups up to four distinct terms per sum to limit
    the cost of substituting independent parameters.

    For named inputs and gate arguments, the pass uses direct identities
    such as H RZ(a) H = RX(a) and P(a) RY(b) P(c) = U(b,c,a). It keeps
    symbolic RZ rotations separate if more than two could contribute to
    a block's global phase. The U basis of `fuse-single-qubit-unitary-runs`
    prioritizes gate count. Entry functions with only positional runtime
    angles can also use quaternion composition for general mixed runs.

    Before symbolic angle arithmetic, each evaluated gate operand is normalized
    modulo $4\pi$, preserving its full unitary under control. Constants fold
    immediately; symbolic operands use $4\arctan(\tan(\theta/4))$, which remains
    bindable after Qiskit and jeff export. This bounds each gate operand to
    $[-2\pi, 2\pi]$ without restricting shared scalar inputs or expressions.

    A `gphase` correction preserves exact matrix equality, including inside
    controlled bodies. The pass combines, normalizes, and removes trivial
    corrections in their respective scopes. Euler angles are not unique;
    their particular representative is not part of the pass contract.
  }];
}

def FuseSingleQubitUnitaryRuns
    : TargetAwareQCOOptimization<"fuse-single-qubit-unitary-runs"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::math::MathDialect",
                           "::mlir::qtensor::QTensorDialect"];
  let summary = "Fuse single-qubit unitary runs using Euler resynthesis";
  let description = [{
    Matches maximal runs of consecutive single-qubit unitary operations on the
    same qubit wire (anchored at each run head), composes their constant unitary
    matrices, and replaces a run with an equivalent sequence of basis gates when
    beneficial: when the run contains a gate outside the target `basis`, or when
    Euler resynthesis would shorten it (`synthesizeUnitary1QEuler`). Runs that are
    already in the target `basis` and no shorter than the canonical synthesis
    length are left unchanged.

    The emitted basis is controlled via the `basis` option (e.g. `zyz`, `zsxx`).
    The `gpi` option uses equatorial rotations `R(π, φ)` and `R(π/2, φ)`
    with unrestricted axis angle `φ` in radians. Native GPi/GPi2 export
    accounts for the GPi global-phase difference; see
    [native single-qubit gates](target_compilation.md#native-single-qubit-gates).
    A `gphase` correction is inserted when needed so the rewritten sequence
    matches the composed matrix exactly (not only up to global phase).

    The pass also composes supported named gates with dynamic `f64` parameters
    and emits conservative runtime sequences in the requested basis. Dynamic
    `pow` and arbitrary dynamic unitaries remain unchanged.

    Symbolic ZXZ/ZYZ chains reuse their angles directly in the `u`, `zyz`,
    `zxz`, and `zsxx` bases; XZX/XYX chains do so in `xzx`, `xyx`, and `r`.
    Either outer rotation may be absent. Gate operands are normalized modulo
    $4\pi$ before angle arithmetic, as in `merge-single-qubit-rotation-gates`.
    H/RZ pairs in either order use direct angles in every basis, requiring at
    most three gates (one in the `u` basis).
    These conversions need no quaternion extraction or conditional expressions.
    For named inputs and gate arguments, the pass lowers remaining gates
    separately in the requested basis. This can produce more gates than
    binding the parameters before fusion. Without a target, entry functions
    with only positional runtime angles can use quaternion composition.

    With `use-target=true`, select the attached target's synthesis basis instead
    of `basis` and preserve its supported operations. A target without a usable
    synthesis basis leaves the input unchanged.
  }];
  let options = targetOptions#[Option<
      "basis", "basis", "std::string", "\"zyz\"",
      "Target Euler basis (zyz, zxz, xzx, xyx, u, zsxx, r, gpi).">];
}

def FuseTwoQubitGates : TargetAwareQCOOptimization<"fuse-two-qubit-gates"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "mlir::arith::ArithDialect"];
  let summary = "Fuse constant two-qubit runs before placement";
  let description = [{
    Resynthesize constant two-qubit runs, including interleaved single-qubit
    gates, when both the number of two-qubit operations in the IR and the
    estimated native two-qubit count decrease. Barriers, non-unitary operations
    and unavailable matrices end a run. A failed decomposition leaves the run
    unchanged.

    The default uses U and CZ gates independently of target metadata. Set
    `use-target=true` to select the attached target's synthesis basis and
    preserve its supported operations. A target without a usable two-qubit
    synthesis basis leaves the input unchanged. This pass does not assign
    physical sites; use `target-native-synthesis` for placed circuits.
  }];
}

//===----------------------------------------------------------------------===//

def QuantumLoopUnroll
    : InterfacePass<"quantum-loop-unroll", "FunctionOpInterface"> {
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::qco::QCODialect",
                           "mlir::scf::SCFDialect"];
  let summary = "Unroll bounded loops carrying quantum state";
  let description = [{
    Unroll `scf.for` loops that carry qubits or qubit tensors. Full unrolling
    folds between rounds to expose nested literal bounds and limits cloning
    to one billion body operations per function. Partial unrolling requires
    literal bounds and step. If a loop remains, the scaled step must fit its
    induction type, which can have up to 64 bits for signed comparisons or
    63 bits for unsigned comparisons.
  }];
  let options = [Option<
      "unrollFactor", "unroll-factor", "int64_t", "-1",
      "Use -1 for full unrolling, 0 or 1 to leave loops "
      "unchanged, or a larger factor for partial unrolling.">];
}

//===----------------------------------------------------------------------===//
// Payload legalization passes
//===----------------------------------------------------------------------===//

class PayloadControlFlowPass<string argument>
    : Pass<argument, "mlir::ModuleOp"> {
  let options =
      [Option<"payloadSpec", "payload-spec", "std::string", "\"\"",
              "Explicit #mqt.payload_spec; defaults to mqt.target_env.">,
       Option<"maxOperations", "max-operations", "uint64_t", "1'000'000'000",
              "Maximum number of cloned body operations.">];
}

def UnrollLoopsForPayload : PayloadControlFlowPass<"unroll-loops-for-payload"> {
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::mqt::MQTDialect",
                           "mlir::qtensor::QTensorDialect",
                           "mlir::scf::SCFDialect"];
  let summary =
      "Unroll static loops required by the payload or qubit placement";
  let description = [{
    Uses an explicit `payload-spec` attribute when set, otherwise reads
    `mqt.target_env`. Explicit payloads do not require hardware metadata. Fully unrolls
    static `scf.for` operations that its counted-iteration capability does not
    cover. When the payload does not support a `scf.while`, recovers `scf.for`
    from loops with a signed strict upper bound, constant bounds, and a positive
    constant step whose counter cannot overflow. The condition region must only
    compare the counter and forward iteration arguments in order. For static
    qubit placement, a tensor loop may also test a continuation flag. Unrolling
    then guards each later iteration so a break skips all remaining effects.
    Local classical memory is promoted and static branches fold between
    expansion rounds, exposing constant accesses and nested loop bounds.
    In target-environment mode, Adaptive QIR can retain tensor indices on an
    all-to-all target when its native operations work at every placement.
    Site-restricted extras are also allowed when a synthesis basis covers
    unknown sites and any advertised measurement or reset does too. Other
    targets require fixed indices and specialize tensor-carrying loops. Scalar loops
    remain when supported by the payload. Run QCO cleanup first to move
    complete constant-slot tensor accesses outside structured control flow.
    Constant inner sweeps can become scalar-qubit loops after tensor cleanup,
    preserving enclosing loops. This analysis stays within nested loop chains.
    The `max-operations` option limits cloned body operations to one billion by default.
    Run constant propagation and QCO cleanup again after this pass, then
    `legalize-qco-control-flow` to check the remaining branches and loops.
    After folding static branches, the pass checks that all SCF loops carry
    linear QCO state through iteration arguments instead of capturing it.
  }];
}

def LegalizeControlFlow : PayloadControlFlowPass<"legalize-qco-control-flow"> {
  let dependentDialects = ["mlir::mqt::MQTDialect", "mlir::qco::QCODialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];
  let summary = "Legalize QCO and SCF control flow for the selected payload";
  let description = [{
    Uses an explicit `payload-spec` attribute when set, otherwise reads
    `mqt.target_env`. Explicit payloads do not require hardware metadata. The pass
    retains covered QCO and SCF branches and loops, lowers unsupported index switches to nested
    forward branches when possible, and rejects residual structural control
    flow that the payload does not support.
    On devices that require register equality, a switch that carries only
    qubits can use mutually exclusive tests at a single nesting level.
    Shared case bodies count against the same `max-operations` cloning
    limit as loop bodies in `unroll-loops-for-payload`, applied per pass.
    Nested switch expansion checks the selected forward-branching depth
    limit and bounds the resulting total control-flow nesting depth at 256.
    This compiler safety limit does not restrict retained native switches.
    Run this pass after `unroll-loops-for-payload`, constant propagation, and
    QCO cleanup so newly constant control flow can fold before legality checks.
    Before conversion, the pass checks that all SCF loops carry linear QCO
    state through iteration arguments instead of capturing it.
  }];
}

//===----------------------------------------------------------------------===//
// Transpilation Passes
//===----------------------------------------------------------------------===//

def ElidePermutations : Pass<"elide-permutations", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "mlir::qtensor::QTensorDialect",
                           "mlir::arith::ArithDialect"];
  let summary = "Elide virtual SWAPs before placement";
  let description = [{
    Tracks wire permutations through QCO and structured control flow, removing
    unconditional SWAPs and retargeting later operations. Materializes
    permutations where resource identity or region interfaces require them.
    Fixed physical qubits, modifier bodies, regions that capture quantum values,
    and unstructured function bodies retain their wiring. Dynamic tensor
    accesses reconcile pending permutations on that tensor. At terminal
    readout, tagged tensor registers can share an output permutation. Their
    disposal follows the last access to the underlying qubits.

    Programs without source labels keep their physical output order:
    permutations are reconciled before measurements and function exits.
    Programs prepared by `mqt-target-prepare` instead keep terminal output
    permutations virtual through final observations and disposal. The pass
    composes them into the `routing` of the circuit-wire `mqt.layout`, the form
    an imported Qiskit `final_layout` takes. Placement composes that layout
    into the published qubit layout.

    Both modes recognize three alternating CX gates as a SWAP. The middle CX
    can reverse direction through Hadamards on both wires. Recovery requires
    a prepared, straight-line entry circuit without helper functions, delays
    or fixed qubits. On explicit graphs, recovery skips circuits mixing
    scalar allocations and tensor accesses.

    With `terminal-only`, the pass only elides SWAPs in the straight-line
    suffix of the entry block after its last interaction, reset, region or
    opaque quantum boundary. Intermediate measurements and disposal also end
    the suffix. Single-qubit gates and barriers may follow those SWAPs.
    Earlier SWAPs remain, so a program already routed for a sparse topology
    keeps its local interactions. This mode requires source labels from
    `mqt-target-prepare`.

    On explicit graphs, target compilation can compare both modes. Only
    terminal mode supports nonuniform gates. CZ works in either operand
    order. Every site must support terminal readout and support or allow
    synthesis of the trailing single-qubit gates.

    Run after inlining and cleanup, before fusion and placement.
  }];
  let options = [Option<"terminalOnly", "terminal-only", "bool",
                        /*default=*/"false",
                        "Only record the terminal SWAPs of the entry block.">];
}

def PlacementPass : Pass<"place-qubits", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "mlir::qtensor::QTensorDialect"];
  let summary = "Assign physical sites without routing";
  let description = [{
    Assign dynamically allocated qubits to sites of the attached target in
    deterministic order. Already placed programs remain unchanged. This does
    not enforce adjacency; use `place-and-route` for sparse topologies.

    Input qubit labels prepared by `mqt-target-prepare` produce layout metadata,
    including any output permutation recorded by `elide-permutations`. Supported tensor and control-flow forms follow the
    placement requirements of target compilation.
  }];
}

def MappingPass : Pass<"place-and-route", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary = "Place and route a program for an explicit target topology";
  let description = [{
    This pass maps top-level scalar and tensor-backed dynamically allocated
    qubits in a quantum program to the static sites of a `CompilerTarget`. It
    requires an explicit undirected coupling topology: arbitrary one-qubit
    operations pass through, and every two-qubit operation is routed to
    adjacent target vertices. Higher-arity unitaries must be decomposed before
    mapping. Target-defined site identifiers are retained in the resulting
    `qco.static` operations.

    The entry function and supported structured-control-flow regions must each
    contain one block. Calls that carry qubits must be inlined before mapping.
    Classical side effects must use CBit operations, MemRef operations, or
    `bufferization.materialize_in_destination` with
    value-associated memory effects. The pass preserves their source order
    across potentially aliased handles and includes their measurement feedback
    in routing dependencies. Opaque calls and other memory effects must be
    lowered before mapping. Tensor allocations must follow a flat
    extract/insert/deallocate chain without tensor control flow.

    Measurements advance during routing when their results or qubit successors
    are needed by subsequent quantum work. This dependency analysis includes
    nested captures and ordered classical memory effects. Other measurements
    remain terminal. Placement preserves the logical classification while
    inserting SWAPs and threading physical workspace through regions.

    First, the pass assigns each allocated program qubit to a device site.
    This initial assignment is called the initial layout. The layout covers the
    complete target. The pass materializes all target sites as routing workspace
    and carries them through structured control flow. Cleanup after mapping
    removes unused sites. The pass traverses the circuit
    and inserts `qco.swap` operations to ensure that all two-qubit operations
    are executable on the target architecture, a process known as routing.

    The mapper records operations on each program wire in block order.
    Region arguments inherit the program qubits of their corresponding
    inputs, even when the region uses a subset of wires in a different order.
    Layout trials and final SWAP insertion advance through the same records.
    A barrier waits for all its wires. After each search the mapper retries
    the blocked pairs and retains unmatched arrivals. Lookahead uses a copy
    of this frontier in physical site order.
    Both traversal directions stop at control-flow operations that carry
    qubits, including on topology-only targets. Child blocks start from
    the entry layout, branches converge, and loop bodies restore their entry
    layout. For `scf.while`, the before-region exit places the after region
    and loop results; the after region restores the loop-entry layout.

    The A* search finds a sequence of `SWAP` operations that makes the
    leading two-qubit interaction executable. The remaining interactions in
    the window guide the heuristic; they need not be executable when the
    search finishes. The `nlookahead` parameter limits these additional
    interactions.

    The cost function of the A* search is defined as follows:

    - `f(n) = g(n) + h(n)`
    - `g(n) = alpha * cost(n)`
    - `h(n) = swapCost * sum(pow(lambda, i) * h(gate, p) for [i, gate] in enumerate(window))`

    Where:

    - `p` is the dynamic-to-static mapping associated with search node `n`.
    - `window` contains at most `1 + nlookahead` two-qubit operations in wire-frontier order.
    - `cost(n)` is the accumulated SWAP cost from the root to node `n`.
      Without native costs, each SWAP costs one.
    - `swapCost` is the uniform standalone SWAP cost, or one without native costs.
    - `dist(i, j)` returns the distance between the qubits `i` and `j` on the target's coupling graph.
    - `h(gate, p)` is `dist(p[gate.first], p[gate.second]) - 1`.

    When a native-cost estimate is available and standalone SWAP cost is uniform
    across target edges, refinement, scoring, and final routing measure both terms in native
    two-qubit gates. The first SWAP receives the signed adjustment
    `cost(prefix + SWAP) - cost(prefix) - cost(SWAP)` for the pending two-qubit
    run. Fusion can reduce this cost. Extending a cheaper prefix can also raise
    it. This adjustment is applied once. Later steps use standalone SWAP cost.
    Layout dominance compares accumulated cost, including the adjustment.
    Backward refinement prepends the SWAP to the already-routed suffix instead.
    Both directions compose matrices in circuit order. Each traversal starts
    with empty accounting state and reuses its numerical caches. Missing or
    nonuniform SWAP costs retain distance costs for all searches.
    This is heuristic search, not a guarantee of optimal native cost.

    The mapper can limit A* work for random starting layouts on a
    straight-line circuit with native costs. The target must have a site
    with at least three neighbors. The number of ordered pairs of distinct
    sites must exceed the node capacity of one search. These pairs count
    only the placements of the two qubits in the leading interaction.
    Spectator positions can distinguish additional layouts.

    Each traversal starts with A*. Once its searches have retained as many
    nodes in total as one full search can hold, the mapper can take a
    shortest path for subsequent pairs more than two hops apart. Each move
    must save a hop. The mapper ranks moves by the weighted distances in the
    remaining window and the first move's fusion cost. This requires nonzero
    lookahead, a decay factor between zero and one and enough memory for the
    path. Identity and graph-based starts and later strategies keep A*.

    Routing uses undirected target connectivity. Target-native synthesis realizes operations and inserted SWAPs in a supported operand direction.

    Each search limits retained nodes using `search-memory-limit`, an estimated
    byte budget for the nodes and their qubit layouts (256 MiB by default).
    At least the root node is retained; zero disables node expansion.
    Search states are identified by the positions of all program qubits,
    including idle spectators. Unused-site labels do not distinguish states.
    Candidates are discarded when those positions already have an equal or
    lower search cost. They skip heuristic evaluation and do not consume
    retained-node capacity.
    On a linear target, only the leading pair can pass other qubits during
    a search. The remaining qubits keep their relative order, so the two
    leading sites uniquely identify a state. The mapper can index these
    states directly with one 32-bit entry per ordered pair of sites. It
    uses the general layout map if the starting trials' combined tables
    would exceed one search budget. The node limit stays the same.
    The pass stops allocating nodes at the limit, checks the remaining queue,
    and, if no solution is queued, completes the route with SWAPs that reduce
    the leading pair's distance. This always makes progress on a connected
    target. Changing the budget can change the selected initial layout and
    final gate count or depth; more memory does not guarantee fewer gates.
    Queue, visited-map, allocator, and linear fallback workspace overhead are
    additional. Each concurrent trial reuses this bounded storage across its
    searches and releases it when the trial finishes. Final SWAP insertion uses
    separate storage after the trials finish. Target distance caches, wire
    layouts, and native-cost tracking use additional memory. Concurrent trials
    share two-qubit matrices and compute Weyl coordinates on demand.
    They can reuse gate costs when every routing edge has the same cost.
    For repeated traversals the mapper saves numeric single-qubit matrices
    with the wire records. Each trial tracks fusion in its own layout.

    The identity layout must cover all branches and loops to skip routing.
    Every retained body must be executable, even for a zero-trip loop.
    Positive static `scf.for` trip counts weight the interactions in each
    body, including nested loops.
    On explicit targets the mapper uses the pairs that support two-qubit
    operations, falling back to physical links without placement data.
    After trying the full interaction graph, the mapper can omit edges
    incident to wires with more partners than any site has neighbors. On
    bipartite targets it can also omit edges in triangles. Another attempt
    drops only the least frequent edges. Each subgraph must retain at least
    80% of the interaction weight. All attempts share a budget of 100,000
    wire assignments. Each assignment restricts neighboring wires to adjacent
    free sites. The search prioritizes forced assignments and wires with
    many constraints per remaining site. A separate budget bounds
    propagation beyond immediate neighbors. If the search runs out of
    assignments, the greedy layout can complete a partial embedding.
    A bipartite target cannot contain an odd cycle. If all program qubits
    form one odd cycle, the mapper can try a cycle with one fewer vertex
    and place the last wire next to it. This leaves one interaction at
    distance two.
    A complete embedding skips trials when scoring SWAPs or when only one
    distinct layout remains. When comparing layouts by native cost, the mapper
    scores a complete embedding in one forward traversal. On a target with
    uniform routing costs and no iSWAP synthesis basis, it can skip trials
    if each two-qubit run contains a single controlled gate, ECR, or Pauli
    rotation (RXX, RYY, RZZ, RZX). A run of controlled gates also qualifies
    if all share the same control and only diagonal single-qubit gates act
    on that control between them. Direct neighbours can cancel and join
    otherwise separate runs, so they require ranking. For a straight-line
    identity layout, an isolated pair with opposite controls can also skip
    ranking if it cannot cancel and adding a SWAP costs at least two
    entanglers. If the selected layout needs no SWAPs,
    only control flow that carries qubits needs a final routing traversal.
    When no complete embedding is available, the greedy layout places
    frequently interacting qubits near each other. Each branch and each
    loop body without a positive static trip count contributes once to
    the interaction weights.

    The `ntrials` option sets the number of starting layouts to generate.
    The pass tries the greedy layout when available, then identity if a slot
    remains, and fills the rest of the slots with seeded random layouts.
    A distinct embedding can replace the last random start. When no embedding
    fills that slot, the mapper tries up to four exchanges
    in the greedy layout. A budget of one million pair and neighbor visits
    limits the number of complete exchange sweeps.
    Each exchange reduces the sum of interaction frequencies times site
    distances and may move a qubit to an unused site. A distinct improved
    layout replaces the last distinct random start.
    It refines each distinct starting layout once. Each trial performs up to
    `niterations` rounds of forward and backward routing, stopping when
    a forward traversal needs no SWAPs or a round returns to its starting
    layout. If the entry block has no two-qubit gates and its only control
    flow is `scf.for`, a forward traversal suffices. Each loop restores its
    incoming layout.
    After either traversal a trial can stop if an earlier trial reached
    the same layout in the same direction with the same routing strategy
    in its first round. Both would refine the same layout, and the earlier
    trial wins ties. With zero rounds the starting layouts are compared
    directly.

    The last forward traversal can stop once its cost exceeds a score
    retained by the same trial or an earlier start. The mapper excludes
    gates that can still fuse and keeps ties for further refinement.

    The mapper records the SWAPs found by each search and replays the
    winning searches in traversal order across all regions. It reconciles
    branch layouts and restores loop layouts at the same boundaries.
    If several layouts were scored and the winner still needs SWAPs, the
    mapper can refine it for up to `niterations` rounds. It uses the same
    strategy in nested regions and counts each body once. This requires a
    native cost estimate, nonzero lookahead and search storage.

    The extra refinement prefers SWAPs that shorten the sum of distances
    between ready pairs. It breaks ties by the distance saved on later
    interactions. It considers all ready pairs and up to `nlookahead`
    later interactions, with at most one more interaction than there are
    program qubits. If no pair becomes adjacent within `nlookahead` SWAPs,
    the mapper discards the sequence and runs A* on the leading pair.

    If a later trial took the lead, the mapper also tries the full layer
    from the best earlier placement. Other refinements use a fixed window
    and a decay factor of 0.85 for longer lookahead. When the program is
    wider than the window, the mapper can try up to one interaction per
    program qubit from the same starting layout. A changed placement from
    the longer lookahead also gets a window refinement. Each search uses
    the same storage and round limits.

    For straight-line target compilation the mapper can also try one
    forward route from a compact placement. It orders the interaction
    and device graphs with Cuthill–McKee, breaking degree ties by index,
    and matches active wires to the first sites in the device order.

    On a line with uniform routing costs, the mapper can plan at least
    three layers of disjoint pairs together, including on devices with
    spare sites. The circuit must have no control flow and pair at least
    half the program qubits on average. The mapper tries up to four initial
    orders within the trial limit. It averages pair positions across
    neighboring layers, assigns adjacent sites and exchanges neighboring
    groups to reduce crossings. Odd-even transposition sort moves wires
    between layouts. The mapper skips this plan if the estimated storage
    exceeds the search budget or 32 MiB. The plan must improve the
    estimated two-qubit count or depth without increasing the other.
    When the plan wins, target compilation keeps the previous routes for
    native comparison unless the plan saves more than two SWAPs and more
    than their estimated two-qubit cost against the previous winner.

    All refinements rank routes by estimated native two-qubit count, then
    by estimated two-qubit depth. A route can use more SWAPs if fusion
    reduces its native cost.

    The default is two refinement rounds. The default trial count is the
    number of logical CPUs available to LLVM, with a minimum of eight.
    Disabling multithreading runs the same trials sequentially. Set both
    `ntrials` and `seed` for reproducible choices across machines.

    For a target with a usable native entangler basis, the pass scores candidate layouts with a read-only
    forward traversal of original gates and virtual SWAPs. The estimate shares
    native support, operand direction, and numerical decomposition with
    native synthesis. It composes constant runs on
    each physical pair, including intervening constant single-qubit gates, and
    preserves supported operations unless fusion reduces two-qubit count.
    Immediate inverse pairs do not break an earlier pending run. Other pair
    changes, symbolic gates, barriers, measurements, resets, and region boundaries
    end runs. Branch reconciliation and loop-restoration SWAPs are included.

    The pass ranks candidates by estimated native two-qubit count, then estimated
    qubit-dependency depth. Within a trial, the latest equally scoring layout
    wins. Across trials, the earliest equally scoring trial wins.
    Counts are static: loop bodies and branch arms contribute their operations
    without execution frequencies. Depth is the maximum within any block; it
    excludes classical scheduling and is not a runtime control-flow bound.
    General canonicalization and cleanup are not simulated, so the estimate can
    differ from final synthesis. Standalone mapping emits the winning route.
    The target compiler can also request distinct alternatives within the
    estimated cost of two SWAPs for comparison after native synthesis.

    If native scoring is unavailable, the candidate uses its forward traversal's
    SWAP count as a fallback. Candidates with an available native estimate rank
    before fallback candidates. Topology-only mapping remains supported; final
    target compilation diagnoses unsupported native operations. Scoring and final
    routing use the same traversal hooks and first-SWAP cost guidance.
  }];
  let options =
      [Option<"nlookahead", "nlookahead", "std::size_t", "20",
              "The number of lookahead steps.">,
       Option<"alpha", "alpha", "float", "1.0F",
              "The alpha cost factor. Must be finite and > 0.">,
       Option<"lambda", "lambda", "float", "0.5F",
              "The lambda factor in the cost function.">,
       Option<"niterations", "niterations", "std::size_t", "2",
              "The maximum number of forwards and backwards traversals to "
              "improve the initial layout. Must be >= 0.">,
       Option<
           "ntrials", "ntrials", "std::size_t",
           "std::max(8U, llvm::hardware_concurrency().compute_thread_count())",
           "The maximum number of starting layouts. Defaults to "
           "the available logical CPU count, with a minimum of 8. "
           "Must be > 0.">,
       Option<"seed", "seed", "std::size_t", "42",
              "A seed used for randomization.">,
       Option<"searchMemoryLimit", "search-memory-limit", "size_t",
              "256UL * 1024 * 1024",
              "Estimated node and layout bytes per search. "
              "Zero disables node expansion.">];
  let statistics = [Statistic<"numSwaps", "num-inserted-swaps",
                              "The number of inserted SWAPs">];
}

def TargetNativeSynthesis : Pass<"target-native-synthesis", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::math::MathDialect"];
  let summary = "Synthesize operations for the native target basis";
  let description = [{
    Use the target in `mqt.target_env` to lower single- and two-qubit gates.
    Native gates can be kept even if they are outside the synthesis basis.
    On a device, the order of the assigned sites matters. A symmetric gate
    can use the reverse placement without changing the order of its outputs.

    For a constant two-qubit run, compare the cost of resynthesizing the run
    with the cost of lowering each gate separately. Fuse only when the number
    of native two-qubit gates decreases. Runs can include single-qubit gates.
    Barriers, non-unitary operations and unavailable matrices end a run.
    Equal-cost runs and failed decompositions fall back to individual lowering.
    A runtime Pauli rotation can move past a constant run when conjugation
    turns its generator into a signed single-qubit Pauli.

    Runtime angles are supported for parameterized single-qubit gates, Pauli
    rotations (`rxx`, `ryy`, `rzx`, `rzz`), single-controlled rotations
    (`rx`, `ry`, `rz`, `p`) and `xx_plus_yy` or `xx_minus_yy` with zero
    phase offset. A controlled `u2` can use a native controlled `u` that
    accepts π/2 as its first angle. Remaining non-native gates need a
    compile-time matrix.

    On a basis with a three-gate Cartan decomposition, adjacent SWAPs can
    share the decomposition of commuting runtime Pauli rotations.

    Matching CX, CY and CZ pairs can cancel across gates that preserve
    each wire's Pauli axis, even if a local rotation reverses its sign.
    A rotation to a perpendicular axis next to either gate can reduce
    the pair to one entangler. Local corrections preserve relative phase.

    During target compilation, cleanup can also combine two runs on the
    same wires across up to 16 intervening runs per wire. A controlled
    reflection can pass through the gap if each axis stays on its wire.
    Cleanup revisits changed runs once and applies the replacements only
    if they reduce the native two-qubit count. Local gate count and depth
    can increase. This step skips virtual CZs that can require extra MOVEs.

    With a parameterized Pauli entangler, fold matching controlled Paulis
    around runtime rotations on either wire into a single Pauli product
    when QCO can express it directly. For example, CX gates around a run
    of RZ rotations on the target become one RZZ with the summed angle.

    Single-qubit fusion can absorb a Z rotation across a diagonal entangler.
    Z frames can also pass through control wires. With native RZ on every
    site and a non-equatorial basis, SWAP and full iSWAP transfer each Z frame
    to the opposite output. Inverse runtime angles cancel before reduction.
    Phase corrections inside modifier bodies stay local because they can
    become relative phases.

    Individual lowering fails if a required basis, entangler or decomposition
    is unavailable. The input may be modified on failure.
  }];
  let options = [Option<"seed", "seed", "uint64_t", "2023",
                        "Seed for numerical synthesis retries.">];
}

def VerifyTargetConformance
    : Pass<"verify-target-conformance", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary = "Verify that a mapped program conforms to its compiler target";
  let description = [{
    Check unitary operations, measurements, resets and delays against the
    target in `mqt.target_env`. Gate-set targets require no placement.
    Device targets require valid static sites and consistent wire assignments
    across branches and loop backedges. When indexed access selects a site
    at runtime, the operation needs uniform support across the target's
    ordered placements.
  }];
}

//===----------------------------------------------------------------------===//
// Optimization Passes
//===----------------------------------------------------------------------===//

def PauliTwirl2QGates : Pass<"pauli-twirl-2q-gates", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect"];
  let summary = "Apply Pauli twirling to supported two-qubit gates";
  let description = [{
    Surrounds each supported two-qubit gate with two single-qubit Pauli gates
    before and after the gate. The pass selects uniformly from the 16 twirls
    that preserve the exact gate unitary and inserts a global-phase correction
    when required. Identity gates remain explicit.

    The pass supports controlled X and Z gates with one control and one target,
    ECR gates, and iSWAP gates. Gates nested in modifier regions remain
    unchanged.
  }];
  let options = [Option<"seed", "seed", "uint64_t", "42",
                        "Seed used to select Pauli twirls.">];
}

def HadamardLifting : Pass<"hadamard-lifting", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary = "This pass attempts to move Hadamard gates as far away from "
                "measurements as possible by commuting them "
                "with Pauli gates. This is done in order to apply measurement "
                "lifting more efficiently, which is a sub-routine of "
                "qubit reuse. Additionally, it can change target and control "
                "qubits from Pauli-Z gates to make Hadamard lifting "
                "applicable. It also lifts Hadamard gates over CNOT gates if "
                "that moves a measurement directly after a control.";
  let description = [{
    This pass lifts Hadamard gates away from the measurements in order to apply measurement lifting more effectively.
    Measurement lifting is a subroutine of the qubit reuse routine. The goal is to measure qubits earlier in the
    circuit to reuse them and to potentially remove some quantum gates.

    Measurement lifting commutes measurements with Pauli and phase gates. However, the routine stops if a Hadamard gate
    is applied before the measurement takes place. Hadamard lifting attempts to move Hadamards further in front of the
    circuit, in order to improve the results provided by measurement lifting.

    Hadamard lifting uses the following commutation rules:
    ```text
         ┌───┐ ┌───┐      ┌───┐ ┌───┐
        ─┤ X ├─┤ H ├─ => ─┤ H ├─┤ Z ├─
         └───┘ └───┘      └───┘ └───┘
         ┌───┐ ┌───┐      ┌───┐ ┌───┐
        ─┤ Z ├─┤ H ├─ => ─┤ H ├─┤ X ├─
         └───┘ └───┘      └───┘ └───┘
         ┌───┐ ┌───┐      ┌───┐ ┌───┐                                ┌───────┐
        ─┤ Y ├─┤ H ├─ => ─┤ H ├─┤ Y ├─, while adding a global phase: │ G(pi) │
         └───┘ └───┘      └───┘ └───┘                                └───────┘
    ```

    Hadamard lifting is only applied to commute Hadamard gates further in front in the circuit, not the other way
    around. A global phase is added if the Hadamard gate is commuted with a Pauli-Y gate, as YH = -HY.

    The routine is only applied to non-controlled Pauli and Hadamard gates.

    In order to reduce multi-qubit gates, a second transformation routine is applied. Using the commutation rule
    ```text
                 ┌───┐┌───┐┌───┐
        ──■──    ┤ H ├┤ X ├┤ H ├
        ┌─┴─┐ => │───│└─┬─┘│───│
        ┤ X ├    ┤ H ├──■──┤ H ├
        └───┘    └───┘     └───┘
    ```

    the following transformation is applied to circuits where a Hadamard gate follows a target gate of a controlled
    Pauli-X gate, which is followed by a measurement:
    ```text
                              ┌───┐┌───┐┌───┐
        ──■─────────────      ┤ H ├┤ X ├┤ H ├──
        ┌─┴─┐┌───┐┌──────┐ => │───│└─┬─┘│───┘──┐
        ┤ X ├┤ H ├┤ Meas │    ┤ H ├──■──┤ Meas │
        └───┘└───┘└──────┘    └───┘     └──────┘
    ```

    Afterward the measurement lifting routine could transform the CNOT into a classically controlled Pauli-X.

  }];
}

def MeasurementLifting : Pass<"measurement-lifting", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect"];
  let summary = "Move measurements before compatible unitary operations";
  let description = [{
    This pass moves computational-basis measurements toward the start of a
    circuit. A measurement of a control can move before the controlled
    operation. A single-qubit diagonal operation immediately before a
    measurement is removed because it cannot affect either the outcome or the
    post-measurement qubit. Multi-qubit diagonal operations are only commuted:
    removing them could discard phase kickback on another qubit. Measurements
    also move before `x` and `y`, with the classical result inverted.

    Earlier measurements enable qubit reuse and subsequent optimizations.
  }];
}

def ReplaceClassicalControls
    : Pass<"replace-classical-controls", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "::mlir::arith::ArithDialect",
  ];
  let summary = "Replace measured controls and diagonal targets with "
                "classical data flow";
  let description = [{
    This pass rewrites a `qco.ctrl` that immediately consumes one or more
    measured controls into one `qco.if`. Multiple measurement outcomes are
    combined into the condition, while unmeasured controls remain quantum
    controls inside it. The controlled body is not duplicated.

    The pass also simplifies supported diagonal operations with measured
    targets. A measured `rz` target becomes an outcome-dependent phase on the
    controls. One measured `rzz` target turns the operation into an
    outcome-dependent `rz` on the other target; two measured targets leave only
    phase kickback on coherent controls. If every participating qubit has been
    measured, the diagonal operation is removed. Other single-target phase
    gates can exchange a measured target with an unmeasured control before the
    general rewrite.

    Replacing quantum controls with classical conditions reduces quantum
    interactions and can enable qubit reuse and subsequent optimizations.
  }];
}

def ReuseQubits : Pass<"reuse-qubits", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary = "Reset and reuse qubits with disjoint lifetimes";
  let description = [{
    A qubit can serve another purpose after its last use. The pass resets
    it to `|0⟩` and uses it in place of a fresh allocation.

    In straight-line circuits the pass tracks local qubits and register
    slots accessed at constant indices. It schedules independent operations
    to finish lifetimes early and keeps the original order unless reordering
    reduces peak width. Classical dependencies include values captured by
    controlled gates. The scheduler also follows Boolean XOR and AND
    operations introduced when lifting measurements and combining controls.
    It treats a `qco.if` as one operation when both branches contain only
    pure gates and pass through scalar qubits without classical results.
    Registers carried through control flow do not participate in scheduling.

    Local scalar allocations and constant-index slots share one schedule.
    Repeated accesses to the same slot continue the same wire. Each
    insertion must return the extracted wire to its original slot.
    After a wire's last operation, the pass can reset it for another slot
    in the same or a different register. The pass uses scalar storage for
    sparse registers. For complete registers it emits one extraction and
    one insertion per retained slot for mapping.
    Run the pass before layout tracking begins.

    A call can participate in the schedule if the private helper and its
    callees use only the qubits passed to them and have no other effects.
    When a helper returns a qubit unchanged, the pass can bypass that
    argument and result at every direct call. This lets the caller release
    the qubit earlier without inlining the helper.

    For other functions the pass considers scalar allocations and follows
    their uses to find safe reuse points. Gate-set targets retain their
    program qubits.

    Before rewriting non-unitary functions, the pass summarizes the memory effects
    of unitary helpers and their transitive callees. Proven effect-free calls
    permit reuse. Scoped global phases and unknown effects remain barriers.
    Unitary helpers are not rewritten, and summaries are discarded after each
    pass invocation.

    Use the `mqt-qubit-reuse` pipeline to run the preparation passes followed by this pass.
  }];
}

def RemoveDeadGates : Pass<"remove-dead-gates", "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::qco::QCODialect"];
  let summary = "Remove quantum gates whose results cannot be observed";
  let description = [{
    This pass removes dead quantum operations by walking backwards from
    `qco.sink` and `qco.reset` operations. It removes memory-effect-free
    unitary operations and other removable quantum operations until it reaches
    an operation whose result is observable or whose effects must be preserved.

    Dead-gate removal is explicit rather than part of canonicalization because
    measurement-free programs may intentionally represent state preparation or
    larger quantum building blocks. The `mqt-qubit-reuse` pipeline runs this
    pass before attempting to reuse qubits.
  }];
}

//===----------------------------------------------------------------------===//
// Decomposition Passes
//===----------------------------------------------------------------------===//

def DecomposeMultiControlled
    : TargetAwareQCOOptimization<"decompose-multi-controlled"> {
  let dependentDialects = ["mlir::qco::QCODialect",
                           "mlir::qtensor::QTensorDialect",
                           "::mlir::arith::ArithDialect"];
  let summary = "Decompose multi-controlled gates by width and control count";
  let description = [{
    Decomposes multi-qubit controlled operations that act on at least
    `min-qubits` qubits (default 3: everything wider than a two-qubit gate).
    Supported shapes: `qco.ctrl` with a sole `qco.x`, `qco.y`, `qco.z`,
    `qco.s`, `qco.sdg`, `qco.t`, `qco.tdg`, `qco.sx`, `qco.sxdg`,
    `qco.rx`, `qco.ry`, `qco.rz`, `qco.rxx`, `qco.ryy`, `qco.rzx`, `qco.rzz`,
    `qco.swap`, or `qco.p` body, and
    `qco.rccx`. Rotation and phase angles may be constants or runtime SSA values,
    including classical expressions inside the control region.
    Controls over composite bodies are distributed across their operations
    before decomposition, subject to the same width threshold. Nested inverse
    bodies are unrolled in reverse order; power bodies require a constant integer
    exponent and operations on disjoint wires.

    With `use-target=true`, retain target-native operations on all-to-all
    targets or already placed programs. Allocated program qubits on an explicit topology
    still use target-independent decomposition before routing. The default
    ignores attached target metadata.

    For targets with a two-qubit synthesis basis, the pass also recognizes
    Toffoli ladders that compute a conjunction on clean scratch qubits, apply
    Z and undo the computation. It groups controls connected by CNOT gates and
    computes two partial conjunctions in parallel around a single CZ. The
    two halves use balanced trees or sweep inward on a line.

    | Family | Width (qubits) | Decomposition |
    | ------ | -------------- | ------------- |
    | X/Z | 3 | Elementary CCX/CCZ; `rccx` when `min-qubits` is at most 3 |
    | X/Z | 4 | Elementary CCCX/CCCZ |
    | X/Z | 5–9 | Phase-corrected MCP(π) via relative-phase RZ half-gates |
    | X/Z | 10–23 | da Silva-Park SP22 MCP(π) core (`H · MCP(π) · H` for X) |
    | X/Z | ≥24 | Huang-Palsberg (HP24) phase ladder with relative-phase partitioned incrementers |
    | Y | ≥3 | X decomposition with `S†` before and `S` after on the target |
    | RX/RY/RZ | 3–4 | Gray-code rotations on the target |
    | RX/RY/RZ | ≥5 | Relative-phase control halves with quarter-angle RZ rotations; basis changes give RX/RY |
    | RXX/RYY/RZX/RZZ | ≥3 | Pauli basis changes and two CX gates around a controlled RZ on the second target |
    | Phase | 3 | Optimized `C^2(P)` |
    | Phase | 4–9 | Relative-phase RZ construction with recursive scalar-phase correction |
    | Phase | ≥10 | da Silva-Park SP22 linear-depth |
    | S/T and adjoints | any | Phase with angle ±π/2 or ±π/4 |
    | SX and adjoint | any | Phase with angle ±π/2 in the X basis |
    | Constant phase | any (`±π`) | Routed through the Z path |
    | SWAP | ≥ `min-qubits` | `MCSWAP(C, a, b) = CX(a,b) · MCX(C ∪ {b}, a) · CX(a,b)` |

    Width is the total number of qubits the gate acts on (controls plus
    targets). Set `min-controls` to also require a minimum number of controls.
    For example, `min-controls=256` preserves gates with up to 255 controls
    regardless of the number of targets. The `qco.rccx` gate has two controls.

    A pair of Toffolis with controls a and b and target t can use relative-phase
    Toffolis when the intervening circuit preserves the products ab and at.
    The pass tries both control orders and tracks X gates, diagonal gates,
    controls and nested CX or Toffoli pairs. With a fixed, b and t need only
    be restored when a is one. If the target is idle, equal control products
    cancel the pair and complementary controls can leave one CX.
    A single Z on the target reduces the pair
    to Z and a CZ on the controls. Nested pairs that share a parity can use
    one relative-phase Toffoli per half.

    A pair can instead drop a shared control when setting it to zero leaves
    the target unchanged. The pass proves this for target operations guarded
    by that control and pairs of opposite P or RZ angles.

    HP24 borrows one of the gate's qubits as a dirty ancilla for odd control
    counts and two for even counts. The exact adjoint restores them and cancels
    the incrementer's relative phases. The CX-equivalent cost model selects
    MCP(π) through 22 controls and HP24 from 23 controls.

    Rotation synthesis uses a linear number of gates and no additional
    qubits. Each relative-phase half borrows controls from the opposite half;
    forward and inverse halves cancel all residual phases, preserving the
    conditional phase of a rotation by `2π`.

    Phase synthesis needs no additional qubits and uses a quadratic number of
    gates. Runtime angles require only power-of-two scaling.

    For controlled SWAP, `C ∪ {b}` is the original control set together with
    SWAP target `b`, and the MCX target is the other SWAP qubit `a`. The
    emitted MCX is then lowered by the X path under the same `min-qubits`
    threshold.

    Intermediate building blocks may be left as `qco.ctrl` / `qco.rccx` when
    `min-qubits` keeps them; the greedy rewriter lowers further when the
    threshold allows.

    The pass can borrow qubits defined before the gate and consumed after it
    in the same block, including provably occupied tensor slots. It uses them
    as ancilla qubits when this reduces estimated CX equivalents before routing.
    It allocates no qubits and restores each ancilla qubit's state and
    correlations. Allocations and resets can prove a clean zero. For target
    compilation, declared allocations must fit the target. On explicit
    topologies, the pass borrows only before physical sites are assigned.
  }];
  let options =
      targetOptions#[Option<"minQubits", "min-qubits", "uint64_t", "3",
                            "Minimum gate width including controls and targets "
                            "(at least 3).">,
                     Option<"minControls", "min-controls", "uint64_t", "0",
                            "Minimum number of controls.">];
}

def ContextSensitiveSpecialization
    : Pass<"quantum-context-sensitive-specialization", "mlir::ModuleOp"> {
  let summary = "Specialize helpers for known qubit states and constant angles";
  let description = [{
    Suppose a helper applies a Z gate to its first argument. If the caller
    passes a freshly allocated qubit, Z leaves its state `|0⟩` unchanged.
    The pass gives that call a private copy of the helper with Z removed.
    Calls that pass an unknown state can still use the original helper.

    The pass tracks the six eigenstates of the Pauli gates. For example, H
    takes `|0⟩` to `|+⟩`, and S takes `|+⟩` to `|+i⟩`. A reset establishes
    `|0⟩` again. The pass also follows qubits inserted into or extracted from
    a tensor when it can identify the slot's contents. It removes a gate only
    if the state and its phase agree before and after the gate. A control in
    `|1⟩` can be dropped. A control in `|0⟩` can skip the whole operation
    when it is safe to skip the body's classical computations as well.

    A caller can also supply an exact `f64` constant for a used parameter.
    For 0, π/2, π, 3π/2, and 2π, the copy uses the caller's constant
    throughout its body. This lets later passes fold rotations even when
    different callers supply different angles.

    Both direct function calls and unitary calls can share a copy. The first
    two distinct contexts that simplify a helper get a copy by default. Set
    `max-specializations` to change this limit or to zero to disable the pass.
    Calls inside an inverse or a power other than one can specialize angles.
    Qubit-state specialization requires a forward application of the helper.
  }];
  let options = [Option<"maxSpecializations", "max-specializations", "uint32_t",
                        "2", "Maximum number of private copies per helper">];
}

def QuantumArgumentPromotion
    : Pass<"quantum-argument-promotion", "mlir::ModuleOp"> {
  let summary = "Replace qubit-tensor arguments by the qubits a callee uses";
  let description = [{
        Replace the register argument and its corresponding result with the
        scalar qubits accessed at constant indices. The callee must restore
        each qubit to its original slot before returning the register. Each
        caller extracts and restores a slot once, even if the callee accesses
        it repeatedly.

        The function must be private with known direct callers. Normally,
        promotion removes at least as many extract/insert pairs as it adds.
        If all calls are in the entry block and it uses at least two
        statically sized local registers, promoting one or two slots can
        also expose independent lifetimes for qubit reuse. This exception adds
        at most one operand per register per call and does not apply to
        gate-set targets.
    }];

  let dependentDialects = ["::mlir::func::FuncDialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::qtensor::QTensorDialect",
                           "mlir::qco::QCODialect"];
}

def AuxiliaryQubitHoisting
    : Pass<"quantum-auxiliary-qubit-hoisting", "mlir::ModuleOp"> {
  let summary = "Move helper scratch allocations to their callers";
  let description = [{
    A helper may allocate a temporary qubit and release it before returning.
    This pass moves the allocation just before each call and the release just
    after it. The helper takes the temporary qubit as an extra argument and
    returns it with its other results. At a call inside a loop, allocation
    and release still run in each iteration.

    In straight-line helpers, the pass schedules scratch from nested calls
    together with local qubits. When one lifetime ends before another
    begins, the helper can reset and reuse the same slot. The caller then
    supplies just one qubit for both lifetimes. The pass leaves scratch in
    place if keeping it live across the call could raise peak qubit use.

    The pass processes private, single-block helpers with direct calls.
    It starts with callees and skips recursion. This can move scratch
    through several levels toward the entry block required for mapping
    and QIR lowering. A module-wide budget limits how many extra call
    operands it introduces. Gate-set targets retain their program qubits.
  }];

  let dependentDialects = ["::mlir::func::FuncDialect",
                           "mlir::qco::QCODialect"];
}

def QuantumFunctionBoundaryCommutation
    : Pass<"quantum-function-boundary-commutation", "mlir::ModuleOp"> {
  let summary = "Cancel inverse gate pairs across direct calls";
  let description = [{
    A caller may apply S just before passing a qubit to a private helper
    that starts with Sdg. If every caller supplies the same inverse, the
    pass can remove Sdg from the helper and S from each caller. The same
    rule applies to gates on returned qubits.

    If only some callers match a fixed single-qubit gate, the pass moves
    it to the calls that still need it. All calls keep the same helper and
    signature. By default, the number of gates stored in the IR cannot
    increase. Set `allow-gate-growth` to cancel more gates on the way into a
    helper. This allows at most one extra stored gate per call site in total
    across the helper's inputs.

    The pass matches standard fixed-gate inverses such as H/H, S/Sdg,
    T/Tdg, and SX/SXdg, as well as gates such as SWAP, ECR, and DCX. It also
    matches rotations and phase gates with opposite constant angles or
    an explicit negation of the same SSA value. A multi-qubit gate must
    meet the call boundary on all of its wires. Indirect symbol uses and
    self-recursion prevent cancellation.
  }];
  let options = [Option<"allowGateGrowth", "allow-gate-growth", "bool", "false",
                        "Allow bounded gate growth at helper inputs">];
}

//===----------------------------------------------------------------------===//
// Verification Passes
//===----------------------------------------------------------------------===//

def VerifyQCOProgram : Pass<"qco-verify", "mlir::ModuleOp"> {
  let summary = "Verify the module and the linearity of its QCO values";
  let description = [{
    Fail if the module does not verify or if a QCO qubit or qubit tensor does
    not have exactly one use, as checked by `qco::verifyLinearity`. Static
    qubits must have distinct site indices and belong to the entry block of
    the function marked `mqt.entry_point`. The pass does not change the IR.

    Operation verification alone does not establish QCO linearity. Insert this
    pass after passes that may not preserve it, such as user-supplied passes in
    a compiler pipeline.
  }];
}

#endif // MLIR_DIALECT_QCO_TRANSFORMS_PASSES_TD
