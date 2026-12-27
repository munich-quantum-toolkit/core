# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Routing benchmarks and reference routes."""

import mqt.core.bench
import mqt.core.mlir

class Routing:
    """A circuit with a known minimum number of inserted SWAPs.

    The reference preserves all gates and their order on each wire. Initial and
    final layouts are free. Only adjacent SWAPs can change the layout. Synthesis
    can change the circuit, so the bound does not apply to the compiled gates.

    Args:
        target: Device with a common native synthesis basis and an entangler.
        depth: Positive source depth with unit gate durations.
        seed: Seed for the layout, gates and angles.
        swaps: Minimum number of inserted SWAPs. A positive value requires a
            triangle-free placement graph and at least six layers per SWAP.

    Raises:
        ValueError: If the device or parameters cannot realize the requested case.
    """

    def __init__(self, target: mqt.core.mlir.CompilerTarget, depth: int, *, seed: int = 10, swaps: int = 0) -> None: ...
    @property
    def target(self) -> mqt.core.mlir.CompilerTarget:
        """The device supplied for compilation."""

    @property
    def depth(self) -> int:
        """The unit-gate depth before routing."""

    @property
    def seed(self) -> int:
        """The generation seed."""

    @property
    def initial_layout(self) -> list[int]:
        """The initial site ID of each program qubit in register order."""

    @property
    def swaps(self) -> list[tuple[int, int, int]]:
        """Exchanges as (number of preceding source gates, site, site)."""

    def generate(self) -> mqt.core.mlir.QCProgram:
        """Return a fresh input program without measurements."""

    @property
    def reference(self) -> mqt.core.bench.CostReference:
        """The objective and its exact minimum."""

    def evaluate(self, cost: int, *, baseline: int | None = None) -> mqt.core.bench.CostEvaluation:
        """Score a verified count against the exact minimum.

        Pass nonnegative counts for the same instance and metric. Check equivalence
        and target legality first.

        Raises:
            TypeError: If a count is negative or too large to represent.
            ValueError: If a nonnegative count is below the minimum.
        """
