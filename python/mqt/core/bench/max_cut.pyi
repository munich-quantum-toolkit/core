# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Compilation benchmarks for MaxCut on a tree."""

from collections.abc import Sequence

import mqt.core.bench
import mqt.core.mlir

class MaxCut:
    """One QAOA layer for MaxCut on the target tree.

    Args:
        edges: Undirected tree edges on sites zero through ``len(edges)``.
        seed: Seed for the permutation, edge order and cost angle.

    Raises:
        ValueError: If the edges do not form a tree on at least two sites.
    """

    def __init__(self, edges: Sequence[tuple[int, int]], *, seed: int = 10) -> None: ...
    @property
    def target(self) -> mqt.core.mlir.CompilerTarget:
        """The tree target with local operations and bidirectional CX."""

    @property
    def seed(self) -> int:
        """The generation seed."""

    @property
    def initial_layout(self) -> list[int]:
        """The site of each program qubit in the reference circuit."""

    @property
    def angle(self) -> float:
        """The interaction angle in radians."""

    def generate_reference(self) -> mqt.core.mlir.QCProgram:
        """Return an equivalent program attaining the minimum with ``initial_layout``."""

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
