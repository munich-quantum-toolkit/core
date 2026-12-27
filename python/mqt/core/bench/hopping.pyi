# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Jordan-Wigner hopping benchmarks."""

import enum
from collections.abc import Sequence

import mqt.core.bench
import mqt.core.mlir

class Method(enum.Enum):
    """How to implement the two commuting Pauli rotations."""

    GROUPED = 0
    """Share the parity computation."""

    SEPARATE = 1
    """Compute each Pauli rotation independently."""

class Hopping:
    """A fermionic hopping evolution in the Jordan-Wigner encoding.

    Args:
        edges: Undirected tree edges on sites zero through ``len(edges)``.
        seed: Seed for the permutation and hopping angle.
        method: Whether to share the parity computation between Pauli rotations.

    Raises:
        ValueError: If the edges do not form a tree on at least two sites.
    """

    def __init__(
        self, edges: Sequence[tuple[int, int]], *, seed: int = 10, method: Method = Method.GROUPED
    ) -> None: ...
    @property
    def method(self) -> Method:
        """Whether the two Pauli rotations share their parity computation."""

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
