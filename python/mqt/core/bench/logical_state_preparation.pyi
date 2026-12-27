# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Logical state preparation benchmark instances and options."""

from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Options:
    """Parameters for one logical state preparation benchmark instance."""

    def __init__(self, *, distance: int = 3, verification_rounds: int | None = None) -> None: ...
    @property
    def distance(self) -> int:
        """Distance of the planar surface code.

        Must be at least two. The data register must fit a signed 64-bit
        circuit dimension.
        """

    @property
    def verification_rounds(self) -> int | None:
        """Number of flagged X and Z verification rounds.

        To enable verification, choose a code distance :math:`d \\geq 3` and
        specify at least :math:`\\lfloor(d-1)/2\\rfloor` rounds. Omit this option
        for ideal preparation.
        """

class LogicalStatePreparation:
    """A validated logical state preparation benchmark.

    The circuit prepares logical zero in a planar surface code. Bit zero
    reports a failed check of the decoded state. With verification enabled,
    bit one reports rejection before decoding.
    """

    def __init__(self, options: Options = ...) -> None: ...
    @property
    def options(self) -> Options:
        """The resolved benchmark parameters."""

    @property
    def output(self) -> mqt.core.bench.Output:
        """The logical output register."""

    def probability(self, outcome: str) -> float:
        """Return the ideal probability of an outcome."""

    def evaluate(self, counts: Mapping[str, int]) -> mqt.core.bench.Evaluation:
        """Compare sampled counts with the ideal distribution."""

    def generate(self) -> mqt.core.mlir.QCProgram:
        """Generate the benchmark as a QC program."""

    @property
    def instance_specification_json(self) -> str:
        """The canonical instance specification JSON."""

    @property
    def manifest_json(self) -> str:
        """The canonical manifest JSON."""

    @property
    def case_id(self) -> str:
        """The stable semantic case ID."""
