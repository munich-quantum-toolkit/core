# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Block-encoding benchmark instances and options."""

from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Options:
    """Parameters for one block-encoding benchmark instance."""

    def __init__(self, *, data_qubits: int = 1) -> None: ...
    @property
    def data_qubits(self) -> int:
        """Number of data qubits, excluding the ancilla.

        Must be positive and fit a signed 64-bit circuit dimension.
        """

class BlockEncoding:
    """A validated block-encoding benchmark.

    The circuit encodes :math:`(3I + X^{\\otimes n}) / 4` with one ancilla.
    The first bit is the ancilla outcome. Zero indicates success.
    On outcome one, the circuit applies :math:`Z` to the first data qubit.
    The second bit gives the :math:`X`-basis parity of the data qubits.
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
