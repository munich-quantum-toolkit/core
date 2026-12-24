# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Syndrome measurement and correction benchmark instances and options."""

from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Options:
    """Parameters for one syndrome measurement and correction benchmark instance."""

    def __init__(self, *, data_qubits: int = 3) -> None: ...
    @property
    def data_qubits(self) -> int:
        """Number of data qubits in the repetition code.

        Must be odd and at least three. The total qubit count (three times the
        number of data qubits) must fit an unsigned 64-bit integer.
        """

class SyndromeMeasurementAndCorrection:
    """A validated syndrome measurement and correction benchmark.

    The circuit encodes half of a Bell pair in a bit-flip repetition code.
    It injects up to :math:`(n-1)/2` bit flips on :math:`n` data qubits and corrects
    them using ideal measurements of adjacent :math:`ZZ` checks.
    The one-bit result is zero if decoding restores the Bell pair and all
    remaining data qubits return to zero.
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
