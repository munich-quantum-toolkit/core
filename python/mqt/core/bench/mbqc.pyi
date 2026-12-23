# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Measurement-based quantum computation benchmark instances and options."""

from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Options:
    """Parameters for one measurement-based quantum computation benchmark instance."""

    def __init__(self, *, qubits: int = 5) -> None: ...
    @property
    def qubits(self) -> int:
        """Number of qubits in the linear cluster.

        Must be at least five and fit a signed 64-bit circuit dimension.
        """

class MBQC:
    """A validated measurement-based quantum computation benchmark.

    The first four measurements implement
    :math:`R_X(\\pi/6)R_Z(\\pi/3)R_X(\\pi/4)` on :math:`|+i\\rangle`.
    Each additional cluster qubit adds one :math:`H R_Z(\\pi/4)` step.
    The circuit corrects the final qubit and checks it against the target state.
    The one-bit result is zero on success. Earlier outcomes stay internal.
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
