# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""VQE benchmark instances and options."""

from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Options:
    """Parameters for a VQE benchmark on an open Ising chain."""

    def __init__(self, *, qubits: int, depth: int = 1, sweeps: int = 1, training_shots: int = 1) -> None: ...
    @property
    def qubits(self) -> int:
        """The number of qubits."""

    @property
    def depth(self) -> int:
        """The number of rotation-entanglement layers."""

    @property
    def sweeps(self) -> int:
        """The number of passes over all rotation angles."""

    @property
    def training_shots(self) -> int:
        """The number of training shots per measurement basis and parameter shift."""

class Evaluation:
    """The energy estimate from independent VQE runs."""

    @property
    def shots(self) -> int:
        """The number of evaluated shots."""

    @property
    def mean_energy(self) -> float:
        """The shot-weighted mean final energy."""

class VQE:
    """A validated VQE benchmark on an open Ising chain.

    Each external shot starts a new optimization with all angles at zero.
    For :math:`n` qubits, the program uses the default
    :class:`mqt.core.bench.vqe_ansatz.VQEAnsatz` to estimate the ground-state
    energy of
    :math:`H=-\\sum_{i=0}^{n-2} Z_i Z_{i+1}-\\sum_{i=0}^{n-1} X_i`.

    For each angle, the program compares energy estimates at shifts of
    :math:`\\pm\\pi/2` using ``training_shots`` samples per basis and shift.
    In sweep :math:`s`, starting at zero, it steps by :math:`\\pi/(4(s+1))`
    toward the lower estimate. Ties leave the angle unchanged.

    The final outcome contains fresh Z and X measurements in that order,
    with qubit zero rightmost in each half.

    Raises:
        ValueError: A parameter is zero or the angle count, sweep count, or
            maximum training total :math:`(2n-1)b` exceeds the signed 64-bit
            range, where :math:`b` is ``training_shots``.
    """

    def __init__(self, options: Options) -> None: ...
    @property
    def options(self) -> Options:
        """The resolved benchmark parameters."""

    @property
    def output(self) -> mqt.core.bench.Output:
        """The logical output register."""

    def energy(self, outcome: str) -> int:
        """Return the energy score of a logical outcome.

        Raises:
            ValueError: The outcome is not a binary string of length :math:`2n`.
        """

    def evaluate(self, counts: Mapping[str, int]) -> Evaluation:
        """Estimate the mean final energy across independent runs.

        Raises:
            ValueError: An outcome is invalid or the total shot count is zero.
            OverflowError: The total shot count exceeds the supported range.
        """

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
