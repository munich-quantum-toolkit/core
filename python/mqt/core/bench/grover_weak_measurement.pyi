# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Weak-measurement Grover benchmark instances and options."""

from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Options:
    """Parameters for a weak-measurement Grover benchmark."""

    def __init__(self, *, marked_bitstring: str, measurement_strength: float | None = None) -> None: ...
    @property
    def marked_bitstring(self) -> str:
        """The big-endian marked outcome with 2 through 2044 bits."""

    @property
    def measurement_strength(self) -> float | None:
        """The finite strength :math:`0<\\kappa\\leq 2^{-n/2}`, or ``None`` for the upper bound."""

class Grover:
    """A validated weak-measurement Grover benchmark.

    The benchmark prepares a uniform state and applies one Grover iteration before
    each probe. Stop on detection or after ``max_probes`` attempts. The leading
    result bit records detection and the remaining bits give the search word.
    Success requires both detection and the marked word.

    By default, the measurement strength is :math:`\\kappa=2^{-n/2}` for :math:`n`
    search qubits. The accepted range :math:`0<\\kappa\\leq 2^{-n/2}` follows the
    paper's robustness bound.
    """

    def __init__(self, options: Options) -> None: ...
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

    @property
    def max_probes(self) -> int:
        """The maximum number of probes before reporting a miss."""

    @property
    def qubits(self) -> int:
        """The number of search qubits."""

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
