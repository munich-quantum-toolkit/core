# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Toffoli-heavy benchmark instances and options."""

from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Options:
    """Parameters for one Toffoli-heavy benchmark instance."""

    def __init__(self, *, triples: int = 2) -> None: ...
    @property
    def triples(self) -> int:
        """Number :math:`n` of disjoint triples of data qubits.

        Must be positive. The :math:`3n` data qubits must fit a signed 64-bit circuit
        dimension.
        """

class ToffoliHeavy:
    """A validated Toffoli-heavy benchmark.

    The circuit computes the three-party generalized inner product on a uniform
    superposition. The leading bit gives the parity of the number of 111 triples
    in the remaining data bits. A shot succeeds when the two agree.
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
