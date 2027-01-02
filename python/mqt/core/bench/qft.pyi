# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""QFT benchmark instances and options."""

import enum
from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Method(enum.Enum):
    """Full-register or semiclassical measurement-and-feed-forward method."""

    STANDARD = 0

    SEMICLASSICAL = 1

class Options:
    """Parameters for a QFT benchmark."""

    def __init__(self, *, frequency: str, method: Method = Method.STANDARD) -> None: ...
    @property
    def frequency(self) -> str:
        """Big-endian frequency bin. Its length determines the transform width."""

    @property
    def method(self) -> Method:
        """The circuit method."""

class QFT:
    """A validated QFT benchmark.

    Both methods sample the spectrum of a complex tone padded with an equal
    number of zeros. The standard method uses a full register. The semiclassical
    method replaces controlled gates before measurement with classical feedback.
    For this input, the circuit also reuses one qubit, measuring and resetting
    it between rounds. Both methods return the same number of bits.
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
