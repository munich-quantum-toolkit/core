# Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""X-ray absorption spectroscopy benchmark instances and options."""

from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Options:
    """Parameters for one X-ray absorption spectroscopy benchmark instance."""

    def __init__(self, *, sites: int = 4, time_index: int = 1) -> None: ...
    @property
    def sites(self) -> int:
        """Number :math:`n` of sites on the ring.

        Must be at least three. The :math:`2(n+1)` program qubits must fit a signed
        64-bit circuit dimension.
        """

    @property
    def time_index(self) -> int:
        """Unsigned 32-bit index :math:`j` of the evolution time :math:`t=j\\pi/6`."""

class XAS:
    """A validated X-ray absorption spectroscopy benchmark.

    Two independent Hadamard tests measure the normalized dipole correlation
    at one time. The first result bit samples the real part and the second
    samples the imaginary part.

    For each bit, zero contributes :math:`+1` and one contributes :math:`-1`.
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
