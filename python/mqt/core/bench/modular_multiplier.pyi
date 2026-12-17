# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Modular multiplier benchmark instances and options."""

from collections.abc import Mapping

import mqt.core.bench
import mqt.core.mlir

class Options:
    """Parameters for a modular multiplier benchmark."""

    def __init__(self, *, multiplier: str, modulus: str, multiplicand: str, control: str = "1") -> None: ...
    @property
    def multiplier(self) -> str:
        """The big-endian classical multiplier."""

    @property
    def modulus(self) -> str:
        """The canonical big-endian modulus."""

    @property
    def multiplicand(self) -> str:
        """The big-endian multiplicand; ``+`` prepares :math:`|+\\rangle`."""

    @property
    def control(self) -> str:
        """The control input (``0``, ``1``, or ``+``); ``+`` prepares :math:`|+\\rangle`."""

class ModularMultiplier:
    """A validated modular multiplier benchmark.

    The initially zero product register stores :math:`c \\cdot a \\cdot x \\bmod N`,
    where :math:`c` is the control, :math:`a` is the classical multiplier,
    :math:`x` is the multiplicand, and :math:`N` is the modulus.
    The output contains the control, multiplicand, and accumulator in that order.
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
    def expected_result(self) -> str | None:
        """The unique outcome, or ``None`` for superposed inputs."""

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

    @staticmethod
    def from_instance_specification_json(json: str, *, source: str = "<instance-specification>") -> ModularMultiplier:
        """Parse a strict benchmark instance specification."""

    @staticmethod
    def from_manifest_json(json: str, *, source: str = "<manifest>") -> ModularMultiplier:
        """Parse a strict benchmark manifest."""
