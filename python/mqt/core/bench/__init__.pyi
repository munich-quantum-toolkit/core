# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Typed benchmark instances and references."""

import mqt.core.mlir
from mqt.core.bench import bv as bv
from mqt.core.bench import fan_out as fan_out
from mqt.core.bench import ghz as ghz
from mqt.core.bench import grover as grover
from mqt.core.bench import grover_weak_measurement as grover_weak_measurement
from mqt.core.bench import magic_state_distillation as magic_state_distillation
from mqt.core.bench import modular_multiplier as modular_multiplier
from mqt.core.bench import multiplexer as multiplexer
from mqt.core.bench import qae as qae
from mqt.core.bench import qaoa as qaoa
from mqt.core.bench import qft as qft
from mqt.core.bench import qft_adder as qft_adder
from mqt.core.bench import qpe as qpe
from mqt.core.bench import repeat_until_success as repeat_until_success
from mqt.core.bench import shor as shor
from mqt.core.bench import teleportation as teleportation
from mqt.core.bench import w_state as w_state

def generate_routing_benchmark(
    target: mqt.core.mlir.CompilerTarget, depth: int, *, seed: int = 10
) -> tuple[mqt.core.mlir.QCProgram, list[int]]:
    """Generate a circuit with a known optimal layout for routing.

    Args:
        target: Device with a supported native two-qubit gate.
        depth: Positive number of parallel layers.
        seed: Seed for the placement and gate choices.

    Returns:
        An unmeasured QC program and the target site ID for each program qubit.
        This layout realizes the requested depth without inserting swaps.

    Raises:
        ValueError: If the depth is invalid or the target lacks a usable pair.
    """

class Output:
    """One logical classical output register."""

    @property
    def name(self) -> str:
        """The register name."""

    @property
    def width(self) -> int:
        """The number of big-endian outcome bits."""

class Evaluation:
    """The result of comparing counts with a reference."""

    @property
    def shots(self) -> int:
        """The number of evaluated shots."""

    @property
    def total_variation_distance(self) -> float:
        """The total variation distance from the ideal distribution."""

    @property
    def squared_hellinger_fidelity(self) -> float:
        """The squared Hellinger fidelity with the ideal distribution."""

    @property
    def success_probability(self) -> float | None:
        """The observed success probability, when defined."""
