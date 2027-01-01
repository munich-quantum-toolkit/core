# Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Typed benchmark instances and references."""

import enum

from mqt.core.bench import block_encoding as block_encoding
from mqt.core.bench import bv as bv
from mqt.core.bench import dj as dj
from mqt.core.bench import fan_out as fan_out
from mqt.core.bench import ghz as ghz
from mqt.core.bench import grover as grover
from mqt.core.bench import grover_weak_measurement as grover_weak_measurement
from mqt.core.bench import hopping as hopping
from mqt.core.bench import logical_state_preparation as logical_state_preparation
from mqt.core.bench import magic_state_distillation as magic_state_distillation
from mqt.core.bench import max_cut as max_cut
from mqt.core.bench import mbqc as mbqc
from mqt.core.bench import modular_multiplier as modular_multiplier
from mqt.core.bench import multiplexer as multiplexer
from mqt.core.bench import qae as qae
from mqt.core.bench import qaoa as qaoa
from mqt.core.bench import qft as qft
from mqt.core.bench import qft_adder as qft_adder
from mqt.core.bench import qpe as qpe
from mqt.core.bench import repeat_until_success as repeat_until_success
from mqt.core.bench import ripple_carry_adder as ripple_carry_adder
from mqt.core.bench import routing as routing
from mqt.core.bench import shor as shor
from mqt.core.bench import simon as simon
from mqt.core.bench import syndrome_measurement_and_correction as syndrome_measurement_and_correction
from mqt.core.bench import teleportation as teleportation
from mqt.core.bench import toffoli_heavy as toffoli_heavy
from mqt.core.bench import vqe as vqe
from mqt.core.bench import vqe_ansatz as vqe_ansatz
from mqt.core.bench import w_state as w_state
from mqt.core.bench import xas as xas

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

def from_instance_specification_json(
    json: str, *, source: str = "<instance-specification>"
) -> (
    block_encoding.BlockEncoding
    | bv.BV
    | dj.DJ
    | fan_out.FanOut
    | ghz.GHZ
    | grover.Grover
    | grover_weak_measurement.Grover
    | logical_state_preparation.LogicalStatePreparation
    | magic_state_distillation.MagicStateDistillation
    | mbqc.MBQC
    | modular_multiplier.ModularMultiplier
    | multiplexer.Multiplexer
    | qae.QAE
    | qaoa.QAOA
    | qft.QFT
    | qft_adder.QFTAdder
    | qpe.QPE
    | repeat_until_success.RepeatUntilSuccess
    | ripple_carry_adder.RippleCarryAdder
    | shor.Shor
    | simon.Simon
    | syndrome_measurement_and_correction.SyndromeMeasurementAndCorrection
    | teleportation.Teleportation
    | toffoli_heavy.ToffoliHeavy
    | vqe.VQE
    | vqe_ansatz.VQEAnsatz
    | w_state.WState
    | xas.XAS
):
    """Parse a strict benchmark instance specification."""

def from_manifest_json(
    json: str, *, source: str = "<manifest>"
) -> (
    block_encoding.BlockEncoding
    | bv.BV
    | dj.DJ
    | fan_out.FanOut
    | ghz.GHZ
    | grover.Grover
    | grover_weak_measurement.Grover
    | logical_state_preparation.LogicalStatePreparation
    | magic_state_distillation.MagicStateDistillation
    | mbqc.MBQC
    | modular_multiplier.ModularMultiplier
    | multiplexer.Multiplexer
    | qae.QAE
    | qaoa.QAOA
    | qft.QFT
    | qft_adder.QFTAdder
    | qpe.QPE
    | repeat_until_success.RepeatUntilSuccess
    | ripple_carry_adder.RippleCarryAdder
    | shor.Shor
    | simon.Simon
    | syndrome_measurement_and_correction.SyndromeMeasurementAndCorrection
    | teleportation.Teleportation
    | toffoli_heavy.ToffoliHeavy
    | vqe.VQE
    | vqe_ansatz.VQEAnsatz
    | w_state.WState
    | xas.XAS
):
    """Parse a strict benchmark manifest."""

class CostMetric(enum.Enum):
    """The objective minimized by a compiler benchmark."""

    INSERTED_SWAPS = 0

    NATIVE_CX_COUNT = 1

class CostReference:
    """An exact minimum under the benchmark's cost model."""

    @property
    def metric(self) -> CostMetric:
        """The cost being minimized."""

    @property
    def minimum(self) -> int:
        """The minimum achievable cost."""

class CostEvaluation:
    """A comparison with an exact cost reference."""

    @property
    def excess(self) -> int:
        """The observed cost minus the minimum."""

    @property
    def fraction_closed(self) -> float | None:
        """The fraction of the baseline gap closed.

        Negative values indicate regressions. The fraction is ``None`` if the baseline
        is absent or already optimal.
        """
