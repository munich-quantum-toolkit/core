# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""VQE ansatz benchmark instances and options."""

import enum

import mqt.core.bench
import mqt.core.mlir

class Rotation(enum.Enum):
    """Single-qubit rotations in circuit order."""

    RY = 0

    RX = 1

    RY_RZ = 2

    RZ_RY_RZ = 3

class Entanglement(enum.Enum):
    """CNOT pattern between rotation layers."""

    LINEAR = 0

    REVERSE_LINEAR = 1

    CIRCULAR = 2

    PAIRWISE = 3

    FULL = 4

class Options:
    """Parameters for a VQE ansatz benchmark."""

    def __init__(
        self,
        *,
        qubits: int,
        depth: int = 1,
        rotation: Rotation = Rotation.RY,
        entanglement: Entanglement = Entanglement.LINEAR,
    ) -> None: ...
    @property
    def qubits(self) -> int:
        """The number of qubits."""

    @property
    def depth(self) -> int:
        """The number of rotation-entanglement layers."""

    @property
    def rotation(self) -> Rotation:
        """The rotation sequence on each qubit."""

    @property
    def entanglement(self) -> Entanglement:
        """The CNOT pattern between rotation layers."""

class VQEAnsatz:
    """A validated VQE ansatz benchmark.

    The circuit starts in :math:`|0\\rangle^{\\otimes n}`.
    For depth :math:`d`, the circuit alternates :math:`d+1` rotation layers
    with :math:`d` CNOT layers and measures in the computational basis.
    The default applies :math:`R_y` rotations and a linear CNOT chain.

    The input ``thetas`` contains one angle per rotation. Order angles by
    layer, then by rotation in the sequence, then by qubit. For example,
    ``Rotation.RY_RZ`` takes :math:`2n(d+1)` angles, with all :math:`n` Y
    angles followed by all :math:`n` Z angles in each layer.
    Bind angles in radians with
    :meth:`mqt.core.mlir.QCProgram.bind_parameters` before sampling. Pass
    ``copy=True`` to reuse the template for other angles.

    The benchmark leaves the Hamiltonian and optimizer to the caller. Use
    :func:`mqt.core.mlir.expectation_values` to evaluate observables.
    """

    def __init__(self, options: Options) -> None: ...
    @property
    def options(self) -> Options:
        """The resolved benchmark parameters."""

    @property
    def output(self) -> mqt.core.bench.Output:
        """The logical output register."""

    @property
    def num_parameters(self) -> int:
        """The number of rotation angles, including the final layer."""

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
