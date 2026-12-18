# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Qiskit sampling for classical registers that share or reorder bits."""

from __future__ import annotations

__lazy_modules__ = {"itertools", "mqt.core.plugins.qiskit.exceptions", "numpy"}

from itertools import chain
from typing import TYPE_CHECKING, Any

import numpy as np
from qiskit.primitives import BackendSamplerV2, BitArray, DataBin, SamplerPubResult
from typing_extensions import override

from mqt.core.plugins.qiskit.exceptions import QDMIQiskitError

if TYPE_CHECKING:
    from qiskit.primitives.containers import SamplerPub
    from qiskit.providers import BackendV2


class QDMISampler(BackendSamplerV2):
    """Project joint QDMI samples onto each register's ordered circuit bits."""

    def __init__(self, *, backend: BackendV2, options: dict[str, Any] | None = None) -> None:
        """Reject a Qiskit version that would bypass the register projection.

        Args:
            backend: The backend that executes the circuits.
            options: Qiskit's sampler options.

        Raises:
            QDMIQiskitError: If Qiskit's sampler no longer collects results through ``_run_pubs``.
        """
        # The projection replaces a private Qiskit method. Without that method, Qiskit would
        # return contiguous slices for registers that share, skip or reorder bits.
        if not callable(getattr(BackendSamplerV2, "_run_pubs", None)):
            msg = (
                "The installed Qiskit version does not collect sampler results through "
                "BackendSamplerV2._run_pubs, which this MQT Core version requires."
            )
            raise QDMIQiskitError(msg)
        super().__init__(backend=backend, options=options)

    @override
    def _run_pubs(self, pubs: list[SamplerPub], shots: int) -> list[SamplerPubResult]:
        # BackendSamplerV2 assumes contiguous slices starting at each register's first bit.
        if all(list(chain.from_iterable(pub.circuit.cregs)) == pub.circuit.clbits for pub in pubs):
            return super()._run_pubs(pubs, shots)

        # Keep a single submission for all parameter bindings with this shot count.
        circuits = [circuit for pub in pubs for circuit in pub.parameter_values.bind_all(pub.circuit).flat]
        result = self.backend.run(
            circuits,
            memory=True,
            shots=shots,
            seed_simulator=self.options.seed_simulator,
            **(self.options.run_options or {}),
        ).result()
        results = []
        start = 0
        for pub in pubs:
            circuit = pub.circuit
            registers = {}
            if circuit.cregs:
                # Unpack each shot once. Axis indices now match circuit.clbits.
                joint = np.empty((*pub.shape, shots, circuit.num_clbits), dtype=bool)
                for i, loc in enumerate(np.ndindex(pub.shape), start):
                    samples = BitArray.from_samples(result.data(i)["memory"], num_bits=circuit.num_clbits)
                    joint[loc] = samples.to_bool_array(order="little")
                for reg in circuit.cregs:
                    indices = [circuit.find_bit(bit).index for bit in reg]
                    registers[reg.name] = BitArray.from_bool_array(joint[..., indices], order="little")
            results.append(
                SamplerPubResult(
                    DataBin(shape=pub.shape, **registers),
                    metadata={"shots": shots, "circuit_metadata": circuit.metadata},
                )
            )
            start += pub.size
        return results
