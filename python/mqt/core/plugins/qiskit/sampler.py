# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Qiskit sampling for classical registers that share or reorder bits."""

from __future__ import annotations

__lazy_modules__ = {
    "mqt.core.plugins.qiskit.job",
    "numpy",
    "qiskit.primitives.backend_sampler_v2",
    "qiskit.primitives.containers",
    "warnings",
}

import warnings
from typing import TYPE_CHECKING

import numpy as np
from qiskit.primitives import BaseSamplerV2, BitArray, DataBin, SamplerPubResult
from qiskit.primitives.backend_sampler_v2 import Options
from qiskit.primitives.containers import SamplerPub
from typing_extensions import override

from mqt.core.plugins.qiskit.job import PrimitiveJob

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable
    from typing import Unpack

    from qiskit.primitives import BasePrimitiveJob, PrimitiveResult
    from qiskit.primitives.containers import SamplerPubLike
    from qiskit.providers import JobStatus

    from mqt.core.plugins.qiskit.backend import QDMIBackend
    from mqt.core.typing import QiskitSamplerOptions


__all__ = ["QDMISampler"]


def __dir__() -> list[str]:
    return __all__


class QDMISampler(BaseSamplerV2):
    """Sample native circuits and return each register's bits in declaration order.

    Each register reads the same shots, including registers that share bits.
    A PUB's shot count overrides the run default.

    Args:
        backend: QDMI backend that supplies individual shots.
        **options: Qiskit sampler options ``default_shots``, ``seed_simulator``
            and ``run_options`` for the backend.
    """

    def __init__(self, backend: QDMIBackend, **options: Unpack[QiskitSamplerOptions]) -> None:
        """Configure sampling on a QDMI backend."""
        self.backend = backend
        self.options = Options(**options)

    @override
    def run(
        self, pubs: Iterable[SamplerPubLike], *, shots: int | None = None
    ) -> BasePrimitiveJob[PrimitiveResult[SamplerPubResult], JobStatus]:
        """Submit one batch per shot count.

        Returns:
            An asynchronous job with one result per PUB in input order.
        """
        default = self.options.default_shots if shots is None else shots
        groups: dict[int, dict[int, SamplerPub]] = {}
        for i, item in enumerate(pubs):
            pub = SamplerPub.coerce(item, default)
            if not pub.circuit.cregs:
                warnings.warn(f"PUB {i} has no output classical registers and will have empty data.", stacklevel=2)
            groups.setdefault(pub.shots or default, {})[i] = pub

        def sample() -> Iterable[SamplerPubResult]:
            results: dict[int, SamplerPubResult] = {}
            for count, group in groups.items():
                results.update(zip(group, self._batch(group.values(), count), strict=True))
            return (results[i] for i in range(len(results)))

        return PrimitiveJob(sample)

    def _batch(self, pubs: Collection[SamplerPub], shots: int) -> list[SamplerPubResult]:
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
            views = {reg.name: [circuit.find_bit(bit).index for bit in reg] for reg in circuit.cregs if reg}
            registers = {
                name: BitArray(np.empty((*pub.shape, shots, (len(bits) + 7) // 8), dtype=np.uint8), len(bits))
                for name, bits in views.items()
            }
            if registers:
                num_bytes = (circuit.num_clbits + 7) // 8
                for i, loc in enumerate(np.ndindex(pub.shape), start):
                    # Decode only distinct outcomes when repeated shots make that worthwhile.
                    data = result.data(i)
                    keys, order = data["memory"], None
                    if 2 * len(data["counts"]) < shots:
                        keys = dict(zip(data["counts"], range(len(data["counts"])), strict=True))
                        order = np.fromiter(map(keys.__getitem__, data["memory"]), dtype=np.intp, count=shots)
                    # Native readout supplies width-validated hexadecimal strings.
                    hexadecimal = "".join(key[2:].zfill(2 * num_bytes) for key in keys)
                    packed = np.frombuffer(bytes.fromhex(hexadecimal), dtype=np.uint8).reshape(-1, num_bytes)
                    joint = np.unpackbits(packed[:, ::-1], axis=-1, count=circuit.num_clbits, bitorder="little")
                    for name, bits in views.items():
                        # Little-endian packing pads the most significant bits. BitArray stores bytes big-endian.
                        samples = np.packbits(np.take(joint, bits, axis=1), axis=-1, bitorder="little")[:, ::-1]
                        destination = registers[name].array[loc]
                        if order is None:
                            destination[:] = samples
                        else:
                            # The table provides valid indices; clip mode avoids a temporary output buffer.
                            np.take(samples, order, axis=0, out=destination, mode="clip")
            metadata = {"shots": shots, "circuit_metadata": circuit.metadata}
            results.append(SamplerPubResult(DataBin(shape=pub.shape, **registers), metadata=metadata))
            start += pub.size
        return results
