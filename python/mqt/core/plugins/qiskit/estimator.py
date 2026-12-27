# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Sampled QDMI and exact decision-diagram expectations for Qiskit."""

from __future__ import annotations

__lazy_modules__ = {
    "math",
    "mqt.core.mlir",
    "mqt.core.plugins.qiskit.job",
    "numpy",
    "qiskit.circuit",
    "qiskit.primitives.backend_estimator_v2",
    "qiskit.primitives.containers",
    "qiskit.primitives.containers.estimator_pub",
    "qiskit.quantum_info",
    "qiskit.transpiler",
    "qiskit.transpiler.passes",
}

from math import ceil, isfinite, sqrt
from typing import TYPE_CHECKING

import numpy as np
from qiskit.circuit import Clbit, QuantumCircuit
from qiskit.primitives import BaseEstimatorV2, PubResult
from qiskit.primitives.backend_estimator_v2 import Options
from qiskit.primitives.containers import DataBin
from qiskit.primitives.containers.estimator_pub import EstimatorPub
from qiskit.quantum_info import PauliList
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import Optimize1qGatesDecomposition
from typing_extensions import override

from mqt.core.mlir import QCProgram, expectation_values
from mqt.core.plugins.qiskit.job import PrimitiveJob, batch_job

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping
    from typing import Unpack

    from qiskit.primitives import BasePrimitiveJob, PrimitiveResult
    from qiskit.primitives.containers import EstimatorPubLike
    from qiskit.providers import JobStatus

    from mqt.core.plugins.qiskit.backend import QDMIBackend
    from mqt.core.typing import QiskitEstimatorOptions

__all__ = ["DDEstimator", "QDMIEstimator"]


def __dir__() -> list[str]:
    return __all__


def _validate_precision(precision: float) -> None:
    if not isfinite(precision) or precision < 0:
        msg = "precision must be finite and nonnegative"
        raise ValueError(msg)


def _broadcast(pub: EstimatorPub) -> Iterator[tuple[tuple[int, ...], list[int], list[Mapping[str, float]]]]:
    # Evaluate all observables for the same binding together.
    bindings = pub.parameter_values
    binding_indices = np.fromiter(np.ndindex(bindings.shape), dtype=object).reshape(bindings.shape)
    broadcast_bindings, broadcast_observables = np.broadcast_arrays(binding_indices, pub.observables)
    groups: dict[tuple[int, ...], list[int]] = {}
    for output_index, binding_index in enumerate(broadcast_bindings.flat):
        groups.setdefault(binding_index, []).append(output_index)
    for binding, indices in groups.items():
        yield binding, indices, [broadcast_observables.flat[i] for i in indices]


class QDMIEstimator(BaseEstimatorV2):
    """Estimate Pauli sums from QDMI counts in the requested measurement bases.

    Args:
        backend: QDMI backend that supplies counts.
        **options: Qiskit estimator options ``default_precision``, ``abelian_grouping``
            and ``seed_simulator``.
    """

    def __init__(self, backend: QDMIBackend, **options: Unpack[QiskitEstimatorOptions]) -> None:
        """Configure sampling and basis rotations for the backend."""
        self.backend = backend
        self.options = Options(**options)
        self._seed_explicit = "seed_simulator" in options
        self._rotations = PassManager([Optimize1qGatesDecomposition(target=backend.target)])

    @override
    def run(
        self, pubs: Iterable[EstimatorPubLike], *, precision: float | None = None
    ) -> BasePrimitiveJob[PrimitiveResult[PubResult], JobStatus]:
        """Batch PUBs that need the same number of shots.

        Returns:
            An asynchronous job with expectation values and standard errors.

        Raises:
            ValueError: If the target precision is not finite and positive.
        """
        default = self.options.default_precision if precision is None else precision
        groups: dict[int, dict[int, EstimatorPub]] = {}
        for i, item in enumerate(pubs):
            pub = EstimatorPub.coerce(item, default)
            if pub.precision is None or pub.precision <= 0 or not isfinite(pub.precision):
                msg = "precision must be finite and positive"
                raise ValueError(msg)
            groups.setdefault(ceil(1 / pub.precision**2), {})[i] = pub
        return batch_job(groups, self._batch)

    def _measurements(self, labels: tuple[str, ...]) -> Iterator[tuple[QuantumCircuit, dict[str, int]]]:
        paulis = PauliList(list(labels))
        groups = paulis.group_commuting(qubit_wise=True) if self.options.abelian_grouping else ([p] for p in paulis)
        for group in groups:
            terms = [p.to_label() for p in group]
            # Each qubit has at most one nonidentity axis in a commuting group.
            axes = {q: axis for term in terms for q, axis in enumerate(reversed(term)) if axis != "I"}
            qubits = sorted(axes) or [0]
            circuit = QuantumCircuit(len(labels[0]), len(qubits))
            for bit, q in enumerate(qubits):
                if axes.get(q) == "Y":
                    circuit.sdg(q)
                if axes.get(q) in {"X", "Y"}:
                    circuit.h(q)
                circuit.measure(q, bit)
            if "h" in circuit.count_ops():
                circuit = self._rotations.run(circuit)
            yield circuit, {term: sum(1 << i for i, q in enumerate(qubits) if term[-1 - q] != "I") for term in terms}

    def _batch(self, pubs: Collection[EstimatorPub], shots: int) -> Iterable[PubResult]:
        circuits = []
        reads = []
        results = []
        plans = {}
        for pub in pubs:
            evs = np.zeros(pub.shape)
            stds = np.zeros(pub.shape)
            for binding, indices, observables in _broadcast(pub):
                bound = pub.parameter_values.bind(pub.circuit, binding)
                if bound.num_qubits == 0:
                    # The empty Pauli label is the scalar identity.
                    evs.flat[indices] = [obs[""] for obs in observables]
                    continue
                weights: dict[str, list[tuple[int, float]]] = {}
                for index, obs in zip(indices, observables, strict=True):
                    for term, weight in obs.items():
                        weights.setdefault(term, []).append((index, weight))
                labels = tuple(sorted(weights))
                if labels not in plans:
                    plans[labels] = list(self._measurements(labels))
                for measurement, masks in plans[labels]:
                    circuit = bound if len(plans[labels]) == 1 else bound.copy()
                    bits = [Clbit() for _ in range(measurement.num_clbits)]
                    circuit.add_bits(bits)
                    circuit.compose(measurement, clbits=bits, inplace=True)
                    circuits.append(circuit)
                    reads.append((pub.circuit.num_clbits, masks, weights, evs, stds))
            metadata = {"target_precision": pub.precision, "shots": shots, "circuit_metadata": pub.circuit.metadata}
            results.append(PubResult(DataBin(evs=evs, stds=stds, shape=pub.shape), metadata=metadata))

        if not circuits:
            return results
        run_options: QiskitEstimatorOptions = {}
        if self._seed_explicit or self.options.seed_simulator is not None:
            run_options["seed_simulator"] = self.options.seed_simulator
        result = self.backend.run(circuits, shots=shots, **run_options).result()
        for i, (offset, masks, weights, evs, stds) in enumerate(reads):
            # Our measurements occupy the high bits regardless of the input register layout.
            counts = [(int(key, 16) >> offset, n) for key, n in result.data(i)["counts"].items()]
            for term, mask in masks.items():
                odd = sum(n for bits, n in counts if (bits & mask).bit_count() % 2)
                mean = 1 - 2 * odd / shots
                error = sqrt((1 - mean**2) / shots)
                for index, weight in weights[term]:
                    evs.flat[index] += weight * mean
                    stds.flat[index] += abs(weight) * error
        return results


class DDEstimator(BaseEstimatorV2):
    """Evaluate sparse Pauli observables exactly with decision diagrams.

    Each PUB is imported once. Each parameter binding prepares one
    state for all its broadcast observables.
    Eligible terminal measurements are deferred; resets and feedback are
    rejected. The result describes the uncollapsed state before readout.

    Precision is a finite nonnegative target. All requests use numerical exact
    evaluation, including positive precision; ``stds=0`` reports zero sampling
    uncertainty, not zero floating-point error or quantum variance.

    Args:
        default_precision: Target precision when neither the PUB nor ``run``
            specifies one. It does not change the exact execution method.
    """

    def __init__(self, *, default_precision: float = 0.0) -> None:
        """Set the default finite nonnegative target precision."""
        _validate_precision(default_precision)
        self._default_precision = float(default_precision)

    @property
    def default_precision(self) -> float:
        """Default requested precision; execution always remains exact."""
        return self._default_precision

    @override
    def run(
        self, pubs: Iterable[EstimatorPubLike], *, precision: float | None = None
    ) -> BasePrimitiveJob[PrimitiveResult[PubResult], JobStatus]:
        """Evaluate PUBs using their broadcast observable and binding shapes.

        PUB precision overrides run precision, which overrides the default.
        Parameter columns follow ``circuit.parameters``; keyed bindings use
        Qiskit's parameter identities. Results contain ``evs`` and zero
        ``stds`` arrays, with exact-method and target-precision metadata.

        Returns:
            Asynchronous job containing one result per PUB.

        Raises:
            ValueError: If a PUB, precision or parameter value is invalid.
        """
        effective_precision = self.default_precision if precision is None else precision
        _validate_precision(effective_precision)
        coerced_pubs = [EstimatorPub.coerce(pub, effective_precision) for pub in pubs]
        for pub in coerced_pubs:
            if pub.precision is not None:
                _validate_precision(pub.precision)
            if not np.all(np.isfinite(pub.parameter_values.as_array())):
                msg = "parameter values must be finite"
                raise ValueError(msg)
        return PrimitiveJob(lambda: map(self._run_pub, coerced_pubs))

    @staticmethod
    def _run_pub(pub: EstimatorPub) -> PubResult:
        bindings = pub.parameter_values
        evs = np.empty(pub.shape, dtype=np.float64)
        parameters = tuple(pub.circuit.parameters)
        names = tuple(parameter.name for parameter in parameters)
        values = bindings.as_array(parameters)
        program = None
        for binding_index, output_indices, observables in _broadcast(pub):
            if program is None:
                program = QCProgram.from_qiskit(pub.circuit).to_qco()
            bound = program
            if parameters:
                bound = program.bind_parameters(dict(zip(names, values[binding_index], strict=True)), copy=True)
            evs.flat[output_indices] = expectation_values(bound, observables)

        return PubResult(
            DataBin(evs=evs, stds=np.zeros(pub.shape, dtype=np.float64), shape=pub.shape),
            metadata={
                "method": "exact",
                "target_precision": pub.precision,
                "circuit_metadata": pub.circuit.metadata,
            },
        )
