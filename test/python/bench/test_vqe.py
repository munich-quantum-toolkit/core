# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Python bindings for the VQE benchmark on an open Ising chain."""

from __future__ import annotations

import pytest

from mqt.core import bench
from mqt.core.bench import vqe


def test_vqe_reference_and_json() -> None:
    """Expose the training budget and the energy estimate of a restored instance."""
    benchmark = vqe.VQE(vqe.Options(qubits=1, sweeps=2, training_shots=3))
    restored = bench.from_manifest_json(benchmark.manifest_json)
    assert isinstance(restored, vqe.VQE)
    assert restored.options.training_shots == 3
    assert not restored.generate().parameters
    assert restored.energy("10") == -1
    evaluation = restored.evaluate({"10": 3, "01": 1})
    assert evaluation.shots == 4
    assert evaluation.mean_energy == pytest.approx(-0.5)
