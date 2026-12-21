# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Python bindings for the VQE ansatz benchmark."""

from __future__ import annotations

import numpy as np
import pytest

from mqt.core import bench
from mqt.core.bench import vqe_ansatz


def test_vqe_ansatz_json_roundtrip() -> None:
    """Expose the default depth, parameter count, and output register."""
    benchmark = vqe_ansatz.VQEAnsatz(vqe_ansatz.Options(qubits=4))
    assert benchmark.options.qubits == 4
    assert benchmark.options.depth == 1
    assert benchmark.output.name == "result"
    assert benchmark.output.width == 4
    assert benchmark.num_parameters == 8
    for restored in (
        bench.from_instance_specification_json(benchmark.instance_specification_json),
        bench.from_manifest_json(benchmark.manifest_json),
    ):
        assert isinstance(restored, vqe_ansatz.VQEAnsatz)
        assert restored.case_id == benchmark.case_id


def test_vqe_ansatz_binding() -> None:
    """Bind a NumPy array to a copy of the template."""
    options = vqe_ansatz.Options(
        qubits=4,
        depth=2,
        rotation=vqe_ansatz.Rotation.RY_RZ,
        entanglement=vqe_ansatz.Entanglement.REVERSE_LINEAR,
    )
    benchmark = vqe_ansatz.VQEAnsatz(options)
    assert benchmark.num_parameters == 24
    template = benchmark.generate()
    program = template.bind_parameters({"thetas": np.zeros(benchmark.num_parameters)}, copy=True)
    assert not program.parameters
    assert template.parameters == ["thetas"]


def test_vqe_ansatz_errors() -> None:
    """Propagate invalid parameters and angle-array lengths through the binding."""
    with pytest.raises(ValueError, match="depth"):
        vqe_ansatz.VQEAnsatz(vqe_ansatz.Options(qubits=4, depth=0))
    program = vqe_ansatz.VQEAnsatz(vqe_ansatz.Options(qubits=4)).generate()
    with pytest.raises(ValueError, match="requires 8 elements"):
        program.bind_parameters({"thetas": [0.0]})
