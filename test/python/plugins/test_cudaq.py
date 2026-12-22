# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Exercise the CUDA-Q target through a stock CUDA-Q wheel."""

# ruff: file-ignore[undefined-name]

from __future__ import annotations

import math
import subprocess
import sys
from base64 import b64decode
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import pytest

from mqt.core.plugins.cudaq import set_target

if TYPE_CHECKING:
    from collections.abc import Callable

    # CUDA-Q injects these gates into decorated kernels.
    rx: Callable[[float, object], None]
    cx: Callable[[object, object], None]
    mz: Callable[[object], None]


pytestmark = [
    pytest.mark.filterwarnings(r"ignore:cudaq-logical is in preview\.:UserWarning:cudaq"),
    pytest.mark.filterwarnings(
        "ignore:The CUDA-Q `sample` and `observe` algorithmic primitives will change:FutureWarning"
    ),
]


@pytest.mark.skipif(sys.platform != "darwin" or find_spec("cudaq") is None, reason="Requires CUDA-Q on macOS")
@pytest.mark.parametrize("first_module", ["cudaq", "mqt.core.mlir"])
def test_cudaq_import_order(first_module: str) -> None:
    """Load both MLIR runtimes in a fresh process and sample through QDMI."""
    script = """
import sys
from importlib import import_module

import_module(sys.argv[1])
import cudaq
from mqt.core.plugins.cudaq import set_target

kernel = cudaq.make_kernel()
q = kernel.qalloc(2)
kernel.x(q[0])
kernel.mz(q)
set_target("mqt.ddsim.default")
assert dict(cudaq.sample(kernel, shots_count=2).items()) == {"10": 2}
"""
    subprocess.run([sys.executable, "-c", script, first_module], check=True)  # ruff: ignore[subprocess-without-shell-equals-true]


def test_cudaq_samples_specialized_quake(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve rotation precision, implicit measurements, and sparse CUDA-Q columns."""
    cudaq = pytest.importorskip("cudaq")

    from mqt.core import ddsim, mlir
    from mqt.core.mlir._qdmi import Context  # ruff: ignore[import-private-name]
    from mqt.core.qdmi import CustomJobParameter, CustomSessionParameter, Job

    monkeypatch.setattr(cudaq, "has_target", lambda _: False)

    @cudaq.kernel
    def implicit(angle: float) -> None:
        qubits = cudaq.qvector(3)
        rx(angle, qubits[1])
        cx(qubits[1], qubits[2])

    @cudaq.kernel
    def vector(angles: list[float]) -> None:
        qubits = cudaq.qvector(len(angles))
        for i in range(len(angles)):
            rx(angles[i], qubits[i])
        mz(qubits[2])
        mz(qubits[0])

    try:
        with pytest.raises(ValueError, match="Invalid argument"):
            set_target(
                "mqt.ddsim.default", session_parameters={"custom_parameters": {CustomSessionParameter.CUSTOM1: "0"}}
            )
        assert set_target("mqt.ddsim.default") is not None
        # Rounding this half turn to float32 leaves almost a whole number of turns.
        angle = math.tau * 14_592_000 + math.pi
        angles = [0.0, math.pi, angle]
        with pytest.raises(RuntimeError, match=r"`explicit_measurements` is not supported"):
            cudaq.sample(vector, angles, shots_count=1, explicit_measurements=True)

        with patch.object(mlir, "compile_program", wraps=mlir.compile_program) as compile_program:
            assert dict(cudaq.sample(implicit, angle, shots_count=2).items()) == {"011": 2}
            assert dict(cudaq.sample(implicit, angle, shots_count=1).items()) == {"011": 1}
            assert compile_program.call_count == 1

            assert dict(cudaq.sample(vector, angles, shots_count=1).items()) == {"01": 1}
            assert dict(cudaq.sample(vector, [math.pi, 0.0, 0.0], shots_count=1).items()) == {"10": 1}
            assert dict(cudaq.sample(vector, angles, shots_count=1).items()) == {"01": 1}
            assert compile_program.call_count == 3

        device = ddsim.open_device(3)
        with pytest.raises(ValueError, match="already-open"):
            set_target(device, session_parameters={"request_timeout_ms": 100})
        with patch("mqt.core.qdmi.builtin_driver.open_device", side_effect=AssertionError):
            assert set_target(device, job_parameters=ddsim.job_parameters(max_workers=1)) is not None
        del device
        assert dict(cudaq.sample(implicit, angle, shots_count=2).items()) == {"011": 2}
        set_target("mqt.ddsim.default", job_parameters={CustomJobParameter.CUSTOM1: b"unsupported"})
        with pytest.raises(RuntimeError, match="Setting custom parameter: Not supported"):
            cudaq.sample(implicit, angle, shots_count=1)

        # A QDMI wait can succeed even when execution has failed.
        failed = Mock(spec=Job)
        failed.wait.return_value = True
        failed.check.return_value = Job.Status.FAILED
        monkeypatch.setattr(Context, "try_submit", Mock(return_value=failed))
        with pytest.raises(RuntimeError, match=r"QDMI job did not complete successfully .*FAILED"):
            cudaq.sample(implicit, angle, shots_count=16)
        failed.cancel.assert_not_called()

        failed.wait.side_effect = RuntimeError("poll failed")
        failed.cancel.side_effect = RuntimeError("cancel failed")
        with pytest.raises(RuntimeError, match="poll failed"):
            cudaq.sample(implicit, angle, shots_count=1)
        failed.cancel.assert_called_once_with()
    finally:
        cudaq.reset_target()


def test_cudaq_direct_bytecode() -> None:
    """Get version 4 bytecode without requesting a Python copy of the MLIR module."""
    pytest.importorskip("cudaq")
    from mqt.core.plugins._cudaq_endpoint import _quake_bytecode  # ruff: ignore[import-private-name]

    module = Mock(spec_set=["get_mlir_bytecode"])
    assert _quake_bytecode(module) is module.get_mlir_bytecode.return_value
    module.get_mlir_bytecode.assert_called_once_with(desired_version=4)


def test_cudaq_delegates_to_native_target() -> None:
    """Delegate before importing the Python compiler or QDMI modules."""
    cudaq = Mock()
    cudaq.has_target.return_value = True
    path = Path("/devices; one/manifest.qdmi.json")
    with (
        patch.dict(
            sys.modules, {"cudaq": cudaq, "cudaq._experimental": None, "mqt.core.mlir": None, "mqt.core.qdmi": None}
        ),
        patch("mqt.core._qdmi_discovery.discover_qdmi_manifests", side_effect=lambda add: add(path)),
    ):
        with pytest.raises(ValueError, match="native CUDA-Q"):
            set_target("iqm.default", session_parameters={"request_timeout_ms": 100})
        cudaq.set_target.assert_not_called()
        assert set_target("iqm.default", program_format="iqm-json") is None
    (target,) = cudaq.set_target.call_args.args
    options = cudaq.set_target.call_args.kwargs
    assert (target, options["device"], options["program_format"]) == ("qdmi", "iqm.default", "iqm-json")
    encoded = options["__qdmi_manifests"]
    assert encoded.startswith("base64_")
    assert b64decode(encoded[7:], validate=True) == bytes(path)


def test_native_job_parameters() -> None:
    """Forward strings using the native option encoding without coercing typed values."""
    from mqt.core import ddsim
    from mqt.core.qdmi import CustomJobParameter

    cudaq = Mock()
    cudaq.has_target.return_value = True
    with patch.dict(sys.modules, {"cudaq": cudaq}):
        with pytest.raises(ValueError, match="device ID"):
            set_target(ddsim.open_device(1))
        with pytest.raises(TypeError, match="string values"):
            set_target("mqt.ddsim.default", job_parameters=ddsim.job_parameters(max_workers=1))
        cudaq.set_target.assert_not_called()
        value = "base64_value;2\0tail"
        set_target("iqm.default", job_parameters={CustomJobParameter.CUSTOM1: value, CustomJobParameter.CUSTOM2: ""})
    for key, expected in (("job_custom1", value), ("job_custom2", "")):
        encoded = cudaq.set_target.call_args.kwargs[key]
        assert encoded.startswith("base64_")
        assert b64decode(encoded[7:], validate=True) == expected.encode()


def test_cudaq_target_errors() -> None:
    """Report invalid formats and unavailable runtime features at target selection."""
    with pytest.raises(ValueError, match="Unknown QDMI program format"):
        set_target("mqt.ddsim.default", program_format="bad-format")
    with patch.dict(sys.modules, {"cudaq": None}), pytest.raises(ImportError, match=r"mqt-core\[cudaq\]"):
        set_target("mqt.ddsim.default")
    cudaq = Mock()
    cudaq.has_target.return_value = False
    with (
        patch.dict(sys.modules, {"cudaq": cudaq, "cudaq._experimental": None}),
        pytest.raises(ImportError, match="CustomTarget"),
    ):
        set_target("mqt.ddsim.default")
