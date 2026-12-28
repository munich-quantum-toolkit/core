#!/usr/bin/env python3
# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Train a new profile for the interpreter about to build a release wheel."""

# Only invoke build tools and the installed CLI with fixed arguments or local paths.
# ruff: file-ignore[subprocess-without-shell-equals-true, start-process-with-partial-path]

from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    """Let cibuildwheel build and repair only the final, profile-guided wheel."""
    os.chdir(Path(__file__).resolve().parents[2])
    tools = Path("build/toolchain")
    cmake = os.environ.get("CMAKE_EXECUTABLE", "cmake")
    subprocess.run([cmake, "-S", "scripts/pgo/tools", "-B", tools, "-G", "Ninja"], check=True)
    subprocess.run([cmake, "--build", tools], check=True)

    profile = tools / "wheel.profdata"
    profile.unlink(missing_ok=True)
    with TemporaryDirectory() as output:
        subprocess.run(
            [
                "uv",
                "build",
                "--wheel",
                "--python",
                sys.executable,
                "--no-build-isolation",
                "--out-dir",
                output,
                "-Ccmake.define.LLVM_BUILD_INSTRUMENTED=IR",
            ],
            check=True,
            env={**os.environ, "LLVM_PROFILE_FILE": os.devnull},
        )
        (wheel,) = Path(output).glob("*.whl")
        # Qiskit publishes wheels for the GIL build except on Windows ARM64.
        qiskit = not sysconfig.get_config_var("Py_GIL_DISABLED") and sysconfig.get_platform() != "win-arm64"
        # Give each process and binary its own file. Temporal profiles cannot merge in place.
        raw = Path(output) / "raw"
        subprocess.run(
            [
                "uv",
                "run",
                "--no-project",
                "--isolated",
                "--python",
                sys.executable,
                "--with",
                "numpy",
                "--with",
                f"{wheel}[qiskit]" if qiskit else str(wheel),
                "python",
                "scripts/pgo/train.py",
            ],
            check=True,
            env={**os.environ, "LLVM_PROFILE_FILE": str(raw / "%p-%m.profraw")},
        )
        # Use the compiler's reader for compressed profiles on Windows and macOS.
        profdata = tools / ("sdk" if sys.platform == "linux" else "clang") / "bin/llvm-profdata"
        subprocess.run([profdata, "merge", raw, "-o", profile], check=True)


if __name__ == "__main__":
    main()
