# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Launch the native MQT Core command."""

from __future__ import annotations

__lazy_modules__ = {"importlib.metadata", "mqt.core._qdmi_discovery", "pathlib", "subprocess", "typing"}

import os
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from typing import NoReturn

from mqt.core._qdmi_discovery import discover_qdmi_manifests


def main() -> NoReturn:
    """Run a bundled MQT Core command."""
    command = sys.argv[1] if len(sys.argv) > 1 else None
    native = {None, "bench", "run", "simulate", "--help", "--version", "--include-dir", "--cmake-dir"}
    if command not in native:
        # Importing the compiler registers installed QDMI manifests in this process.
        from mqt.core.mlir import _run_compiler  # ruff: ignore[import-outside-top-level] - Only compiler commands load bindings.

        arguments = sys.argv[1:]
        sys.exit(_run_compiler(arguments if command == "compile" else ["compile", *arguments]))

    package = distribution("mqt-core")
    if sys.argv[1:] == ["--version"]:
        sys.stdout.write(f"{package.version}\n")
        sys.exit(0)

    suffix = ".exe" if sys.platform == "win32" else ""
    executable = Path(str(package.locate_file(f"mqt/core/bin/mqt-core{suffix}")))
    arguments = [str(executable), *sys.argv[1:]]
    if command in {"run", "simulate"}:
        manifests: list[str] = []
        discover_qdmi_manifests(lambda path: manifests.append(f"--qdmi-discovered-manifest={path}"))
        arguments[2:2] = manifests
    if sys.platform == "win32":
        # Windows exec exits the launcher without waiting for the native tool.
        sys.exit(subprocess.run(arguments, check=False).returncode)  # ruff: ignore[subprocess-without-shell-equals-true]
    os.execv(executable, arguments)  # ruff: ignore[start-process-with-no-shell]


if __name__ == "__main__":
    main()
