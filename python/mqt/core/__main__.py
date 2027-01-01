# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Launch the native MQT Core command."""

from __future__ import annotations

# Load only the dependencies of the selected command.
# ruff: file-ignore[import-outside-top-level]
__lazy_modules__ = {"typing"}

import os
import sys
from typing import NoReturn


def main() -> NoReturn:
    """Run a bundled MQT Core command."""
    command = sys.argv[1] if len(sys.argv) > 1 else None
    native = {None, "bench", "run", "simulate", "--help", "--version", "--include-dir", "--cmake-dir"}
    if command not in native:
        arguments = sys.argv[1:]
        # The public module registers providers. LLVM also accepts -qdmi-* and response files.
        if any(arg.startswith(("-qdmi-", "--qdmi-", "@")) for arg in arguments):
            from mqt.core import mlir
        else:
            from mqt.core._core import mlir

        if command != "compile":
            arguments.insert(0, "compile")
        sys.exit(mlir._run_compiler(arguments))  # ruff: ignore[private-member-access] - Internal CLI entry point.

    from importlib.metadata import distribution
    from pathlib import Path

    package = distribution("mqt-core")
    if sys.argv[1:] == ["--version"]:
        sys.stdout.write(f"{package.version}\n")
        sys.exit(0)

    suffix = ".exe" if sys.platform == "win32" else ""
    executable = Path(str(package.locate_file(f"mqt/core/bin/mqt-core{suffix}")))
    arguments = [str(executable), *sys.argv[1:]]
    if command in {"run", "simulate"}:
        from mqt.core._qdmi_discovery import discover_qdmi_manifests

        manifests: list[str] = []
        discover_qdmi_manifests(lambda path: manifests.append(f"--qdmi-discovered-manifest={path}"))
        arguments[2:2] = manifests
    if sys.platform == "win32":
        import subprocess

        # Windows exec exits the launcher without waiting for the native tool.
        sys.exit(subprocess.run(arguments, check=False).returncode)  # ruff: ignore[subprocess-without-shell-equals-true]
    os.execv(executable, arguments)  # ruff: ignore[start-process-with-no-shell]


if __name__ == "__main__":
    main()
