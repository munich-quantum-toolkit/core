#!/usr/bin/env python3
# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

"""Keep the development container and installation guide in sync with the build."""

from __future__ import annotations

import os
import re
import sys
import tomllib
from pathlib import Path

from check_sources import read_sources


def _main() -> None:
    setup = "cmake/SetupMLIR.cmake"
    docker = ".devcontainer/Dockerfile"
    guide = "docs/installation.md"
    target = os.environ.get("PRE_COMMIT_TO_REF")
    files = read_sources([setup, docker, guide, "pyproject.toml"], target)
    original = files.copy()

    def _field(path: str, pattern: str) -> re.Match[str]:
        matches = list(re.finditer(pattern, files[path], re.MULTILINE))
        if len(matches) != 1:
            sys.exit(f"{path}: expected exactly one match for {pattern}")
        return matches[0]

    def _sync(path: str, pattern: str, value: str) -> None:
        start, end = _field(path, pattern).span(1)
        files[path] = files[path][:start] + value + files[path][end:]

    version = r"(\d+\.\d+\.\d+)"
    archive = r"https://github\.com/munich-quantum-software/setup-mlir/archive/([0-9a-f]{40})\.tar\.gz"
    sdk = _field(setup, rf'^set\(MQT_CORE_MLIR_VERSION\s+"{version}"')[1]
    _sync(docker, archive, _field(setup, archive)[1])
    _sync(docker, rf"setup-mlir\.sh -v {version}\s", sdk)
    _sync(guide, rf"^\| `MQT_CORE_MLIR_VERSION`\s*\| `{version}`", sdk)

    minimum = tomllib.loads(files["pyproject.toml"])["tool"]["uv"]["required-version"]
    if not re.fullmatch(rf">={version}", minimum):
        sys.exit(f"Expected a uv minimum version, got {minimum}")
    image = rf"^COPY --from=ghcr\.io/astral-sh/uv:{version}\s"
    if tuple(map(int, _field(docker, image)[1].split("."))) < tuple(map(int, minimum[2:].split("."))):
        _sync(docker, image, minimum[2:])

    for name in (docker, guide):
        if files[name] != original[name]:
            if target is not None:
                sys.exit(f"{name}: run the sync-versions hook")
            Path(name).write_bytes(files[name].encode())


if __name__ == "__main__":
    _main()
