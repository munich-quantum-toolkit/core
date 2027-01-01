#!/usr/bin/env python3
# Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Build and run the documented CMake consumer against the installed wheel."""

# Commands use fixed arguments and the active Python/CMake toolchain.
# ruff: file-ignore[subprocess-without-shell-equals-true, start-process-with-partial-path]

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    """Exercise the installed wheel and reject binaries that still write profiles."""
    source = (Path(__file__).resolve().parents[1] / "docs/cpp_api.md").read_text(encoding="utf-8")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        # Use bundled devices without reading the host's QDMI configuration.
        config = root / "qdmi.json"
        config.write_text('{"schema-version": 1, "qdmi": {"devices": []}}', encoding="utf-8")
        env = os.environ.copy()
        env["MQT_CORE_QDMI_CONFIG_FILE"] = str(config)
        env["MQT_CORE_QDMI_MANIFEST_DIRS"] = ""
        env.pop("MQT_CORE_QDMI_CONFIG_JSON", None)
        env["LLVM_PROFILE_FILE"] = str(root / "%p-%m.profraw")
        prefix = subprocess.check_output([sys.executable, "-m", "mqt.core", "--cmake-dir"], text=True, env=env).strip()
        for language, filename in (("cpp", "main.cpp"), ("cmake", "CMakeLists.txt")):
            code = source.split(f"```{language}\n", 1)[1].split("\n```", 1)[0]
            if language == "cmake":
                code = "set(CMAKE_DISABLE_FIND_PACKAGE_LLVM TRUE)\n" + code
                code += "\nadd_test(NAME compiler COMMAND MQT::mqt-core --version)\n"
                code += "add_test(NAME benchmark COMMAND MQT::mqt-core bench list)\n"
                code += "set_tests_properties(qdmi-runtime compiler benchmark PROPERTIES TIMEOUT 60)\n"
            (root / filename).write_text(code, encoding="utf-8")
        subprocess.run(
            [
                "cmake",
                "-S",
                directory,
                "-B",
                str(root / "build"),
                f"-DCMAKE_PREFIX_PATH={prefix}",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            check=True,
        )
        subprocess.run(["cmake", "--build", str(root / "build"), "--config", "Release"], check=True)
        # The C++ consumer loads only DDSIM. Exercise the SC device in the extension process.
        probe = "from mqt.core import mlir, qdmi; qdmi.Session().get_device('mqt.sc.ibm.heron')"
        subprocess.run([sys.executable, "-c", probe], check=True, env=env)
        subprocess.run(
            ["ctest", "--test-dir", str(root / "build"), "-C", "Release", "--output-on-failure", "--no-tests=error"],
            check=True,
            env=env,
        )
        if any(root.glob("*.profraw")):
            sys.exit("The wheel still contains PGO instrumentation")


if __name__ == "__main__":
    main()
