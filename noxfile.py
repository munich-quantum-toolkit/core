#!/usr/bin/env -S uv run --script --quiet
# Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# /// script
# dependencies = [
#   "nox>=2026.10.20",
#   "mqt-nox~=1.1.0",
# ]
# ///

"""Nox sessions."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import mqt.nox
import nox

nox.needs_version = ">=2026.10.20"
nox.options.default_venv_backend = "uv"
# uv copies files into environments on macOS, and macOS validates every new native library on its
# first load. Hard links let later session environments reuse files that were already validated.
# Linux and Windows already use hard links by default.
os.environ.setdefault("UV_LINK_MODE", "hardlink")

PYTHON_ALL_VERSIONS = ["3.11", "3.12", "3.13", "3.14", "3.15"]


@nox.session(reuse_venv=True, default=True)
def lint(session: nox.Session) -> None:
    """Run the linter."""
    mqt.nox.lint(session)


@nox.session(name="cpp-lint", reuse_venv=True, venv_backend="uv")
def cpp_lint(session: nox.Session) -> None:
    """Reproduce the CI cpp-linter check for changed or all C++ files."""
    all_files = session.posargs == ["--all"]
    if not all_files and (len(session.posargs) > 1 or (session.posargs and session.posargs[0].startswith("-"))):
        session.error("pass --all or at most one diff base")
    diff_base = session.posargs[0] if session.posargs else "origin/main"

    if shutil.which("cmake") is None:
        session.install("cmake")
    if shutil.which("ninja") is None:
        session.install("ninja")
    # Keep this group aligned with cpp-linter-action v3.0.2 and its inputs.
    session.install("--group", "cpp-lint")

    clang_tidy = shutil.which("clang-tidy-23") or shutil.which("clang-tidy")
    if clang_tidy is None:
        session.error("clang-tidy 23 is required")
    llvm_bin = Path(clang_tidy).resolve().parent
    version = session.run(llvm_bin / "clang-tidy", "--version", external=True, silent=True)
    if "version 23." not in (version or ""):
        session.error("clang-tidy 23 is required")

    compiler_env = {
        "CC": str(llvm_bin / "clang"),
        "CXX": str(llvm_bin / "clang++"),
    }
    session.run(
        "cmake",
        "-B",
        "build/cpp-lint",
        "--preset",
        "lint",
        env=compiler_env,
        external=True,
    )
    session.run(
        "cmake",
        "--build",
        "build/cpp-lint",
        "--target",
        "mqt-core-lint-headers",
        env=compiler_env,
        external=True,
    )

    session.run(
        "cpp-linter",
        "--strict=true",
        "--extensions=c,C,cc,cpp,c++,cxx,cu,cuh,h,H,hh,hpp,h++,hxx,inc,inl,ipp,tpp",
        "--style=",
        "--tidy-checks=",
        f"--version={llvm_bin}",
        "--ignore=build|!build/mlir/**|**/include|include|vendor/**|bindings/mlir/Target/Qiskit/SupportedVersions.inc",
        "--thread-comments=false",
        "--step-summary=false",
        "--database=build/cpp-lint",
        "--extra-arg=-std=c++20",
        "--extra-arg=-Wunused-template",
        f"--files-changed-only={'false' if all_files else 'true'}",
        "--lines-changed-only=false",
        *(() if all_files else (f"--diff-base={diff_base}",)),
    )


@nox.session(python=PYTHON_ALL_VERSIONS, reuse_venv=True, default=True)
def tests(session: nox.Session) -> None:
    """Run the test suite."""
    mqt.nox.tests(session, build_isolation=False)
    # Draft PRs run only tests-3.14. Exercise the training inputs there without rebuilding LLVM.
    if session.python == "3.14" and os.getenv("CI"):
        session.run("python", "scripts/pgo/train.py")


def _cudaq_tests(session: nox.Session, *extra_deps: str) -> None:
    mqt.nox.tests(
        session,
        build_isolation=False,
        groups=["test-runner"],
        pytest_args=["-n0", "test/python/plugins/test_cudaq.py"],
        extra_deps=extra_deps,
    )


@nox.session(name="cudaq-compat", python="3.12", reuse_venv=True, default=False)
def cudaq_compat(session: nox.Session) -> None:
    """Test the QDMI target with the first supported CUDA-Q release."""
    _cudaq_tests(session, "cudaq==0.17.0")


@nox.session(name="cudaq-dev", python="/usr/bin/python3", venv_params=["--system-site-packages"], default=False)
def cudaq_dev(session: nox.Session) -> None:
    """Test the QDMI target with the CUDA-Q installed in NVIDIA's nightly image."""
    session.run("python", "-c", "import cudaq; print(cudaq.__version__)")
    _cudaq_tests(session)


@nox.session(python=PYTHON_ALL_VERSIONS, reuse_venv=True, venv_backend="uv", default=True)
def minimums(session: nox.Session) -> None:
    """Test the minimum versions of dependencies."""
    mqt.nox.minimums(session, build_isolation=False)


# Remove the Python 3.11 test of PennyLane Classic and Catalyst 0.15 (#3618).
@nox.session(python=["3.11", "3.14"], reuse_venv=True)
def catalyst(session: nox.Session) -> None:
    """Run the same device tests with each PennyLane and Catalyst pair."""
    mqt.nox.tests(
        session,
        build_isolation=False,
        install_args=["--extra", "catalyst" if session.python == "3.11" else "pennylane2"],
        pytest_args=["-n0", "test/python/plugins/qdmi_pennylane"],
    )


@nox.session(name="catalyst-dev", python="3.14", reuse_venv=True)
def catalyst_dev(session: nox.Session) -> None:
    """Test the latest PennyLane 2 and Catalyst releases from PyPI."""
    mqt.nox.tests(
        session,
        build_isolation=False,
        extra_deps=["--upgrade", "pennylane2"],
        pytest_args=["-n0", "test/python/plugins/qdmi_pennylane"],
    )


@nox.session(reuse_venv=True, venv_backend="uv", python=PYTHON_ALL_VERSIONS)
def qiskit(session: nox.Session) -> None:
    """Test against Qiskit's main branch."""
    mqt.nox.qiskit(session, build_isolation=False)


@nox.session(name="qiskit-compat", python="3.11", reuse_venv=True, venv_backend="uv")
@nox.parametrize("qiskit_minor", ["2.5"])
def qiskit_compat(session: nox.Session, qiskit_minor: str) -> None:
    """Test compiler integration against older supported Qiskit minors."""
    mqt.nox.tests(
        session,
        build_isolation=False,
        extra_deps=[f"qiskit~={qiskit_minor}.0"],
        pytest_args=[
            "test/python/test_mlir_qiskit_translation.py",
            "test/python/test_mlir_qiskit_target.py",
            "test/python/test_mlir_parameter_binding.py",
            "test/python/test_mlir_loops.py",
            "test/python/test_mlir_integer_interchange.py",
        ],
    )


@nox.session(python="3.14", reuse_venv=True)
def docs(session: nox.Session) -> None:
    """Build the docs.

    Use ``--non-interactive`` to avoid serving.
    Pass ``-b linkcheck`` to check links.
    """
    wheel_components = nox.project.load_toml()["tool"]["scikit-build"]["install"]["components"]
    mqt.nox.docs(
        session,
        build_isolation=False,
        install_args=[
            "--config-settings-package",
            "mqt-core:install.targets=mlir-doc",
            "--config-settings-package",
            f"mqt-core:install.components={';'.join(wheel_components)};mqt-core_Development",
            # Reinstall MQT Core because the cached wheel skips the build that generates the MLIR reference pages.
            "--reinstall-package",
            "mqt-core",
        ],
        sphinx_args=["-E", "-W", "-d", "docs/_build/doctrees"],
    )


@nox.session(reuse_venv=True, venv_backend="uv")
def stubs(session: nox.Session) -> None:
    """Generate type stubs for Python bindings using nanobind."""
    mqt.nox.stubs(
        session,
        modules=["mqt.core._core", "mqt.core.bench", "mqt.core.dd", "mqt.core.qdmi", "mqt.core.mlir"],
        stubgen_args=["--pattern-file", "bindings/patterns.txt"],
    )


if __name__ == "__main__":
    nox.main()
