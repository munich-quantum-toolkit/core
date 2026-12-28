# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Exercise hooks in a checkout without an installed SDK."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.repository_hooks, pytest.mark.usefixtures("checkout")]

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "scripts/check_sources.py"
SYNC = ROOT / "scripts/sync_versions.py"
COMMIT = ROOT / "scripts/check_commit_message.py"


def _run(*args: str | Path, ok: bool = True, stdin: str = "") -> str:
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        args, input=stdin, text=True, capture_output=True, check=False
    )
    assert result.returncode == (0 if ok else 1), result
    return result.stdout.strip() if ok else result.stdout + result.stderr


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate Git from the outer hook and the real index."""
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith(("GIT_", "PRE_COMMIT_")):
            monkeypatch.delenv(key)
    _run("git", "init", "-q")
    monkeypatch.setenv("PRE_COMMIT_FROM_REF", _run("git", "write-tree"))


def _stage(*paths: Path) -> str:
    _run("git", "add", *paths)
    return _run("git", "write-tree")


def test_added_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the selected tree even when both the index and checkout have moved on."""
    source = Path("new file.cpp")
    legacy = b"std::size_t old;\r\nsize_t count;\r\n"
    source.write_bytes(legacy)
    monkeypatch.setenv("PRE_COMMIT_FROM_REF", _stage(source))
    literal = b'auto ir = R"mlir(\n(void)example();\n)mlir";\n/*\nstd::size_t example;\n*/\n'
    source.write_bytes(legacy + literal + b'#include "qiskit.h"\n(void)f(n);\n')
    sibling = Path("sibling.cpp")
    sibling.write_bytes(b"void run(mlir::ModuleOp module);")
    head = _stage(source, sibling)
    for _ in range(2):
        _run(sys.executable, "-S", SOURCES, "--fix", source)
        assert source.read_bytes() == legacy + literal + b"#include <qiskit.h>\nstatic_cast<void>(f(n));\n"
    sibling.write_bytes(b"// unrelated work\n")
    _stage(source, sibling)
    monkeypatch.setenv("PRE_COMMIT_TO_REF", head)
    errors = _run(sys.executable, SOURCES, "--fix", source, sibling, ok=False)
    assert "use static_cast" in errors
    assert "sibling.cpp:1: name the MLIR handle moduleOp" in errors
    assert sibling.read_bytes() == b"// unrelated work\n"
    assert b"#include <qiskit.h>" in source.read_bytes()


def test_session() -> None:
    """A failed request must not stop later repairs or leak diagnostics."""
    source = Path("source.cpp")
    source.write_bytes(b"(void)f();\n")
    header = Path("src/sample.h")
    header.parent.mkdir()
    header.write_bytes(b"// #pragma once\nTEST_F(Bad, Place) {}\n")
    _stage(header, source)
    paths = f"missing.cpp\n{header.as_posix()}\n{source}\n"
    output = _run(sys.executable, SOURCES, "--fix", "--stdin", stdin=paths, ok=False)
    missing, invalid, valid = map(json.loads, output.splitlines())
    assert "missing.cpp" in missing[0]
    assert "#pragma once" in invalid[0]
    assert "GoogleTest" in invalid[1]
    assert valid == []
    assert source.read_bytes() == b"static_cast<void>(f());\n"


def test_mlir() -> None:
    """Only default parsing of the same unmodified module makes verification redundant."""
    unit = Path("mlir/unittests/example.cpp")
    unit.parent.mkdir(parents=True)
    parser = b"auto m = parseSourceString<ModuleOp>(source, &ctx);\nASSERT_TRUE(m);\n"
    verify = b"ASSERT_TRUE(succeeded(verify(*m)));\n"
    unchanged = (
        b"const auto type = dyn_cast<IntegerType>(t);\nconst auto& ref = op.getDefiningOp<BarOp>();\n"
        b"const auto attr = dyn_cast<BarOp>(op).getAttr();\n// NOLINTNEXTLINE(readability-foo)\n"
        b'auto example = R"(\n  const auto foo = dyn_cast<BarOp>(op);\n// NOLINT\n'
        + parser
        + verify
        + b')";\n'
        + parser.replace(b"&ctx", b"config")
        + verify
        + parser
        + b"change(m);\n"
        + verify
    )
    unit.write_bytes(unchanged + parser + verify + b"/// @brief Test.\nx(); // NOLINT (readability-foo)\n")
    _stage(unit)
    assert _run(sys.executable, SOURCES, unit, ok=False).count("already verifies") == 1
    for _ in range(2):
        _run(sys.executable, SOURCES, "--fix", unit)
        assert unit.read_bytes() == unchanged + parser + b"/// Test.\nx(); // NOLINT(readability-foo)\n"


def test_diagnostics() -> None:
    """Changing member constness or C++ name lookup needs a human."""
    unit = Path("mlir/example.cpp")
    unit.parent.mkdir()
    code = (
        b'#include <sstream>\n#include "dir/../x.h"\n/** bad */\n// NOLINT\n'
        b"void f(mlir::TypedValue<T> const v, const Operation* op);\n"
        b"struct X {\n  const mlir::Value key = foo;\n};\n"
        b"  const auto b = a.getDefiningOp<test::BarOp>();\n  const auto c = dyn_cast<FooOp>(op);\n"
        b"namespace local { size_t n; }\nstd::size_t n;\n"
    )
    unit.write_bytes(code)
    _stage(unit)
    errors = _run(sys.executable, SOURCES, "--fix", unit, ok=False)
    assert errors.count("copy MLIR handles") == 5
    assert all(
        word in errors for word in ("C typedefs", "LLVM streams", "include roots", "documentation", "clang-tidy")
    )
    assert unit.read_bytes() == code


def test_links() -> None:
    """Preserve arXiv sections and historical release notes."""
    guide = Path("docs/papers.md")
    guide.parent.mkdir()
    section = b"[section](https://arxiv.org/html/2401.12345#S2)\r\n"
    guide.write_bytes(section + b"[paper](https://arxiv.org/pdf/2401.12345v2.pdf)\r\n")
    _run(sys.executable, SOURCES, "--fix", guide)
    assert guide.read_bytes() == section + b"[paper](https://arxiv.org/abs/2401.12345v2)\r\n"
    log = Path("CHANGELOG.md")
    log.write_bytes(
        b"## [4.3.0]\n([#3], [#1])\n## [3.0.0]\n([#5], [#4])\n"
        b"[#1]: https://github.com/munich-quantum-toolkit/core/pull/1\n"
    )
    errors = _run(sys.executable, SOURCES, log, ok=False)
    assert "ascending" in errors
    assert "link for [#3]" in errors
    assert errors.count("link for") == 1


def test_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate all pins before writing either file. Ranges are read-only."""
    docker = Path(".devcontainer/Dockerfile")
    guide = Path("docs/installation.md")
    setup = Path("cmake/SetupMLIR.cmake")
    project = Path("pyproject.toml")
    for path in (docker, guide, setup):
        path.parent.mkdir()
    url = "https://github.com/munich-quantum-software/setup-mlir/archive/"
    setup.write_text(f'set(MQT_CORE_MLIR_VERSION "23.1.8")\n{url}{"1" * 40}.tar.gz', encoding="utf-8")
    project.write_bytes(b'[tool.uv]\nrequired-version = ">=0.10.0"\n')
    stale = f"COPY --from=ghcr.io/astral-sh/uv:0.9.9 /uv .\n{url}{'0' * 40}.tar.gz\nsetup-mlir.sh -v 0.0.0 -p .\n"
    docker.write_text(stale, encoding="utf-8")
    row = b"| `MQT_CORE_MLIR_VERSION` | `0.0.0` |\n"
    guide.write_bytes(row)
    head = _stage(docker, guide, setup, project)
    guide.write_bytes(row * 2)
    assert "exactly one" in _run(sys.executable, SYNC, ok=False)
    assert docker.read_text(encoding="utf-8") == stale
    guide.write_bytes(row)
    _run(sys.executable, SYNC)
    current = stale.replace("0" * 40, "1" * 40).replace("0.0.0", "23.1.8").replace("0.9.9", "0.10.0")
    assert docker.read_text(encoding="utf-8") == current
    assert guide.read_bytes() == row.replace(b"0.0.0", b"23.1.8")
    monkeypatch.setenv("PRE_COMMIT_TO_REF", head)
    assert "sync-versions" in _run(sys.executable, SYNC, ok=False)
    assert docker.read_text(encoding="utf-8") == current


@pytest.mark.parametrize(
    ("subject", "problem"), [("x" * 73, "72"), ("Title.", "period"), ("Title\nBody", "blank line")]
)
def test_commit(subject: str, problem: str) -> None:
    """Reject malformed subjects at commit time."""
    message = Path("COMMIT_EDITMSG")
    message.write_text(subject, encoding="utf-8")
    assert problem in _run(sys.executable, COMMIT, message, ok=False)
