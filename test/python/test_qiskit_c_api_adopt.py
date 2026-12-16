# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for restartable Qiskit C API adoption."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from packaging.version import Version
from qiskit_support import supports_qiskit_translation

if TYPE_CHECKING:
    from types import ModuleType

pytestmark = pytest.mark.qiskit_c_api

if sys.version_info < (3, 14):
    pytest.skip("the Qiskit C API adoption script requires Python 3.14", allow_module_level=True)

SCRIPT = Path(__file__).parents[2] / "scripts" / "qiskit_c_api_adopt.py"


@pytest.fixture(scope="module")
def adopt() -> ModuleType:
    """Load the Qiskit C API adoption script.

    Returns:
        The adoption module from the source checkout.
    """
    spec = importlib.util.spec_from_file_location("qiskit_c_api_adopt", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "snapshot", sorted((SCRIPT.parents[1] / "vendor" / "qiskit-c-api").glob("[0-9]*")), ids=lambda path: path.name
)
def test_vendored_snapshot_matches_provenance(snapshot: Path) -> None:
    """Keep mutation-disabled vendored headers byte-identical to provenance."""
    provenance = json.loads((snapshot / "PROVENANCE.json").read_text())

    actual_files = {"LICENSE"} | {
        path.relative_to(snapshot).as_posix() for path in (snapshot / "include").rglob("*") if path.is_file()
    }
    assert actual_files == set(provenance["files"])
    for relative, expected in provenance["files"].items():
        assert hashlib.sha256((snapshot / relative).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("prefix", ["qiskit/include/", "qiskit/capi/include/"])
def test_write_vendor_tree_reuses_only_exact_generated_content(
    adopt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """Reuse matching recorded content and reject changes to those files."""
    root = tmp_path / "repository"
    vendor_root = root / "vendor" / "qiskit-c-api"
    vendor_root.mkdir(parents=True)
    monkeypatch.setattr(adopt, "VENDOR_ROOT", vendor_root)

    wheel = tmp_path / "qiskit.whl"
    headers = {
        f"{prefix}qiskit.h": "",
        f"{prefix}qiskit/version.h": '#define QISKIT_VERSION "2.6.0"\n',
        f"{prefix}qiskit/funcs.h": "QkThing qk_thing(void);\n",
        f"{prefix}qiskit/funcs_py.h": "",
        f"{prefix}qiskit/funcs_py_generated.h": ("#define qk_thing (*(QkThing(*)())(_Qk_API_Test[1]))\n"),
        f"{prefix}qiskit/types.h": "typedef int QkThing;\n",
        "qiskit-2.6.0.dist-info/licenses/LICENSE.txt": "Apache-2.0\n",
    }
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, contents in headers.items():
            archive.writestr(name, contents)
    artifact = {
        "filename": wheel.name,
        "digests": {"sha256": "wheel-hash"},
        "url": "https://example.invalid/qiskit.whl",
    }

    target = adopt.write_vendor_tree("2.6.0", wheel, artifact)
    expected = adopt.directory_contents(target)
    equivalent_artifact = {
        "filename": "qiskit-2.6.0-cp314-manylinux.whl",
        "digests": {"sha256": "platform-wheel-hash"},
        "url": "https://example.invalid/qiskit-manylinux.whl",
    }
    assert adopt.write_vendor_tree("2.6.0", wheel, equivalent_artifact) == target
    assert adopt.directory_contents(target) == expected

    (target / "UNTRACKED.txt").write_text("local note\n")
    assert adopt.write_vendor_tree("2.6.0", wheel, equivalent_artifact) == target

    (target / "LICENSE").write_text("modified\n")
    with pytest.raises(RuntimeError, match="does not match the vendored content"):
        adopt.write_vendor_tree("2.6.0", wheel, artifact)

    (target / "LICENSE").write_bytes(b"Apache-2.0\n")

    headers[f"{prefix}qiskit/version.h"] = '#define QISKIT_VERSION "2.5.0"\n'
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, contents in headers.items():
            archive.writestr(name, contents)
    with pytest.raises(RuntimeError, match="do not embed the requested Qiskit version"):
        adopt.write_vendor_tree("2.6.0", wheel, artifact)


def test_download_wheel_rejects_http_before_network_access(
    adopt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject transport without TLS before opening a connection."""
    monkeypatch.setattr(adopt.urllib.request, "urlopen", lambda *_args, **_kwargs: pytest.fail("network used"))
    artifact = {
        "url": "http://example.invalid/qiskit.whl",
        "digests": {"sha256": hashlib.sha256(b"wheel").hexdigest()},
    }

    with pytest.raises(RuntimeError, match="requires an HTTPS URL"):
        adopt.download_wheel(artifact, tmp_path / "qiskit.whl")


def test_download_wheel_rejects_hash_mismatch_and_removes_staging(
    adopt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not publish or retain a wheel that fails provenance verification."""
    monkeypatch.setattr(adopt.urllib.request, "urlopen", lambda *_args, **_kwargs: BytesIO(b"wheel"))
    artifact = {
        "url": "https://example.invalid/qiskit.whl",
        "digests": {"sha256": hashlib.sha256(b"different").hexdigest()},
    }
    destination = tmp_path / "qiskit.whl"

    with pytest.raises(RuntimeError, match="does not match its PyPI SHA-256"):
        adopt.download_wheel(artifact, destination)

    assert not destination.exists()
    assert not destination.with_suffix(".whl.part").exists()


def test_translation_registration_is_idempotent_and_detects_conflicts(
    adopt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume before or after registration without duplicating generated state."""
    root = tmp_path / "repository"
    translation_dir = root / "bindings" / "mlir" / "Target" / "Qiskit"
    translation_dir.mkdir(parents=True)
    template = translation_dir / "QiskitMinor.cpp.in"
    template.write_text("@QISKIT_FACTORY@\n")
    registry = translation_dir / "SupportedVersions.inc"
    registry.write_text("// translations\n")
    monkeypatch.setattr(adopt, "ROOT", root)
    monkeypatch.setattr(adopt, "TRANSLATION_TEMPLATE", template)
    monkeypatch.setattr(adopt, "REGISTRY", registry)

    version = Version("2.6.0")
    adopt.register_translation(version)
    adopt.register_translation(version)

    destination, source, registration = adopt.translation_artifacts(version)
    assert destination.read_text() == source
    assert registry.read_text().count(registration) == 1

    destination.write_text("conflicting source\n")
    with pytest.raises(RuntimeError, match="not the generated source"):
        adopt.register_translation(version)


def test_translation_registration_preserves_patch_minimum(
    adopt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep later patch adoptions from widening support to earlier releases."""
    translation_dir = tmp_path / "bindings" / "mlir" / "Target" / "Qiskit"
    translation_dir.mkdir(parents=True)
    template = translation_dir / "QiskitMinor.cpp.in"
    template.write_text("@QISKIT_FACTORY@\n")
    monkeypatch.setattr(adopt, "TRANSLATION_TEMPLATE", template)

    _, _, registration = adopt.translation_artifacts(Version("2.6.2"))

    assert registration == 'MQT_QISKIT_VERSION(6, 2, 2.6.2, ">=2.6.2,<3.0.0")'


def test_restartable_worktree_rejects_unrelated_changes(
    adopt: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Permit exact interrupted-run artifacts but retain clean-worktree isolation."""
    root = tmp_path / "repository"
    translation_dir = root / "bindings" / "mlir" / "Target" / "Qiskit"
    translation_dir.mkdir(parents=True)
    template = translation_dir / "QiskitMinor.cpp.in"
    template.write_text("@QISKIT_FACTORY@\n")
    registry = translation_dir / "SupportedVersions.inc"
    registry.write_text("// translations\n")
    vendor_root = root / "vendor" / "qiskit-c-api"
    vendor_root.mkdir(parents=True)
    monkeypatch.setattr(adopt, "ROOT", root)
    monkeypatch.setattr(adopt, "TRANSLATION_TEMPLATE", template)
    monkeypatch.setattr(adopt, "REGISTRY", registry)
    monkeypatch.setattr(adopt, "VENDOR_ROOT", vendor_root)

    git = shutil.which("git")
    assert git is not None

    def run_git(*arguments: str) -> None:
        subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [git, *arguments], cwd=root, check=True, timeout=30
        )

    run_git("init", "-q")
    run_git("config", "user.name", "Test")
    run_git("config", "user.email", "test@example.com")
    run_git("config", "commit.gpgsign", "false")
    run_git("add", ".")
    run_git("commit", "-qm", "fixture")

    version = Version("2.6.0")
    adopt.register_translation(version)
    adopt.require_restartable_worktree(git, version)

    (root / "unrelated.txt").write_text("user change\n")
    with pytest.raises(RuntimeError, match="unrelated worktree changes"):
        adopt.require_restartable_worktree(git, version)


def test_registered_minor_test_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A newly registered minor executes the same shipping translation suite."""
    original_read = Path.read_text

    def read_text(
        path: Path, encoding: str | None = None, errors: str | None = None, newline: str | None = None
    ) -> str:
        if path.name == "SupportedVersions.inc":
            return 'MQT_QISKIT_VERSION(6, 0, 2.6.0, ">=2.6.0,<3.0.0")\n'
        return original_read(path, encoding=encoding, errors=errors, newline=newline)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert supports_qiskit_translation("2.6.0")
    assert not supports_qiskit_translation("2.5.2")
    assert not supports_qiskit_translation("2.6.0rc1")
    assert supports_qiskit_translation("2.7.0.dev0")
    assert not supports_qiskit_translation("3.0.0.dev0")


def test_shipping_adapter_test_selection() -> None:
    """Exercise future development releases with the shipping adapters."""
    assert supports_qiskit_translation("2.6.0rc1")
    assert supports_qiskit_translation("2.99.0.dev0+downstream")
    assert not supports_qiskit_translation("2.5.0rc1")
    assert not supports_qiskit_translation("3.0.0.dev0")
