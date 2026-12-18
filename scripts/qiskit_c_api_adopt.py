#!/usr/bin/env -S uv run --script --quiet
# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "nanobind~=3.1.0",
#   "packaging>=24",
#   "pytest>=9.0.1",
#   "pytest-xdist>=3.8.0",
#   "scikit-build-core>=1.2",
# ]
# ///

"""Prepare one released Qiskit C API minor for compiler translation."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import operator
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = ROOT / "vendor" / "qiskit-c-api"
REGISTRY = ROOT / "bindings" / "mlir" / "Target" / "Qiskit" / "SupportedVersions.inc"
TRANSLATION_TEMPLATE = ROOT / "bindings" / "mlir" / "Target" / "Qiskit" / "QiskitMinor.cpp.in"
LOGGER = logging.getLogger(__name__)
BUILD_TIMEOUT = 3600
GIT_TIMEOUT = 30
NETWORK_TIMEOUT = 30

type JsonObject = dict[str, Any]


def run(
    *command: str,
    env: dict[str, str] | None = None,
    timeout: int = BUILD_TIMEOUT,
) -> None:
    """Run one checked subprocess and echo it for an auditable session log."""
    LOGGER.info("$ %s", shlex.join(command))
    # The executable and literal arguments are maintained in this script, not
    # derived from untrusted input.
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        command, cwd=ROOT, env=env, check=True, timeout=timeout
    )


def compatible_wheel(release: JsonObject) -> JsonObject:
    """Select the published wheel matching the maintenance interpreter.

    Returns:
        The deterministic compatible wheel entry from the PyPI response.

    Raises:
        RuntimeError: If the release has no compatible binary wheel.
    """
    supported = set(sys_tags())
    candidates: list[JsonObject] = []
    for artifact in release["urls"]:
        filename = artifact["filename"]
        if artifact["packagetype"] != "bdist_wheel":
            continue
        _, _, _, wheel_tags = parse_wheel_filename(filename)
        if supported.intersection(wheel_tags):
            candidates.append(artifact)
    if not candidates:
        msg = "released Qiskit has no wheel compatible with this interpreter"
        raise RuntimeError(msg)
    return min(candidates, key=operator.itemgetter("filename"))


def directory_contents(root: Path) -> dict[Path, bytes]:
    """Read a directory as relative paths and exact file contents.

    Returns:
        The directory's regular files, keyed by relative path.
    """
    return {path.relative_to(root): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def vendored_files(root: Path) -> dict[Path, bytes]:
    """Read the files covered by the snapshot provenance.

    Returns:
        The recorded vendored files, keyed by relative path.

    Raises:
        RuntimeError: If the provenance is missing or malformed.
    """
    provenance_path = root / "PROVENANCE.json"
    if not provenance_path.is_file():
        msg = f"vendored snapshot has no provenance: {root}"
        raise RuntimeError(msg)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    files = provenance.get("files")
    if not isinstance(files, dict) or not all(isinstance(path, str) for path in files):
        msg = f"vendored snapshot has invalid file provenance: {root}"
        raise RuntimeError(msg)
    paths = {Path(path) for path in files}
    contents = directory_contents(root)
    if any(path not in contents for path in paths):
        msg = f"vendored snapshot is missing recorded content: {root}"
        raise RuntimeError(msg)
    return {path: contents[path] for path in paths}


def atomic_write_text(path: Path, text: str) -> None:
    """Replace one text file without exposing partial contents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(text)
        temporary = Path(stream.name)
    temporary.replace(path)


def populate_vendor_tree(target: Path, version: str, wheel: Path, artifact: JsonObject) -> None:
    """Populate a fresh directory from one exact wheel.

    Raises:
        RuntimeError: If the wheel does not contain the required exact release files.
    """
    target.mkdir(parents=True)
    hashes: dict[str, str] = {}
    with zipfile.ZipFile(wheel) as archive:
        prefix = "qiskit/capi/include/" if "qiskit/capi/include/qiskit.h" in archive.namelist() else "qiskit/include/"
        header_names = sorted(name for name in archive.namelist() if name.startswith(prefix) and name.endswith(".h"))
        if f"{prefix}qiskit.h" not in header_names:
            msg = "wheel does not contain Qiskit C API headers"
            raise RuntimeError(msg)
        for archive_name in header_names:
            data = archive.read(archive_name)
            relative = Path(archive_name.removeprefix(prefix))
            destination = target / "include" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            hashes[str(Path("include") / relative)] = hashlib.sha256(data).hexdigest()
        licenses = sorted(
            name
            for name in archive.namelist()
            if ".dist-info/licenses/" in name and Path(name).name.startswith("LICENSE")
        )
        if not licenses:
            msg = "wheel does not contain its license text"
            raise RuntimeError(msg)
        license_text = archive.read(licenses[0])
        (target / "LICENSE").write_bytes(license_text)
        hashes["LICENSE"] = hashlib.sha256(license_text).hexdigest()

    version_header = (target / "include" / "qiskit" / "version.h").read_text(encoding="utf-8")
    embedded_match = re.search(r'^#define QISKIT_VERSION "([^"]+)"$', version_header, re.MULTILINE)
    if embedded_match is None or embedded_match.group(1) != version:
        msg = "wheel C API headers do not embed the requested Qiskit version"
        raise RuntimeError(msg)
    embedded_version = embedded_match.group(1)

    provenance = {
        "component": "Qiskit C API headers",
        "embedded_version": embedded_version,
        "license": "Apache-2.0",
        "qiskit_version": version,
        "source": {
            "filename": artifact["filename"],
            "sha256": artifact["digests"]["sha256"],
            "url": artifact["url"],
        },
        "files": hashes,
    }
    atomic_write_text(target / "PROVENANCE.json", json.dumps(provenance, indent=2, sort_keys=True) + "\n")


def write_vendor_tree(version: str, wheel: Path, artifact: JsonObject) -> Path:
    """Create or verify a vendored C API snapshot from a compatible wheel.

    Returns:
        The matching versioned vendor directory.

    Raises:
        RuntimeError: If recorded content differs or the wheel is incomplete.
    """
    target = VENDOR_ROOT / version
    VENDOR_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mqt-qiskit-vendor-", dir=VENDOR_ROOT) as temporary:
        expected = Path(temporary) / version
        populate_vendor_tree(expected, version, wheel, artifact)
        if target.exists():
            if vendored_files(target) != vendored_files(expected):
                msg = f"existing vendor directory does not match the vendored content: {target}"
                raise RuntimeError(msg)
            LOGGER.info("Reusing matching vendored Qiskit C API snapshot: %s", target)
            return target
        expected.replace(target)
        return target


def build_and_test(build_dir: Path) -> None:
    """Build a clean binding and run the focused translation tests."""
    env = os.environ.copy()
    env["SKBUILD_BUILD_DIR"] = str(build_dir)
    run(
        "uv",
        "pip",
        "install",
        "--python",
        sys.executable,
        "--reinstall",
        "--refresh",
        "--no-build-isolation",
        ".",
        env=env,
    )
    run(
        sys.executable,
        "-m",
        "pytest",
        "-n0",
        "-q",
        "test/python/test_mlir_qiskit_translation.py",
        "test/python/test_mlir_loops.py",
        "test/python/test_mlir_integer_interchange.py",
        env=env,
    )


def translation_artifacts(version: Version) -> tuple[Path, str, str]:
    """Return the generated translation path, contents, and registration."""
    _, minor, patch = version.release
    suffix = f"2_{minor}"
    supported_range = f">={version},<3.0.0"
    registration = f'MQT_QISKIT_VERSION({minor}, {patch}, {version}, "{supported_range}")'
    source = TRANSLATION_TEMPLATE.read_text(encoding="utf-8").replace("@QISKIT_FACTORY@", f"createQiskit{suffix}")
    return TRANSLATION_TEMPLATE.with_name(f"Qiskit{suffix}.cpp"), source, registration


def register_translation(version: Version) -> None:
    """Create or verify one reviewed-minor TU and its registration.

    Raises:
        RuntimeError: If existing generated state is inconsistent.
    """
    minor = version.minor
    destination, source, registration = translation_artifacts(version)
    current = REGISTRY.read_text(encoding="utf-8")
    existing = re.search(rf"^MQT_QISKIT_VERSION\({minor},.*$", current, re.MULTILINE)
    if existing is not None and existing.group(0) != registration:
        msg = f"Qiskit 2.{minor} has a conflicting translation registration"
        raise RuntimeError(msg)
    if destination.exists():
        if destination.read_text(encoding="utf-8") != source:
            msg = f"existing translation source is not the generated source: {destination}"
            raise RuntimeError(msg)
    else:
        atomic_write_text(destination, source)
    if existing is None:
        atomic_write_text(REGISTRY, current.rstrip() + "\n" + registration + "\n")
    else:
        LOGGER.info("Reusing exact Qiskit 2.%s translation registration", minor)


def require_restartable_worktree(git: str, version: Version) -> None:
    """Allow only exact artifacts from an interrupted run in the worktree.

    Raises:
        RuntimeError: If unrelated or inconsistent local changes are present.
    """
    # Git and all arguments are resolved or generated by this script.
    status = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [git, "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT,
    )
    dirty_paths = {line[3:] for line in status.stdout.splitlines() if len(line) > 3}
    if not dirty_paths:
        return

    destination, source, registration = translation_artifacts(version)
    vendor_prefix = f"{(VENDOR_ROOT / str(version)).relative_to(ROOT).as_posix()}/"
    exact_paths = {
        destination.relative_to(ROOT).as_posix(),
        REGISTRY.relative_to(ROOT).as_posix(),
    }
    unrelated = sorted(path for path in dirty_paths if path not in exact_paths and not path.startswith(vendor_prefix))
    if unrelated:
        msg = "Qiskit C API adoption found unrelated worktree changes: " + ", ".join(unrelated)
        raise RuntimeError(msg)
    if destination.exists() and destination.read_text(encoding="utf-8") != source:
        msg = f"existing translation source is not the generated source: {destination}"
        raise RuntimeError(msg)
    registry_path = REGISTRY.relative_to(ROOT).as_posix()
    if registry_path not in dirty_paths:
        return
    head = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [git, "show", f"HEAD:{registry_path}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT,
    ).stdout
    resumed = head.rstrip() + "\n" + registration + "\n"
    if REGISTRY.read_text(encoding="utf-8") not in {head, resumed}:
        msg = "existing translation registry contains changes unrelated to this adoption"
        raise RuntimeError(msg)
    LOGGER.info("Resuming Qiskit C API adoption from exact generated artifacts")


def exact_release(text: str) -> Version:
    """Parse an exact public Qiskit 2 release with three numeric components.

    Returns:
        The exact release version.

    Raises:
        argparse.ArgumentTypeError: If the text is not an exact public Qiskit 2 release.
    """
    parsed = Version(text)
    if (
        parsed.major != 2
        or str(parsed) != text
        or len(parsed.release) != 3
        or parsed.is_prerelease
        or parsed.is_devrelease
        or parsed.local is not None
    ):
        msg = "expected an exact Qiskit 2 release such as 2.6.0"
        raise argparse.ArgumentTypeError(msg)
    return parsed


def download_wheel(artifact: JsonObject, destination: Path) -> None:
    """Download and verify one wheel before atomically publishing the file.

    Raises:
        RuntimeError: If the URL is not HTTPS or its contents fail verification.
    """
    url = artifact["url"]
    if urllib.parse.urlparse(url).scheme != "https":
        msg = "Qiskit wheel download requires an HTTPS URL"
        raise RuntimeError(msg)
    staged = destination.with_suffix(destination.suffix + ".part")
    try:
        with (
            # The HTTPS scheme is checked immediately above.
            urllib.request.urlopen(  # ruff: ignore[suspicious-url-open-usage]
                url, timeout=NETWORK_TIMEOUT
            ) as response,
            staged.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
        actual_hash = hashlib.sha256(staged.read_bytes()).hexdigest()
        if actual_hash != artifact["digests"]["sha256"]:
            msg = "downloaded Qiskit wheel does not match its PyPI SHA-256"
            raise RuntimeError(msg)
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def main() -> None:
    """Adopt, compare, compile, test, and register one released minor.

    Raises:
        RuntimeError: If validation, adoption, compilation, or testing fails.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=exact_release, help="exact Qiskit release, for example 2.6.0")
    args = parser.parse_args()
    parsed: Version = args.version
    git = shutil.which("git")
    if git is None:
        msg = "Qiskit C API adoption requires Git on PATH"
        raise RuntimeError(msg)
    require_restartable_worktree(git, parsed)

    with urllib.request.urlopen(f"https://pypi.org/pypi/qiskit/{parsed}/json", timeout=NETWORK_TIMEOUT) as response:
        release = json.load(response)
    artifact = compatible_wheel(release)
    with tempfile.TemporaryDirectory(prefix="mqt-qiskit-capi-") as temporary:
        temporary_path = Path(temporary)
        wheel = temporary_path / artifact["filename"]
        download_wheel(artifact, wheel)
        write_vendor_tree(str(parsed), wheel, artifact)
        run("uv", "pip", "install", "--python", sys.executable, "--reinstall", str(wheel))
        register_translation(parsed)
        build_and_test(temporary_path / "shipping")


if __name__ == "__main__":
    main()
