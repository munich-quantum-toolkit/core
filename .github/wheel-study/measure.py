#!/usr/bin/env python3
# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License
"""Sample the hosted runner during the pinned cibuildwheel action."""

from __future__ import annotations

import csv
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import psutil  # ty: ignore[import-not-found]

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "resources.csv"
STOP = ROOT / "stop"
LINKERS = {"lld", "ld.lld", "ld64.lld", "lld-link"}
TOOLS = LINKERS | {"clang", "clang++", "clang-cl", "clang-23", "ninja", "cmake", "llvm-ar", "llvm-lib", "sccache"}


def sample() -> None:
    """Track runner use, total build tool RSS and the largest individual linker."""
    start = time.monotonic()
    with SAMPLES.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["unix_s", "elapsed_s", "host_used", "tool_rss", "linker_rss", "ninja"])
        while not STOP.exists():
            memory = psutil.virtual_memory()
            total = peak = ninja = 0
            for proc in psutil.process_iter(["name", "memory_info"]):
                name = (proc.info["name"] or "").lower().removesuffix(".exe")
                if name == "ninja":
                    ninja = 1
                if name in TOOLS and (info := proc.info["memory_info"]):
                    total += info.rss
                    if name in LINKERS:
                        peak = max(peak, info.rss)
            writer.writerow([
                time.time(),
                time.monotonic() - start,
                memory.total - memory.available,
                total,
                peak,
                ninja,
            ])
            stream.flush()
            time.sleep(1)
    (ROOT / "done").touch()


def _start() -> None:
    with (ROOT / "sampler.log").open("w") as log:
        proc = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]
            [sys.executable, __file__, "sample"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
    for _ in range(100):
        if SAMPLES.exists() and SAMPLES.stat().st_size:
            return
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    raise RuntimeError((ROOT / "sampler.log").read_text())


def _finish() -> None:
    STOP.touch()
    for _ in range(100):
        if (ROOT / "done").exists():
            break
        time.sleep(0.1)
    with SAMPLES.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not (ROOT / "done").exists() or len(rows) < 2:
        msg = "Incomplete runner measurements"
        raise RuntimeError(msg)
    wheels = {}
    for wheel in sorted(Path("wheelhouse").glob("*.whl")):
        with ZipFile(wheel) as archive:
            wheels[wheel.name] = {
                "bytes": wheel.stat().st_size,
                "unpacked": sum(i.file_size for i in archive.infolist()),
            }
    result = {
        "revision": os.environ["REVISION"],
        "elapsed_s": round(float(rows[-1]["elapsed_s"]), 1),
        "samples": len(rows),
        "active_s": {
            name: round(
                sum(
                    float(b["elapsed_s"]) - float(a["elapsed_s"]) for a, b in itertools.pairwise(rows) if int(a[column])
                ),
                1,
            )
            for name, column in (("Ninja", "ninja"), ("LLD", "linker_rss"))
        },
        "peak_bytes": {k: max(int(r[k]) for r in rows) for k in ("host_used", "tool_rss", "linker_rss")},
        "wheels": wheels,
    }
    text = json.dumps(result, indent=2)
    (ROOT / "metrics.json").write_text(text)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
        print("🤖 *AI text below* 🤖\n\n```json", text, "```", sep="\n", file=summary)


if __name__ == "__main__":
    {"start": _start, "sample": sample, "finish": _finish}[sys.argv[1]]()
