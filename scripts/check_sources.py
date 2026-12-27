#!/usr/bin/env python3
# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Check source files in one pass. Limit C++ spelling fixes to added lines.

With --stdin, read one repository-relative path per line and flush a JSON
array of diagnostics for each path. An empty array indicates success.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

_HEADERS = (".h", ".hh", ".hpp", ".hxx", ".cuh")
_CPP = (*_HEADERS, ".c", ".cc", ".cpp", ".cxx", ".cu", ".inc")
_PRODUCTION = ("include/", "src/", "bindings/", "mlir/lib/", "mlir/include/", "mlir/tools/", "mlir/bench/")
_MLIR = ("mlir/", "bindings/mlir/")
_STREAM = re.compile(
    r'^[ \t]*#\s*include\s*[<"](?:ios|iosfwd|iostream|istream|ostream|fstream|sstream|streambuf|'
    r'iomanip|syncstream|strstream|spanstream)[>"]',
    re.MULTILINE,
)
_PARENT = re.compile(r'^[ \t]*#\s*include\s*[<"](?:[^">\n]*/)?\.\./', re.MULTILINE)
# Continued macros require block comments to preserve declarations.
_DOC = re.compile(r"(/\*\*|[\\@](brief|details)\b)(?!.*\\\r?$)", re.MULTILINE)
_UNSCOPED = r"NOLINT(?:NEXTLINE|BEGIN)?\b(?!\((?!\*\))[^)\n]+\))"
_DOC_NOLINT = re.compile(r"///.*\bNOLINT(?:BEGIN|END|NEXTLINE)?\b")
_HANDLE = (
    r"(?:Value|TypedValue|BlockArgument|OpResult|ValueRange|OperandRange|ResultRange|"
    r"Operation|Block|Region|ModuleOp)"
)
_CONST = re.compile(
    rf"\bconst[ \t]+(?:(?:::)?mlir::)?{_HANDLE}\b|\b(?:{_HANDLE}|TypedValue[ \t]*<[^;\n]+>)[ \t]+const\b"
)
_AUTO_HANDLE = (
    r"const\s+auto\s+\w+\s*=\s*(?:[\w.]+\.getDefiningOp<[\w:]+Op>\(\)"
    r"|(?:(?:llvm|mlir)::)?(?:dyn_)?cast(?:_if_present)?<[\w:]+Op>\([^()\n]*\)"
    r"|[\w:]+Op::create\([^()\n]*\));"
)
_PARSED = (
    r"^[ \t]*auto\s+(\w+)\s*=\s*(?:mlir::)?parseSourceString<(?:mlir::)?ModuleOp>\(\s*(?:\w+\s*)?,\s*"
    r"(?:&\w+|\w+\.get\(\))\);\s*ASSERT_TRUE\(\1\);[ \t\r]*\n[ \t]*"
    r"(?P<check>(?:ASSERT|EXPECT)_TRUE\((?:succeeded\(verify\(\*\1\)\)|verify\(\*\1\)\.succeeded\(\))\);)[ \t\r]*$"
)
_PRAGMA = re.compile(r"^[ \t]*#\s*pragma\s+once\b", re.MULTILINE)
_TEST = re.compile(
    r'^[ \t]*#\s*include\s*[<"](?:gtest|gmock)/|^[ \t]*(?:TEST(?:_F|_P)?|TYPED_TEST(?:_P)?)\s*\(', re.MULTILINE
)
_LIT = re.compile(r"^[ \t]*(?:add_lit_\w+|configure_lit_site_cfg)\s*\(|\bFileCheck\b", re.IGNORECASE | re.MULTILINE)
_ARXIV = re.compile(r"https?://arxiv\.org/(?:pdf/|html/[^\s#)]+(?:\)|$))", re.MULTILINE)
_PAPER = re.compile(
    r"https?://arxiv\.org/(?:pdf|html)/((?:\d{4}\.\d{4,5}|[a-z-]+/\d{7})(?:v\d+)?)(?:\.pdf)?(?=[\s)>]|$)"
)
_QUALIFIED = r"std::(size_t|ptrdiff_t|u?int(?:8|16|32|64)_t)\b"
_MODULE = r"ModuleOp\s+module\s*[,)=;]"
_VOID = re.compile(r"^(\s*)\(void\)\s*(\w+(?:(?:\.|->|::)\w+)*(?:\([\w, .]*\))?);(?=\s*(?://|$))")
_INCLUDE = re.compile(r'^([ \t]*#\s*include\s*)"(qiskit\.h|qiskit/funcs_py\.h)"', re.MULTILINE)
# Preserve line numbers in comments, quoted strings, and embedded MLIR programs.
_LITERAL = r'R"([^\s()\\]{0,16})\(.*?\)\1"|/\*.*?\*/|//(?:\\\r?\n|[^\n])*|"(?:\\.|[^"\\\n])*"'


def _git(*args: str, query: bytes | None = None) -> bytes:
    command = ["git", "--literal-pathspecs", "-c", "core.quotePath=false", *args]
    return subprocess.check_output(command, input=query)  # ruff: ignore[subprocess-without-shell-equals-true]


def read_sources(files: list[str], target: str | None) -> dict[str, str]:
    """Read the selected Git tree or working files.

    Returns:
        UTF-8 source by path with its original line endings.
    """
    if target is None:
        return {name: Path(name).read_bytes().decode() for name in files}

    # Read the exact range tip with one Git process, even for large PRs.
    query = "".join(f"{target}:{name}\0" for name in files).encode()
    stream = io.BytesIO(_git("cat-file", "-z", "--batch=%(objectsize)", query=query))
    blobs = {}
    for name in files:
        size = int(stream.readline())
        blobs[name] = stream.read(size).decode()
        stream.readline()  # Git terminates each blob with a newline.
    return blobs


def _candidate(name: str, text: str) -> bool:
    # The same filter skips Git for clean inputs and tokenization for unrelated edits.
    return bool(
        "(void)" in text
        or re.search(_QUALIFIED, text)
        or re.search(_MODULE, text)
        or '"qiskit' in text
        or (name.startswith(_MLIR) and "const" in text and re.search(_AUTO_HANDLE, text))
        or ("verify(*" in text and name.startswith("mlir/unittests/"))
        or ("NOLINT" in text and re.search(_UNSCOPED, text))
        or ("///" in text and "brief" in text)
    )


def _additions(files: list[str], refs: list[str]) -> dict[str, list[int]]:
    patch = _git(
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--dst-prefix=b/",
        "--output-indicator-new=>",
        "-U0",
        "--end-of-options",
        *refs,
        "--",
        *files,
    )
    added: dict[str, list[int]] = {}
    number = 0
    path = ""
    for line in patch.decode().split("\n"):
        if line.startswith("+++ "):
            name = line[4:].rstrip("\t")
            path = (json.loads(name) if name.startswith('"') else name).removeprefix("b/")
        elif line.startswith("@@") and (hunk := re.match(r"@@ -\S+ \+(\d+)", line)):
            number = int(hunk[1])
        elif line.startswith(">"):
            if _candidate(path, line):
                added.setdefault(path, []).append(number)
            number += 1
        elif line.startswith(" "):
            number += 1
    return added


def _check_additions(path: Path, text: str, additions: list[int], errors: list[str], *, fix: bool) -> str:
    lines = text.split("\n")
    mlir = path.as_posix().startswith(_MLIR)

    def mask(match: re.Match[str]) -> str:
        value = match[0]
        masked = " " + "\n" * value.count("\n")
        if not value.startswith(("//", "/*")) or ("NOLINT" not in value and "brief" not in value):
            return masked
        i = text.count("\n", 0, match.start())
        if i + 1 not in additions:
            return masked
        if fix and value.startswith("///") and not value.rstrip("\r").endswith("\\"):
            lines[i] = re.sub(r"^(\s*///\s+)[@\\]brief[ \t]+", r"\1", lines[i])
        if marker := re.match(r"/[/*]\s*" + _UNSCOPED, value):
            tail = value[marker.end() :]
            if fix and lines[i].endswith(tail) and re.fullmatch(r"[ \t]+\([a-z][a-z0-9.-]*-[a-z0-9.-]+\)\s*", tail):
                lines[i] = lines[i].removesuffix(tail) + tail.lstrip()
            else:
                errors.append(f"{path}:{i + 1}: name the clang-tidy checks to suppress")
        return masked

    masked = re.sub(_LITERAL, mask, text, flags=re.DOTALL)
    code = masked.split("\n")
    removed = []
    if path.as_posix().startswith("mlir/unittests/") and any("verify(*" in lines[n - 1] for n in additions):
        for parsed in re.finditer(_PARSED, masked, re.MULTILINE):
            i = masked.count("\n", 0, parsed.start("check"))
            if i + 1 in additions and lines[i].strip() == parsed["check"]:
                if fix:
                    removed.append(i)
                else:
                    errors.append(f"{path}:{i + 1}: parseSourceString already verifies the module")
    for number in additions:
        i = number - 1
        tokens = code[i].strip()
        if fix and tokens.startswith("#"):
            lines[i] = _INCLUDE.sub(r"\1<\2>", lines[i])

        if path.suffix == ".c":
            continue
        if re.search(r"\b" + _MODULE, tokens):
            errors.append(f"{path}:{number}: name the MLIR handle moduleOp")
        # Only the compiler knows what an unqualified name resolves to in this scope.
        errors.extend(
            f"{path}:{number}: use C typedefs without std:: ({match[1]})"
            for match in re.finditer(r"\b" + _QUALIFIED, tokens)
        )
        if re.search(r"(?:^|[;({])\s*\(void\)\s*\w", tokens):
            if fix and path.suffix != ".h" and _VOID.match(lines[i]):
                lines[i] = _VOID.sub(r"\1static_cast<void>(\2);", lines[i])
            else:
                errors.append(f"{path}:{number}: use static_cast<void>")
        if mlir and re.fullmatch(_AUTO_HANDLE, tokens):
            errors.append(f"{path}:{number}: copy MLIR handles without const")
    for i in reversed(removed):
        del lines[i]
    return "\n".join(lines)


def _check(name: str, text: str, errors: list[str]) -> None:
    def reject(pattern: re.Pattern[str], message: str) -> None:
        for match in pattern.finditer(text):
            number = text.count("\n", 0, match.start()) + 1
            errors.append(f"{name}:{number}: {message}")

    if name == "CHANGELOG.md":
        # v4 groups PRs by change. Preserve the order and links of earlier releases.
        current = text.partition("## [4.")[2].partition("\n## [3.")[0]
        links = dict(re.findall(r"^\[#(\d+)\]: (\S+)", text, re.MULTILINE))
        errors.extend(
            f"{name}: check the PR link for [#{pr}]"
            for pr in sorted(set(re.findall(r"\[#(\d+)\]", current)))
            if links.get(pr) != f"https://github.com/munich-quantum-toolkit/core/pull/{pr}"
        )
        for group in re.findall(r"\(\[#\d+\](?:,\s*\[#\d+\])+\)", current):
            ids = [int(n) for n in re.findall(r"\d+", group)]
            if ids != sorted(set(ids)):
                errors.append(f"{name}: list each PR once in ascending order in {group}")
    elif name.endswith(".md"):
        reject(_ARXIV, "link papers through arxiv.org/abs/ unless citing an HTML section")
    elif not name.endswith(_CPP):
        reject(_LIT, "use GoogleTest and CTest for native tests")
    else:
        if "../" in text:
            reject(_PARENT, "use configured include roots")
        if "stream" in text or "ios" in text or "iomanip" in text:
            reject(_STREAM, "use LLVM streams")
        if "/**" in text or "@brief" in text or "\\brief" in text or "details" in text:
            reject(_DOC, "use LLVM-style /// documentation")
        if "NOLINT" in text:
            reject(_DOC_NOLINT, "use // for NOLINT")
        if name.startswith(_MLIR) and not name.endswith((".cu", ".cuh", ".inc")):
            for number, line in enumerate(text.split("\n"), 1):
                if "const" in line:
                    errors.extend(f"{name}:{number}: copy MLIR handles without const" for _ in _CONST.finditer(line))
        if name.endswith(_HEADERS) and not _PRAGMA.search(text):
            errors.append(f"{name}: missing #pragma once")
        if '"qiskit' in text:
            reject(_INCLUDE, "use angle brackets for the Qiskit C API")
        if name.startswith(_PRODUCTION) and ("TEST" in text or "gtest/" in text or "gmock/" in text):
            reject(_TEST, "keep GoogleTest and GoogleMock out of production code")


def _check_files(files: list[str], *, fix: bool) -> list[str]:
    target = os.environ.get("PRE_COMMIT_TO_REF")
    sources = read_sources([Path(f).as_posix() for f in files], target)
    candidates = [name for name, text in sources.items() if name.endswith(_CPP) and _candidate(name, text)]
    refs = [os.environ.get("PRE_COMMIT_FROM_REF", "HEAD")]
    if target is not None:
        refs.append(target)
        fix = False
    added = _additions(candidates, refs) if candidates else {}
    errors: list[str] = []
    for name, text in sources.items():
        updated = text
        if name in added:
            updated = _check_additions(Path(name), text, added[name], errors, fix=fix)
        elif fix and name.startswith("docs/") and name.endswith(".md"):
            updated = _PAPER.sub(r"https://arxiv.org/abs/\1", text)
        if updated != text:
            Path(name).write_bytes(updated.encode())
        _check(name, updated, errors)
    return errors


if __name__ == "__main__":
    _, *files = sys.argv
    fix = files[:1] == ["--fix"]
    if fix:
        files.pop(0)
    if not files:
        sys.exit("Usage: check_sources.py [--fix] FILE ... | --stdin")
    if files == ["--stdin"]:
        failed = False
        for line in sys.stdin:
            try:
                errors = _check_files([line.rstrip("\n")], fix=fix)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                errors = [str(error)]
            sys.stdout.write(json.dumps(errors) + "\n")
            sys.stdout.flush()
            failed |= bool(errors)
        sys.exit(int(failed))
    if errors := _check_files(files, fix=fix):
        sys.exit("\n".join(errors))
